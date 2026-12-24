#ifndef EXACT_SMC_METAL_GPU_GRAPH_SHADERS_H
#define EXACT_SMC_METAL_GPU_GRAPH_SHADERS_H

namespace esmc_metal_shaders {

constexpr const char* kGpuGraphMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct GraphNormParams { uint dim; float eps; };
struct GraphGemvParams { uint rows; uint blocks; };
struct GraphRopeParams { uint n_heads; uint n_kv_heads; uint head_dim; uint pos; float theta; };
struct GraphAttnParams { uint n_heads; uint n_kv_heads; uint head_dim; uint seq_len; float inv_sqrt_d; };
struct GraphLogitParams { uint vocab_size; uint use_mask; };

kernel void graph_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GraphNormParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]]) {
    float ss = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) ss += x[i] * x[i];
    const float inv = rsqrt(simd_sum(ss) / float(p.dim) + p.eps);
    for (uint i = lane; i < p.dim; i += 32u) y[i] = x[i] * inv * w[i];
}

kernel void graph_q8_gemv(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GraphGemvParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= p.rows) return;
    const device uchar* row_ptr = w + ulong(row) * ulong(p.blocks) * 34ul;
    const device float4* x4 = reinterpret_cast<const device float4*>(x);
    float acc = 0.0f;
    for (uint b = lane; b < p.blocks; b += 32u) {
        const device uchar* blk = row_ptr + ulong(b) * 34ul;
        const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk)));
        const device char* qs = reinterpret_cast<const device char*>(blk + 2u);
        const device float4* xv = x4 + ulong(b) * 8ul;
        float bs = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint k = j * 4u;
            const float4 qv = float4(float(qs[k]), float(qs[k + 1u]), float(qs[k + 2u]), float(qs[k + 3u]));
            bs += dot(qv, xv[j]);
        }
        acc += d * bs;
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) y[row] = sum;
}

kernel void graph_rope_kv_append(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* k_cache [[buffer(3)]],
    device float* v_cache [[buffer(4)]],
    constant GraphRopeParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
    const uint half_d = p.head_dim >> 1;
    const uint q_pairs = p.n_heads * half_d;
    const uint kv_pairs = p.n_kv_heads * half_d;
    if (tid < q_pairs) {
        const uint h = tid / half_d;
        const uint i = tid - h * half_d;
        const float freq = pow(p.theta, -float(2u * i) / float(p.head_dim));
        const float ang = float(p.pos) * freq;
        const float c = cos(ang), s = sin(ang);
        const uint idx = h * p.head_dim + 2u * i;
        const float q0 = q[idx], q1 = q[idx + 1u];
        q[idx] = q0 * c - q1 * s;
        q[idx + 1u] = q0 * s + q1 * c;
    }
    if (tid < kv_pairs) {
        const uint h = tid / half_d;
        const uint i = tid - h * half_d;
        const float freq = pow(p.theta, -float(2u * i) / float(p.head_dim));
        const float ang = float(p.pos) * freq;
        const float c = cos(ang), s = sin(ang);
        const uint idx = h * p.head_dim + 2u * i;
        const float k0 = k[idx], k1 = k[idx + 1u];
        const float rk0 = k0 * c - k1 * s;
        const float rk1 = k0 * s + k1 * c;
        k[idx] = rk0;
        k[idx + 1u] = rk1;
        const uint kv_dim = p.n_kv_heads * p.head_dim;
        const ulong cache_off = ulong(p.pos) * ulong(kv_dim) + idx;
        k_cache[cache_off] = rk0;
        k_cache[cache_off + 1u] = rk1;
        v_cache[cache_off] = v[idx];
        v_cache[cache_off + 1u] = v[idx + 1u];
    }
}

kernel void graph_gqa_attn(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out_a [[buffer(3)]],
    constant GraphAttnParams& p [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (head >= p.n_heads) return;
    const uint hd = p.head_dim;
    const uint kvh = head / (p.n_heads / p.n_kv_heads);
    const uint kv_dim = p.n_kv_heads * hd;
    const uint kv_off = kvh * hd;
    const uint q_off = head * hd;

    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < 4u; ++k) {
        const uint d = lane + k * 32u;
        if (d < hd) q_reg[k] = q[q_off + d];
    }
    float m = -INFINITY, l = 0.0f;
    for (uint t = 0u; t < p.seq_len; ++t) {
        const ulong src = ulong(t) * ulong(kv_dim) + kv_off;
        float psum = 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            const uint d = lane + k * 32u;
            if (d < hd) psum += q_reg[k] * k_cache[src + d];
        }
        const float sc = simd_sum(psum) * p.inv_sqrt_d;
        if (l == 0.0f) {
            m = sc; l = 1.0f;
            for (uint k = 0u; k < 4u; ++k) {
                const uint d = lane + k * 32u;
                if (d < hd) o_reg[k] = v_cache[src + d];
            }
        } else {
            const bool grow = (sc > m);
            const float ao = grow ? exp(m - sc) : 1.0f;
            const float av = grow ? 1.0f : exp(sc - m);
            if (grow) { m = sc; l = l * ao + 1.0f; }
            else { l += av; }
            for (uint k = 0u; k < 4u; ++k) {
                const uint d = lane + k * 32u;
                if (d < hd) o_reg[k] = o_reg[k] * ao + v_cache[src + d] * av;
            }
        }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint k = 0u; k < 4u; ++k) {
        const uint d = lane + k * 32u;
        if (d < hd) out_a[q_off + d] = o_reg[k] * inv_l;
    }
}

kernel void graph_residual_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < dim) y[tid] = a[tid] + b[tid];
}

kernel void graph_swiglu_mul(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < dim) {
        const float g = gate[tid];
        y[tid] = (g / (1.0f + exp(-g))) * up[tid];
    }
}

// Single threadgroup (256 threads) applies bitmask in-place and computes numerically stable log-Z.
kernel void graph_logit_mask_logz(
    device float* logits [[buffer(0)]],
    device const ulong* mask_words [[buffer(1)]],
    device float* out_logz [[buffer(2)]],
    constant GraphLogitParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_buf[8];
    float local_max = -INFINITY;
    for (uint i = tid; i < p.vocab_size; i += 256u) {
        const bool ok = (p.use_mask == 0u) || (((mask_words[i >> 6] >> (i & 63u)) & 1ul) != 0ul);
        const float v = ok ? logits[i] : -INFINITY;
        logits[i] = v;
        local_max = max(local_max, v);
    }
    const float sm = simd_max(local_max);
    if (lane == 0u) tg_buf[simd_id] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) m = max(m, tg_buf[s]);
        tg_buf[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = tg_buf[0];
    if (!isfinite(gmax)) {
        if (tid == 0u) out_logz[0] = -INFINITY;
        return;
    }
    float local_sum = 0.0f;
    for (uint i = tid; i < p.vocab_size; i += 256u) {
        const float v = logits[i];
        if (isfinite(v)) local_sum += exp(v - gmax);
    }
    const float ss = simd_sum(local_sum);
    if (lane == 0u) tg_buf[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < 8u; ++s) total += tg_buf[s];
        out_logz[0] = (total > 0.0f) ? (gmax + log(total)) : -INFINITY;
    }
}
)MSL";

}

#endif
