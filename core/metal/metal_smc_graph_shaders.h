#ifndef EXACT_SMC_METAL_SMC_GRAPH_SHADERS_H
#define EXACT_SMC_METAL_SMC_GRAPH_SHADERS_H

namespace esmc_metal_shaders {

constexpr const char* kSmcGraphMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct SmcNormParams { uint dim; float eps; };
struct SmcGemmParams { uint rows; uint blocks; uint in_dim; };
struct SmcRopeParams { uint n_heads; uint n_kv_heads; uint head_dim; uint pos; float theta; uint page_sz; uint max_seq_pages; uint n_particles; };
struct SmcAttnParams { uint n_heads; uint n_kv_heads; uint head_dim; uint seq_len; float inv_sqrt_d; uint page_sz; uint max_seq_pages; };
struct SmcLogitParams { uint vocab_size; uint use_mask; };

kernel void smc_rmsnorm_batch(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant SmcNormParams& p [[buffer(3)]],
    uint pid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const ulong off = ulong(pid) * ulong(p.dim);
    device const float* xp = x + off;
    device float* yp = y + off;
    float ss = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) ss += xp[i] * xp[i];
    const float inv = rsqrt(simd_sum(ss) / float(p.dim) + p.eps);
    for (uint i = lane; i < p.dim; i += 32u) yp[i] = xp[i] * inv * w[i];
}

kernel void smc_q8_gemm_batch(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant SmcGemmParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg_id.x * 4u + simd_id;
    const uint pid = tg_id.y;
    if (row >= p.rows) return;
    const device uchar* row_ptr = w + ulong(row) * ulong(p.blocks) * 34ul;
    const device float4* x4 = reinterpret_cast<const device float4*>(x + ulong(pid) * ulong(p.in_dim));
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
            bs += dot(float4(float(qs[k]), float(qs[k + 1u]), float(qs[k + 2u]), float(qs[k + 3u])), xv[j]);
        }
        acc += d * bs;
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) y[ulong(pid) * ulong(p.rows) + row] = sum;
}

kernel void smc_rope_paged_kv_append(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* k_pool [[buffer(3)]],
    device float* v_pool [[buffer(4)]],
    device const uint* page_table [[buffer(5)]],
    constant SmcRopeParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint pid = gid.y;
    const uint tid = gid.x;
    if (pid >= p.n_particles) return;
    const uint half_d = p.head_dim >> 1;
    const uint q_dim = p.n_heads * p.head_dim;
    const uint kv_dim = p.n_kv_heads * p.head_dim;
    if (tid < p.n_heads * half_d) {
        const uint h = tid / half_d;
        const uint i = tid - h * half_d;
        const float ang = float(p.pos) * pow(p.theta, -float(2u * i) / float(p.head_dim));
        const float c = cos(ang), s = sin(ang);
        const ulong idx = ulong(pid) * ulong(q_dim) + h * p.head_dim + 2u * i;
        const float q0 = q[idx], q1 = q[idx + 1u];
        q[idx] = q0 * c - q1 * s;
        q[idx + 1u] = q0 * s + q1 * c;
    }
    if (tid < p.n_kv_heads * half_d) {
        const uint h = tid / half_d;
        const uint i = tid - h * half_d;
        const float ang = float(p.pos) * pow(p.theta, -float(2u * i) / float(p.head_dim));
        const float c = cos(ang), s = sin(ang);
        const uint in_kv = h * p.head_dim + 2u * i;
        const ulong idx = ulong(pid) * ulong(kv_dim) + in_kv;
        const float k0 = k[idx], k1 = k[idx + 1u];
        const float rk0 = k0 * c - k1 * s;
        const float rk1 = k0 * s + k1 * c;
        k[idx] = rk0; k[idx + 1u] = rk1;
        const uint phys_page = page_table[pid * p.max_seq_pages + (p.pos / p.page_sz)];
        const uint slot = p.pos % p.page_sz;
        const ulong p_off = (ulong(phys_page) * ulong(p.page_sz) + ulong(slot)) * ulong(kv_dim) + in_kv;
        k_pool[p_off] = rk0; k_pool[p_off + 1u] = rk1;
        v_pool[p_off] = v[idx]; v_pool[p_off + 1u] = v[idx + 1u];
    }
}

kernel void smc_paged_gqa_attn(
    device const float* q [[buffer(0)]],
    device const float* k_pool [[buffer(1)]],
    device const float* v_pool [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device float* out_a [[buffer(4)]],
    constant SmcAttnParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint head = tg_id.x;
    const uint pid = tg_id.y;
    if (head >= p.n_heads) return;
    const uint hd = p.head_dim;
    const uint q_dim = p.n_heads * hd;
    const uint kv_dim = p.n_kv_heads * hd;
    const uint kvh = head / (p.n_heads / p.n_kv_heads);
    const ulong q_off = ulong(pid) * ulong(q_dim) + head * hd;
    const uint kv_off = kvh * hd;
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < 4u; ++k) {
        const uint d = lane + k * 32u;
        if (d < hd) q_reg[k] = q[q_off + d];
    }
    float m = -INFINITY, l = 0.0f;
    for (uint t = 0u; t < p.seq_len; ++t) {
        const uint phys_page = page_table[pid * p.max_seq_pages + (t / p.page_sz)];
        const uint slot = t % p.page_sz;
        const ulong src = (ulong(phys_page) * ulong(p.page_sz) + ulong(slot)) * ulong(kv_dim) + kv_off;
        float psum = 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            const uint d = lane + k * 32u;
            if (d < hd) psum += q_reg[k] * k_pool[src + d];
        }
        const float sc = simd_sum(psum) * p.inv_sqrt_d;
        if (l == 0.0f) {
            m = sc; l = 1.0f;
            for (uint k = 0u; k < 4u; ++k) {
                const uint d = lane + k * 32u;
                if (d < hd) o_reg[k] = v_pool[src + d];
            }
        } else {
            const bool grow = (sc > m);
            const float ao = grow ? exp(m - sc) : 1.0f;
            const float av = grow ? 1.0f : exp(sc - m);
            if (grow) { m = sc; l = l * ao + 1.0f; } else { l += av; }
            for (uint k = 0u; k < 4u; ++k) {
                const uint d = lane + k * 32u;
                if (d < hd) o_reg[k] = o_reg[k] * ao + v_pool[src + d] * av;
            }
        }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint k = 0u; k < 4u; ++k) {
        const uint d = lane + k * 32u;
        if (d < hd) out_a[q_off + d] = o_reg[k] * inv_l;
    }
}

kernel void smc_residual_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < total) y[tid] = a[tid] + b[tid];
}

kernel void smc_swiglu_mul(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < total) {
        const float g = gate[tid];
        y[tid] = (g / (1.0f + exp(-g))) * up[tid];
    }
}

kernel void smc_logit_mask_logz_batch(
    device float* logits [[buffer(0)]],
    device const ulong* mask_words [[buffer(1)]],
    device float* out_logz [[buffer(2)]],
    constant SmcLogitParams& p [[buffer(3)]],
    uint pid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_buf[8];
    device float* row = logits + ulong(pid) * ulong(p.vocab_size);
    float local_max = -INFINITY;
    for (uint i = tid; i < p.vocab_size; i += 256u) {
        const bool ok = (p.use_mask == 0u) || (((mask_words[i >> 6] >> (i & 63u)) & 1ul) != 0ul);
        const float v = ok ? row[i] : -INFINITY;
        row[i] = v;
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
    if (!isfinite(gmax)) { if (tid == 0u) out_logz[pid] = -INFINITY; return; }
    float local_sum = 0.0f;
    for (uint i = tid; i < p.vocab_size; i += 256u) {
        const float v = row[i];
        if (isfinite(v)) local_sum += exp(v - gmax);
    }
    const float ss = simd_sum(local_sum);
    if (lane == 0u) tg_buf[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < 8u; ++s) total += tg_buf[s];
        out_logz[pid] = (total > 0.0f) ? (gmax + log(total)) : -INFINITY;
    }
}

struct SmcRemapParams { uint max_seq_pages; uint prefix_pages; };
kernel void smc_ancestor_page_remap(
    device const uint* src_pt [[buffer(0)]],
    device uint* dst_pt [[buffer(1)]],
    device const uint* ancestors [[buffer(2)]],
    constant SmcRemapParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint page_idx = gid.x;
    const uint pid = gid.y;
    if (page_idx >= p.max_seq_pages) return;
    if (page_idx < p.prefix_pages) {
        const uint anc = ancestors[pid];
        dst_pt[pid * p.max_seq_pages + page_idx] = src_pt[anc * p.max_seq_pages + page_idx];
    } else {
        dst_pt[pid * p.max_seq_pages + page_idx] = pid * p.max_seq_pages + page_idx;
    }
}
)MSL";

}

#endif
