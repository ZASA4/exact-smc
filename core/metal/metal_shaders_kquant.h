#ifndef EXACT_SMC_METAL_SHADERS_KQUANT_H
#define EXACT_SMC_METAL_SHADERS_KQUANT_H

namespace esmc_metal_shaders {

constexpr const char* kKquantMslSource = R"MSL(
inline void get_scale_min_k4(uint j, const device uchar* q, thread uchar* d, thread uchar* m) {
    if (j < 4u) {
        *d = uchar(q[j] & 63u);
        *m = uchar(q[j + 4u] & 63u);
    } else {
        *d = uchar((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4));
        *m = uchar((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline float dot_q4k_chunk_dev(const device uchar* blk, uint chunk, const device float4* x1) {
    const half2 ddm = *reinterpret_cast<const device half2*>(blk);
    const float d = float(ddm.x), dmin = float(ddm.y);
    uchar sc1 = 0u, m1 = 0u, sc2 = 0u, m2 = 0u;
    get_scale_min_k4(chunk * 2u, blk + 4u, &sc1, &m1);
    get_scale_min_k4(chunk * 2u + 1u, blk + 4u, &sc2, &m2);
    const float d1 = d * float(sc1), mm1 = -dmin * float(m1);
    const float d2 = d * float(sc2), mm2 = -dmin * float(m2);
    const device uint4* qw4 = reinterpret_cast<const device uint4*>(blk + 16u + chunk * 32u);
    const device float4* x2 = x1 + 8u;
    float qsum1 = 0.0f, xsum1 = 0.0f, qsum2 = 0.0f, xsum2 = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        const uint4 qv = qw4[p];
        const uint ws[4] = {qv.x, qv.y, qv.z, qv.w};
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint w = ws[j];
            const uint l = p * 4u + j;
            const float4 xx1 = x1[l], xx2 = x2[l];
            qsum1 += dot(float4(float(w & 15u), float((w >> 8) & 15u), float((w >> 16) & 15u), float((w >> 24) & 15u)), xx1);
            xsum1 += xx1.x + xx1.y + xx1.z + xx1.w;
            qsum2 += dot(float4(float((w >> 4) & 15u), float((w >> 12) & 15u), float((w >> 20) & 15u), float((w >> 28) & 15u)), xx2);
            xsum2 += xx2.x + xx2.y + xx2.z + xx2.w;
        }
    }
    return fma(d1, qsum1, fma(mm1, xsum1, fma(d2, qsum2, mm2 * xsum2)));
}

// 1 row/simdgroup Q4_K GEMV: 4 adjacent lanes share one 144 B block (coalesced 128 B qs line).
kernel void gemv_q4_k_kernel(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= params.rows) return;
    const uint blocks = params.blocks_per_row;
    const uint total_chunks = blocks * 4u;
    const device uchar* row_ptr = weights + (ulong(row) * ulong(blocks) * 144ul);
    const device float4* x4 = reinterpret_cast<const device float4*>(x);
    float acc = 0.0f;
    for (uint c = lane_id; c < total_chunks; c += 32u) {
        const uint b = c >> 2, chunk = c & 3u;
        acc += dot_q4k_chunk_dev(row_ptr + ulong(b) * 144ul, chunk, x4 + ulong(c) * 16ul);
    }
    const float sum = simd_sum(acc);
    if (lane_id == 0u) y[row] = sum;
}

inline float dot_q6k_chunk_dev(const device uchar* blk, uint half_idx, uint is, const device float4* xv4) {
    const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk + 208u)));
    const uint off = is * 16u;
    const device ushort* ql0 = reinterpret_cast<const device ushort*>(blk + half_idx * 64u + off);
    const device ushort* ql1 = ql0 + 16u;
    const device ushort* qh0 = reinterpret_cast<const device ushort*>(blk + 128u + half_idx * 32u + off);
    const device char* sc = reinterpret_cast<const device char*>(blk + 192u + half_idx * 8u);
    const float s0 = d * float(sc[is]), s2 = d * float(sc[is + 2u]);
    const float s4 = d * float(sc[is + 4u]), s6 = d * float(sc[is + 6u]);
    float a0 = 0.0f, a2 = 0.0f, a4 = 0.0f, a6 = 0.0f;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        const uint l0 = g * 2u, l1 = l0 + 1u;
        const ushort u0a = ql0[l0], u0b = ql0[l1], u1a = ql1[l0], u1b = ql1[l1];
        const ushort uha = qh0[l0], uhb = qh0[l1];
        const uchar q0a = uchar(u0a & 255u), q0b = uchar(u0a >> 8), q0c = uchar(u0b & 255u), q0d = uchar(u0b >> 8);
        const uchar q1a = uchar(u1a & 255u), q1b = uchar(u1a >> 8), q1c = uchar(u1b & 255u), q1d = uchar(u1b >> 8);
        const uchar ha = uchar(uha & 255u), hb = uchar(uha >> 8), hc = uchar(uhb & 255u), hd = uchar(uhb >> 8);
        a0 += dot(float4(float(int((q0a & 15u) | ((ha & 3u) << 4)) - 32), float(int((q0b & 15u) | ((hb & 3u) << 4)) - 32), float(int((q0c & 15u) | ((hc & 3u) << 4)) - 32), float(int((q0d & 15u) | ((hd & 3u) << 4)) - 32)), xv4[g]);
        a2 += dot(float4(float(int((q1a & 15u) | (((ha >> 2) & 3u) << 4)) - 32), float(int((q1b & 15u) | (((hb >> 2) & 3u) << 4)) - 32), float(int((q1c & 15u) | (((hc >> 2) & 3u) << 4)) - 32), float(int((q1d & 15u) | (((hd >> 2) & 3u) << 4)) - 32)), xv4[g + 8u]);
        a4 += dot(float4(float(int((q0a >> 4) | (((ha >> 4) & 3u) << 4)) - 32), float(int((q0b >> 4) | (((hb >> 4) & 3u) << 4)) - 32), float(int((q0c >> 4) | (((hc >> 4) & 3u) << 4)) - 32), float(int((q0d >> 4) | (((hd >> 4) & 3u) << 4)) - 32)), xv4[g + 16u]);
        a6 += dot(float4(float(int((q1a >> 4) | (((ha >> 6) & 3u) << 4)) - 32), float(int((q1b >> 4) | (((hb >> 6) & 3u) << 4)) - 32), float(int((q1c >> 4) | (((hc >> 6) & 3u) << 4)) - 32), float(int((q1d >> 4) | (((hd >> 6) & 3u) << 4)) - 32)), xv4[g + 24u]);
    }
    return fma(s0, a0, fma(s2, a2, fma(s4, a4, s6 * a6)));
}

kernel void gemv_q6_k_kernel(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]) {
    const uint r0 = tg_id * 8u + simd_id * 2u;
    if (r0 >= params.rows) return;
    const uint r1 = r0 + 1u;
    const bool has_r1 = (r1 < params.rows);
    const uint blocks = params.blocks_per_row;
    const uint total_chunks = blocks * 4u;
    const ulong row_bytes = ulong(blocks) * 210ul;
    const device uchar* p0 = weights + ulong(r0) * row_bytes;
    const device uchar* p1 = p0 + row_bytes;
    const device float4* x4 = reinterpret_cast<const device float4*>(x);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint c = lane_id; c < total_chunks; c += 32u) {
        const uint b = c >> 2, h = (c >> 1) & 1u, is = c & 1u;
        const device float4* xv4 = x4 + ulong(b) * 64ul + h * 32ul + is * 4u;
        acc0 += dot_q6k_chunk_dev(p0 + ulong(b) * 210ul, h, is, xv4);
        if (has_r1) acc1 += dot_q6k_chunk_dev(p1 + ulong(b) * 210ul, h, is, xv4);
    }
    const float sum0 = simd_sum(acc0), sum1 = simd_sum(acc1);
    if (lane_id == 0u) {
        y[r0] = sum0;
        if (has_r1) y[r1] = sum1;
    }
}

kernel void gemm_q4_k_batch(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemmParams& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]) {
    const uint row = tg_id.x * 8u + simd_id;
    if (row >= params.rows) return;
    const uint p_base = tg_id.y * 16u;
    const uint p_cnt = min(16u, params.n_particles - p_base);
    const uint blocks = params.blocks_per_row, cols = params.cols, total_chunks = blocks * 4u;
    const device uchar* row_ptr = weights + (ulong(row) * ulong(blocks) * 144ul);
    float acc[16];
    for (uint p = 0u; p < 16u; ++p) acc[p] = 0.0f;
    for (uint c = lane_id; c < total_chunks; c += 32u) {
        const uint b = c >> 2, chunk = c & 3u;
        const device uchar* blk = row_ptr + ulong(b) * 144ul;
        const half2 ddm = *reinterpret_cast<const device half2*>(blk);
        const float d = float(ddm.x), dmin = float(ddm.y);
        uchar sc1 = 0u, m1 = 0u, sc2 = 0u, m2 = 0u;
        get_scale_min_k4(chunk * 2u, blk + 4u, &sc1, &m1);
        get_scale_min_k4(chunk * 2u + 1u, blk + 4u, &sc2, &m2);
        const float d1 = d * float(sc1), mm1 = -dmin * float(m1);
        const float d2 = d * float(sc2), mm2 = -dmin * float(m2);
        const device uint* qw = reinterpret_cast<const device uint*>(blk + 16u + chunk * 32u);
        float w1[32], w2[32];
        for (uint l = 0u; l < 8u; ++l) {
            const uint w = qw[l], o = l * 4u;
            w1[o] = fma(d1, float(w & 15u), mm1); w1[o + 1u] = fma(d1, float((w >> 8) & 15u), mm1);
            w1[o + 2u] = fma(d1, float((w >> 16) & 15u), mm1); w1[o + 3u] = fma(d1, float((w >> 24) & 15u), mm1);
            w2[o] = fma(d2, float((w >> 4) & 15u), mm2); w2[o + 1u] = fma(d2, float((w >> 12) & 15u), mm2);
            w2[o + 2u] = fma(d2, float((w >> 20) & 15u), mm2); w2[o + 3u] = fma(d2, float((w >> 28) & 15u), mm2);
        }
        const ulong x_off = ulong(b) * 256ul + chunk * 64u;
        for (uint p = 0u; p < p_cnt; ++p) {
            const device float4* x1 = reinterpret_cast<const device float4*>(x + ulong(p_base + p) * ulong(cols) + x_off);
            const device float4* x2 = x1 + 8u;
            float s = 0.0f;
            for (uint l = 0u; l < 8u; ++l) {
                const uint o = l * 4u;
                s += dot(float4(w1[o], w1[o + 1u], w1[o + 2u], w1[o + 3u]), x1[l]);
                s += dot(float4(w2[o], w2[o + 1u], w2[o + 2u], w2[o + 3u]), x2[l]);
            }
            acc[p] += s;
        }
    }
    for (uint p = 0u; p < p_cnt; ++p) {
        const float s = simd_sum(acc[p]);
        if (lane_id == 0u) y[ulong(p_base + p) * ulong(params.rows) + row] = s;
    }
}

kernel void gemm_q6_k_batch(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemmParams& params [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]) {
    const uint row = tg_id.x * 8u + simd_id;
    if (row >= params.rows) return;
    const uint p_base = tg_id.y * 16u;
    const uint p_cnt = min(16u, params.n_particles - p_base);
    const uint blocks = params.blocks_per_row, cols = params.cols, total_chunks = blocks * 4u;
    const device uchar* row_ptr = weights + (ulong(row) * ulong(blocks) * 210ul);
    float acc[16];
    for (uint p = 0u; p < 16u; ++p) acc[p] = 0.0f;
    for (uint c = lane_id; c < total_chunks; c += 32u) {
        const uint b = c >> 2, h = (c >> 1) & 1u, is = c & 1u;
        const device uchar* blk = row_ptr + ulong(b) * 210ul;
        const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk + 208u)));
        const uint off = is * 16u;
        const device ushort* ql0 = reinterpret_cast<const device ushort*>(blk + h * 64u + off);
        const device ushort* ql1 = ql0 + 16u;
        const device ushort* qh0 = reinterpret_cast<const device ushort*>(blk + 128u + h * 32u + off);
        const device char* sc = reinterpret_cast<const device char*>(blk + 192u + h * 8u);
        const float s0 = d * float(sc[is]), s2 = d * float(sc[is + 2u]);
        const float s4 = d * float(sc[is + 4u]), s6 = d * float(sc[is + 6u]);
        float w0[16], w2[16], w4[16], w6[16];
        for (uint l = 0u; l < 8u; ++l) {
            const ushort u0 = ql0[l], u1 = ql1[l], uh = qh0[l];
            const uchar l0a = uchar(u0 & 255u), l0b = uchar(u0 >> 8), l1a = uchar(u1 & 255u), l1b = uchar(u1 >> 8);
            const uchar ha = uchar(uh & 255u), hb = uchar(uh >> 8);
            const uint k = l * 2u;
            w0[k] = s0 * float(int((l0a & 15u) | ((ha & 3u) << 4)) - 32); w0[k + 1u] = s0 * float(int((l0b & 15u) | ((hb & 3u) << 4)) - 32);
            w2[k] = s2 * float(int((l1a & 15u) | (((ha >> 2) & 3u) << 4)) - 32); w2[k + 1u] = s2 * float(int((l1b & 15u) | (((hb >> 2) & 3u) << 4)) - 32);
            w4[k] = s4 * float(int((l0a >> 4) | (((ha >> 4) & 3u) << 4)) - 32); w4[k + 1u] = s4 * float(int((l0b >> 4) | (((hb >> 4) & 3u) << 4)) - 32);
            w6[k] = s6 * float(int((l1a >> 4) | (((ha >> 6) & 3u) << 4)) - 32); w6[k + 1u] = s6 * float(int((l1b >> 4) | (((hb >> 6) & 3u) << 4)) - 32);
        }
        const ulong x_off = ulong(b) * 256ul + h * 128u + off;
        for (uint p = 0u; p < p_cnt; ++p) {
            const device float4* xv = reinterpret_cast<const device float4*>(x + ulong(p_base + p) * ulong(cols) + x_off);
            float s = 0.0f;
            for (uint l = 0u; l < 4u; ++l) {
                const uint k = l * 4u;
                s += dot(float4(w0[k], w0[k + 1u], w0[k + 2u], w0[k + 3u]), xv[l]);
                s += dot(float4(w2[k], w2[k + 1u], w2[k + 2u], w2[k + 3u]), xv[l + 8u]);
                s += dot(float4(w4[k], w4[k + 1u], w4[k + 2u], w4[k + 3u]), xv[l + 16u]);
                s += dot(float4(w6[k], w6[k + 1u], w6[k + 2u], w6[k + 3u]), xv[l + 24u]);
            }
            acc[p] += s;
        }
    }
    for (uint p = 0u; p < p_cnt; ++p) {
        const float s = simd_sum(acc[p]);
        if (lane_id == 0u) y[ulong(p_base + p) * ulong(params.rows) + row] = s;
    }
}
)MSL";

}

#endif
