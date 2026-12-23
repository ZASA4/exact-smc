#ifndef EXACT_SMC_METAL_SHADERS_H
#define EXACT_SMC_METAL_SHADERS_H

namespace esmc_metal_shaders {

constexpr const char* kGemvMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct GemvParams {
    uint rows;
    uint blocks_per_row;
};

inline void get_scale_min_k4(uint j, const device uchar* q, thread uchar* d, thread uchar* m) {
    if (j < 4u) {
        *d = uchar(q[j] & 63u);
        *m = uchar(q[j + 4u] & 63u);
    } else {
        *d = uchar((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4));
        *m = uchar((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
    }
}

kernel void gemv_q8_0_kernel(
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
    const device uchar* row_ptr = weights + (ulong(row) * ulong(blocks) * 34ul);
    float acc = 0.0f;
    for (uint b = lane_id; b < blocks; b += 32u) {
        const device uchar* blk = row_ptr + (ulong(b) * 34ul);
        const ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);
        const float d = float(as_type<half>(d_bits));
        const device char* qs = reinterpret_cast<const device char*>(blk + 2);
        const device float4* xv = reinterpret_cast<const device float4*>(x + (ulong(b) * 32ul));
        float bsum = 0.0f;
        for (uint j = 0; j < 8u; ++j) {
            const float4 xx = xv[j];
            const uint off = j * 4u;
            const float4 qv = float4(float(qs[off + 0u]), float(qs[off + 1u]),
                                     float(qs[off + 2u]), float(qs[off + 3u]));
            bsum += dot(qv, xx);
        }
        acc = fma(d, bsum, acc);
    }
    const float sum = simd_sum(acc);
    if (lane_id == 0u) {
        y[row] = sum;
    }
}

kernel void gemv_q4_0_kernel(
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
    const device uchar* row_ptr = weights + (ulong(row) * ulong(blocks) * 18ul);
    float acc = 0.0f;
    for (uint b = lane_id; b < blocks; b += 32u) {
        const device uchar* blk = row_ptr + (ulong(b) * 18ul);
        const ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);
        const float d = float(as_type<half>(d_bits));
        const device uchar* qs = blk + 2;
        const device float4* xv_lo = reinterpret_cast<const device float4*>(x + (ulong(b) * 32ul));
        const device float4* xv_hi = xv_lo + 4u;
        float bsum = 0.0f;
        for (uint j = 0; j < 4u; ++j) {
            const uint off = j * 4u;
            const uchar q0 = qs[off + 0u];
            const uchar q1 = qs[off + 1u];
            const uchar q2 = qs[off + 2u];
            const uchar q3 = qs[off + 3u];
            const float4 vlo = float4(float(int(q0 & 0x0Fu) - 8), float(int(q1 & 0x0Fu) - 8),
                                      float(int(q2 & 0x0Fu) - 8), float(int(q3 & 0x0Fu) - 8));
            const float4 vhi = float4(float(int(q0 >> 4) - 8), float(int(q1 >> 4) - 8),
                                      float(int(q2 >> 4) - 8), float(int(q3 >> 4) - 8));
            bsum += dot(vlo, xv_lo[j]) + dot(vhi, xv_hi[j]);
        }
        acc = fma(d, bsum, acc);
    }
    const float sum = simd_sum(acc);
    if (lane_id == 0u) {
        y[row] = sum;
    }
}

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
    float acc = 0.0f;
    for (uint c = lane_id; c < total_chunks; c += 32u) {
        const uint b = c >> 2;
        const uint chunk = c & 3u;
        const device uchar* blk = row_ptr + (ulong(b) * 144ul);
        const ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);
        const ushort dm_bits = ushort(blk[2]) | (ushort(blk[3]) << 8);
        const float d = float(as_type<half>(d_bits));
        const float dmin = float(as_type<half>(dm_bits));
        const device uchar* scales = blk + 4u;
        const uint is = chunk * 2u;
        uchar sc1 = 0u, m1 = 0u, sc2 = 0u, m2 = 0u;
        get_scale_min_k4(is, scales, &sc1, &m1);
        get_scale_min_k4(is + 1u, scales, &sc2, &m2);
        const float d1 = d * float(sc1);
        const float mm1 = -dmin * float(m1);
        const float d2 = d * float(sc2);
        const float mm2 = -dmin * float(m2);
        const device uchar* q = blk + 16u + chunk * 32u;
        const device float4* x1 = reinterpret_cast<const device float4*>(x + (ulong(b) * 256ul) + chunk * 64u);
        const device float4* x2 = x1 + 8u;
        float qsum1 = 0.0f, xsum1 = 0.0f;
        float qsum2 = 0.0f, xsum2 = 0.0f;
        for (uint l = 0; l < 8u; ++l) {
            const uint off = l * 4u;
            const uchar q0 = q[off + 0u];
            const uchar q1 = q[off + 1u];
            const uchar q2 = q[off + 2u];
            const uchar q3 = q[off + 3u];
            const float4 xx1 = x1[l];
            const float4 xx2 = x2[l];
            const float4 vlo = float4(float(q0 & 0x0Fu), float(q1 & 0x0Fu),
                                      float(q2 & 0x0Fu), float(q3 & 0x0Fu));
            const float4 vhi = float4(float(q0 >> 4), float(q1 >> 4),
                                      float(q2 >> 4), float(q3 >> 4));
            qsum1 += dot(vlo, xx1);
            xsum1 += xx1.x + xx1.y + xx1.z + xx1.w;
            qsum2 += dot(vhi, xx2);
            xsum2 += xx2.x + xx2.y + xx2.z + xx2.w;
        }
        acc = fma(d1, qsum1, fma(mm1, xsum1, acc));
        acc = fma(d2, qsum2, fma(mm2, xsum2, acc));
    }
    const float sum = simd_sum(acc);
    if (lane_id == 0u) {
        y[row] = sum;
    }
}

kernel void gemv_q6_k_kernel(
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
    const device uchar* row_ptr = weights + (ulong(row) * ulong(blocks) * 210ul);
    float acc = 0.0f;
    for (uint c = lane_id; c < total_chunks; c += 32u) {
        const uint b = c >> 2;
        const uint half_idx = (c >> 1) & 1u;
        const uint is = c & 1u;
        const device uchar* blk = row_ptr + (ulong(b) * 210ul);
        const ushort d_bits = ushort(blk[208]) | (ushort(blk[209]) << 8);
        const float d = float(as_type<half>(d_bits));
        const uint off = is * 16u;
        const device uchar* ql = blk + half_idx * 64u + off;
        const device uchar* qh = blk + 128u + half_idx * 32u + off;
        const device char* sc = reinterpret_cast<const device char*>(blk + 192u + half_idx * 8u);
        const float s0 = d * float(sc[is + 0u]);
        const float s2 = d * float(sc[is + 2u]);
        const float s4 = d * float(sc[is + 4u]);
        const float s6 = d * float(sc[is + 6u]);
        const device float4* xv = reinterpret_cast<const device float4*>(
            x + (ulong(b) * 256ul) + half_idx * 128u + off);
        float a0 = 0.0f, a2 = 0.0f, a4 = 0.0f, a6 = 0.0f;
        for (uint l = 0; l < 4u; ++l) {
            const uint k = l * 4u;
            const uchar l0_0 = ql[k + 0u], l0_1 = ql[k + 1u], l0_2 = ql[k + 2u], l0_3 = ql[k + 3u];
            const uchar l1_0 = ql[k + 32u], l1_1 = ql[k + 33u], l1_2 = ql[k + 34u], l1_3 = ql[k + 35u];
            const uchar h0 = qh[k + 0u], h1 = qh[k + 1u], h2 = qh[k + 2u], h3 = qh[k + 3u];
            const float4 q1 = float4(
                float(int((l0_0 & 0x0Fu) | ((h0 & 3u) << 4)) - 32),
                float(int((l0_1 & 0x0Fu) | ((h1 & 3u) << 4)) - 32),
                float(int((l0_2 & 0x0Fu) | ((h2 & 3u) << 4)) - 32),
                float(int((l0_3 & 0x0Fu) | ((h3 & 3u) << 4)) - 32));
            const float4 q2 = float4(
                float(int((l1_0 & 0x0Fu) | (((h0 >> 2) & 3u) << 4)) - 32),
                float(int((l1_1 & 0x0Fu) | (((h1 >> 2) & 3u) << 4)) - 32),
                float(int((l1_2 & 0x0Fu) | (((h2 >> 2) & 3u) << 4)) - 32),
                float(int((l1_3 & 0x0Fu) | (((h3 >> 2) & 3u) << 4)) - 32));
            const float4 q3 = float4(
                float(int((l0_0 >> 4) | (((h0 >> 4) & 3u) << 4)) - 32),
                float(int((l0_1 >> 4) | (((h1 >> 4) & 3u) << 4)) - 32),
                float(int((l0_2 >> 4) | (((h2 >> 4) & 3u) << 4)) - 32),
                float(int((l0_3 >> 4) | (((h3 >> 4) & 3u) << 4)) - 32));
            const float4 q4 = float4(
                float(int((l1_0 >> 4) | (((h0 >> 6) & 3u) << 4)) - 32),
                float(int((l1_1 >> 4) | (((h1 >> 6) & 3u) << 4)) - 32),
                float(int((l1_2 >> 4) | (((h2 >> 6) & 3u) << 4)) - 32),
                float(int((l1_3 >> 4) | (((h3 >> 6) & 3u) << 4)) - 32));
            a0 += dot(q1, xv[l]);
            a2 += dot(q2, xv[l + 8u]);
            a4 += dot(q3, xv[l + 16u]);
            a6 += dot(q4, xv[l + 24u]);
        }
        acc = fma(s0, a0, fma(s2, a2, fma(s4, a4, fma(s6, a6, acc))));
    }
    const float sum = simd_sum(acc);
    if (lane_id == 0u) {
        y[row] = sum;
    }
}
)MSL";

}

#endif
