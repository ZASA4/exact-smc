#ifndef EXACT_SMC_METAL_TERNARY_SHADERS_H
#define EXACT_SMC_METAL_TERNARY_SHADERS_H

namespace esmc_metal_shaders {

constexpr const char* kTernaryMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct TernaryParams {
    uint rows;
    uint blocks_per_row;
};

inline float add_trit(float x, uint code) {
    return (code == 2u) ? x : ((code == 0u) ? -x : 0.0f);
}

// 32-lane coalesced ushort load for TQ2_0 (64 bytes qs = 32 ushorts = 1 ushort per lane, 2 float4s).
kernel void gemv_tq2_0_kernel(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant TernaryParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg_id * 4u + sg_id;
    if (row >= p.rows) return;
    const uint blocks = p.blocks_per_row;
    const device uchar* row_ptr = weights + ulong(row) * ulong(blocks) * 66ul;
    const device float4* x4 = reinterpret_cast<const device float4*>(x);
    float acc = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        const device uchar* blk = row_ptr + ulong(b) * 66ul;
        const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk + 64u)));
        const ushort q16 = *reinterpret_cast<const device ushort*>(blk + lane * 2u);
        const device float4* xf = x4 + ulong(b) * 64ul + lane * 2u;
        const float4 v0 = xf[0], v1 = xf[1];
        const uint lo = uint(q16 & 0xFFu), hi = uint(q16 >> 8);
        const float bsum =
            add_trit(v0.x, lo & 3u) + add_trit(v0.y, (lo >> 2u) & 3u) +
            add_trit(v0.z, (lo >> 4u) & 3u) + add_trit(v0.w, (lo >> 6u) & 3u) +
            add_trit(v1.x, hi & 3u) + add_trit(v1.y, (hi >> 2u) & 3u) +
            add_trit(v1.z, (hi >> 4u) & 3u) + add_trit(v1.w, (hi >> 6u) & 3u);
        acc += d * simd_sum(bsum);
    }
    if (lane == 0u) y[row] = acc;
}

// Fast base-3 division-free TQ1_0 kernel (multiply-shift (v*171)>>9 exact for v in [0,242]).
kernel void gemv_tq1_0_kernel(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant TernaryParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg_id * 4u + sg_id;
    if (row >= p.rows) return;
    const uint blocks = p.blocks_per_row;
    const device uchar* row_ptr = weights + ulong(row) * ulong(blocks) * 54ul;
    float acc = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        const device uchar* blk = row_ptr + ulong(b) * 54ul;
        const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk + 52u)));
        const device float* xb = x + ulong(b) * 256ul;
        float bsum = 0.0f;
        for (uint j = lane; j < 48u; j += 32u) {
            uint v = uint(blk[j]);
            const uint base = j * 5u;
            #pragma unroll
            for (uint k = 0u; k < 5u; ++k) {
                const uint q = (v * 171u) >> 9u;
                bsum += add_trit(xb[base + k], v - q * 3u);
                v = q;
            }
        }
        if (lane < 4u) {
            const uint hv = uint(blk[48u + lane]);
            const uint base = 240u + lane * 4u;
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                bsum += add_trit(xb[base + k], (hv >> (k * 2u)) & 3u);
            }
        }
        acc += d * simd_sum(bsum);
    }
    if (lane == 0u) y[row] = acc;
}
)MSL";

}

#endif
