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
    float acc = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        const device uchar* blk = row_ptr + ulong(b) * 66ul;
        const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk + 64u)));
        const device float4* xb = reinterpret_cast<const device float4*>(x + ulong(b) * 256ul);
        float bsum = 0.0f;
        if (lane < 16u) {
            const uint byte_off = lane * 4u;
            const device float4* xf = xb + lane * 4u;
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const uint u = uint(blk[byte_off + k]);
                const float4 v = xf[k];
                bsum += add_trit(v.x, u & 3u) + add_trit(v.y, (u >> 2u) & 3u) +
                        add_trit(v.z, (u >> 4u) & 3u) + add_trit(v.w, (u >> 6u) & 3u);
            }
        }
        acc += d * simd_sum(bsum);
    }
    if (lane == 0u) y[row] = acc;
}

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
                bsum += add_trit(xb[base + k], v % 3u);
                v /= 3u;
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
