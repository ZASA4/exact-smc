#ifndef EXACT_SMC_METAL_SHADERS_BASIC_H
#define EXACT_SMC_METAL_SHADERS_BASIC_H

namespace esmc_metal_shaders {

constexpr const char* kBasicMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct GemvParams {
    uint rows;
    uint blocks_per_row;
};

struct GemmParams {
    uint rows;
    uint blocks_per_row;
    uint n_particles;
    uint cols;
};

inline float dot_q8_blk_tg(const device uchar* blk_u8, threadgroup const float4* sx4) {
    const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk_u8)));
    const device ushort* blk = reinterpret_cast<const device ushort*>(blk_u8 + 2u);
    float bsum = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        const ushort w0 = blk[j * 4u + 0u];
        const ushort w1 = blk[j * 4u + 1u];
        const ushort w2 = blk[j * 4u + 2u];
        const ushort w3 = blk[j * 4u + 3u];
        const float4 q0 = float4(
            float(char(w0 & 0xFFu)), float(char(w0 >> 8)),
            float(char(w1 & 0xFFu)), float(char(w1 >> 8)));
        const float4 q1 = float4(
            float(char(w2 & 0xFFu)), float(char(w2 >> 8)),
            float(char(w3 & 0xFFu)), float(char(w3 >> 8)));
        bsum = fma(dot(q0, sx4[j * 2u]), 1.0f, fma(dot(q1, sx4[j * 2u + 1u]), 1.0f, bsum));
    }
    return d * bsum;
}

inline float dot_q4_blk_tg(const device uchar* blk_u8, threadgroup const float4* sx4) {
    const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk_u8)));
    const device ushort* blk = reinterpret_cast<const device ushort*>(blk_u8 + 2u);
    float bsum = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        const ushort w0 = blk[j * 2u + 0u];
        const ushort w1 = blk[j * 2u + 1u];
        const uchar q0 = uchar(w0 & 0xFFu), q1 = uchar(w0 >> 8);
        const uchar q2 = uchar(w1 & 0xFFu), q3 = uchar(w1 >> 8);
        const float4 vlo = float4(
            float(int(q0 & 0x0Fu) - 8), float(int(q1 & 0x0Fu) - 8),
            float(int(q2 & 0x0Fu) - 8), float(int(q3 & 0x0Fu) - 8));
        const float4 vhi = float4(
            float(int(q0 >> 4) - 8), float(int(q1 >> 4) - 8),
            float(int(q2 >> 4) - 8), float(int(q3 >> 4) - 8));
        bsum += dot(vlo, sx4[j]) + dot(vhi, sx4[j + 4u]);
    }
    return d * bsum;
}

kernel void gemv_q8_0_kernel(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]) {
    threadgroup float sx[2048];
    const uint row = tg_id * 8u + simd_id;
    const bool active = (row < params.rows);
    const uint blocks = params.blocks_per_row;
    const device uchar* row_ptr = weights + (ulong(active ? row : 0u) * ulong(blocks) * 34ul);
    float acc = 0.0f;
    for (uint base_b = 0u; base_b < blocks; base_b += 64u) {
        const uint tile_b = min(64u, blocks - base_b);
        const uint tile_elems = tile_b * 32u;
        const ulong x_base = ulong(base_b) * 32ul;
        for (uint idx = tid; idx < tile_elems; idx += 256u) {
            sx[idx] = x[x_base + idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint b = lane_id; b < tile_b; b += 32u) {
                acc += dot_q8_blk_tg(
                    row_ptr + ulong(base_b + b) * 34ul,
                    reinterpret_cast<threadgroup const float4*>(sx + b * 32u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sum = simd_sum(acc);
    if (active && lane_id == 0u) {
        y[row] = sum;
    }
}

kernel void gemv_q4_0_kernel(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]) {
    threadgroup float sx[2048];
    const uint row = tg_id * 8u + simd_id;
    const bool active = (row < params.rows);
    const uint blocks = params.blocks_per_row;
    const device uchar* row_ptr = weights + (ulong(active ? row : 0u) * ulong(blocks) * 18ul);
    float acc = 0.0f;
    for (uint base_b = 0u; base_b < blocks; base_b += 64u) {
        const uint tile_b = min(64u, blocks - base_b);
        const uint tile_elems = tile_b * 32u;
        const ulong x_base = ulong(base_b) * 32ul;
        for (uint idx = tid; idx < tile_elems; idx += 256u) {
            sx[idx] = x[x_base + idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint b = lane_id; b < tile_b; b += 32u) {
                acc += dot_q4_blk_tg(
                    row_ptr + ulong(base_b + b) * 18ul,
                    reinterpret_cast<threadgroup const float4*>(sx + b * 32u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sum = simd_sum(acc);
    if (active && lane_id == 0u) {
        y[row] = sum;
    }
}

kernel void gemm_q8_0_batch(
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
    const uint blocks = params.blocks_per_row;
    const uint cols = params.cols;
    const device uchar* row_ptr = weights + (ulong(row) * ulong(blocks) * 34ul);
    float acc[16];
    for (uint p = 0u; p < 16u; ++p) acc[p] = 0.0f;
    for (uint b = lane_id; b < blocks; b += 32u) {
        const device ushort* blk =
            reinterpret_cast<const device ushort*>(row_ptr + (ulong(b) * 34ul));
        const float d = float(as_type<half>(blk[0]));
        float w[32];
        for (uint j = 0u; j < 16u; ++j) {
            const ushort u = blk[1u + j];
            w[j * 2u + 0u] = d * float(char(u & 0xFFu));
            w[j * 2u + 1u] = d * float(char(u >> 8));
        }
        const ulong x_off = ulong(b) * 32ul;
        for (uint p = 0u; p < p_cnt; ++p) {
            const device float4* xv = reinterpret_cast<const device float4*>(
                x + ulong(p_base + p) * ulong(cols) + x_off);
            float bsum = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                const uint k = j * 4u;
                bsum += dot(float4(w[k], w[k + 1u], w[k + 2u], w[k + 3u]), xv[j]);
            }
            acc[p] += bsum;
        }
    }
    for (uint p = 0u; p < p_cnt; ++p) {
        const float s = simd_sum(acc[p]);
        if (lane_id == 0u) {
            y[ulong(p_base + p) * ulong(params.rows) + row] = s;
        }
    }
}

kernel void gemm_q4_0_batch(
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
    const uint blocks = params.blocks_per_row;
    const uint cols = params.cols;
    const device uchar* row_ptr = weights + (ulong(row) * ulong(blocks) * 18ul);
    float acc[16];
    for (uint p = 0u; p < 16u; ++p) acc[p] = 0.0f;
    for (uint b = lane_id; b < blocks; b += 32u) {
        const device ushort* blk =
            reinterpret_cast<const device ushort*>(row_ptr + (ulong(b) * 18ul));
        const float d = float(as_type<half>(blk[0]));
        float w[32];
        for (uint j = 0u; j < 8u; ++j) {
            const ushort u = blk[1u + j];
            const uchar q0 = uchar(u & 0xFFu);
            const uchar q1 = uchar(u >> 8);
            w[j * 2u + 0u] = d * float(int(q0 & 0x0Fu) - 8);
            w[j * 2u + 1u] = d * float(int(q1 & 0x0Fu) - 8);
            w[16u + j * 2u + 0u] = d * float(int(q0 >> 4) - 8);
            w[16u + j * 2u + 1u] = d * float(int(q1 >> 4) - 8);
        }
        const ulong x_off = ulong(b) * 32ul;
        for (uint p = 0u; p < p_cnt; ++p) {
            const device float4* xv = reinterpret_cast<const device float4*>(
                x + ulong(p_base + p) * ulong(cols) + x_off);
            float bsum = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                const uint k = j * 4u;
                bsum += dot(float4(w[k], w[k + 1u], w[k + 2u], w[k + 3u]), xv[j]);
            }
            acc[p] += bsum;
        }
    }
    for (uint p = 0u; p < p_cnt; ++p) {
        const float s = simd_sum(acc[p]);
        if (lane_id == 0u) {
            y[ulong(p_base + p) * ulong(params.rows) + row] = s;
        }
    }
}
)MSL";

}

#endif
