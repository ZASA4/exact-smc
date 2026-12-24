#ifndef EXACT_SMC_METAL_SHADERS_BASIC_H
#define EXACT_SMC_METAL_SHADERS_BASIC_H

namespace esmc_metal_shaders {

constexpr const char* kBasicMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct GemvParams { uint rows; uint blocks_per_row; };
struct FusedQkvParams { uint q_rows; uint kv_rows; uint blocks_per_row; };
struct GemmParams { uint rows; uint blocks_per_row; uint n_particles; uint cols; };

inline float dot_q8_blk_ptr(const threadgroup uchar* blk_u8, thread const float4* xv) {
    const float d = float(as_type<half>(*reinterpret_cast<const threadgroup ushort*>(blk_u8)));
    const threadgroup char* qs = reinterpret_cast<const threadgroup char*>(blk_u8 + 2u);
    float bsum = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint k = j * 4u;
        const float4 q = float4(float(qs[k]), float(qs[k + 1u]), float(qs[k + 2u]), float(qs[k + 3u]));
        bsum += dot(q, xv[j]);
    }
    return d * bsum;
}

inline float dot_q8_blk_dev(const device uchar* blk_u8, const device float4* xv) {
    const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk_u8)));
    const device char* qs = reinterpret_cast<const device char*>(blk_u8 + 2u);
    float bsum = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint k = j * 4u;
        const float4 q = float4(float(qs[k]), float(qs[k + 1u]), float(qs[k + 2u]), float(qs[k + 3u]));
        bsum += dot(q, xv[j]);
    }
    return d * bsum;
}

inline float dot_q4_blk_ptr(const threadgroup uchar* blk_u8, thread const float4* xv) {
    const float d = float(as_type<half>(*reinterpret_cast<const threadgroup ushort*>(blk_u8)));
    const threadgroup ushort* blk = reinterpret_cast<const threadgroup ushort*>(blk_u8 + 2u);
    float bsum0 = 0.0f, bsum1 = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const ushort w0 = blk[j * 2u], w1 = blk[j * 2u + 1u];
        const uchar q0 = uchar(w0 & 0xFFu), q1 = uchar(w0 >> 8);
        const uchar q2 = uchar(w1 & 0xFFu), q3 = uchar(w1 >> 8);
        bsum0 += dot(float4(float(q0 & 15u), float(q1 & 15u), float(q2 & 15u), float(q3 & 15u)) - 8.0f, xv[j]);
        bsum1 += dot(float4(float(q0 >> 4), float(q1 >> 4), float(q2 >> 4), float(q3 >> 4)) - 8.0f, xv[j + 4u]);
    }
    return d * (bsum0 + bsum1);
}

inline float dot_q4_blk_dev(const device uchar* blk_u8, const device float4* xv) {
    const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk_u8)));
    const device ushort* blk = reinterpret_cast<const device ushort*>(blk_u8 + 2u);
    float bsum0 = 0.0f, bsum1 = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const ushort w0 = blk[j * 2u], w1 = blk[j * 2u + 1u];
        const uchar q0 = uchar(w0 & 0xFFu), q1 = uchar(w0 >> 8);
        const uchar q2 = uchar(w1 & 0xFFu), q3 = uchar(w1 >> 8);
        bsum0 += dot(float4(float(q0 & 15u), float(q1 & 15u), float(q2 & 15u), float(q3 & 15u)) - 8.0f, xv[j]);
        bsum1 += dot(float4(float(q0 >> 4), float(q1 >> 4), float(q2 >> 4), float(q3 >> 4)) - 8.0f, xv[j + 4u]);
    }
    return d * (bsum0 + bsum1);
}

// 32 blocks of Q8_0 = 1088 B = 68 exact uint4 coalesced 128-bit loads; 2 rows/simdgroup reuse x.
kernel void gemv_q8_0_kernel(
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
    const ulong row_bytes = ulong(blocks) * 34ul;
    const device uchar* p0 = weights + ulong(r0) * row_bytes;
    const device uchar* p1 = p0 + row_bytes;
    const device float4* x4 = reinterpret_cast<const device float4*>(x);
    const bool aligned = ((ulong(p0) & 15ul) == 0ul) && ((row_bytes & 15ul) == 0ul);
    threadgroup uint4 tg_buf0[4][68];
    threadgroup uint4 tg_buf1[4][68];
    float acc0 = 0.0f, acc1 = 0.0f;
    uint b0 = 0u;
    if (aligned) {
        for (; b0 + 32u <= blocks; b0 += 32u) {
            const device uint4* s0 = reinterpret_cast<const device uint4*>(p0 + ulong(b0) * 34ul);
            const device uint4* s1 = reinterpret_cast<const device uint4*>(p1 + ulong(b0) * 34ul);
            for (uint i = lane_id; i < 68u; i += 32u) {
                tg_buf0[simd_id][i] = s0[i];
                if (has_r1) tg_buf1[simd_id][i] = s1[i];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const device float4* xb = x4 + ulong(b0 + lane_id) * 8ul;
            float4 xv[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) xv[j] = xb[j];
            const threadgroup uchar* b0p = reinterpret_cast<const threadgroup uchar*>(tg_buf0[simd_id]) + lane_id * 34u;
            acc0 += dot_q8_blk_ptr(b0p, xv);
            if (has_r1) {
                const threadgroup uchar* b1p = reinterpret_cast<const threadgroup uchar*>(tg_buf1[simd_id]) + lane_id * 34u;
                acc1 += dot_q8_blk_ptr(b1p, xv);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint b = b0 + lane_id; b < blocks; b += 32u) {
        acc0 += dot_q8_blk_dev(p0 + ulong(b) * 34ul, x4 + ulong(b) * 8ul);
        if (has_r1) acc1 += dot_q8_blk_dev(p1 + ulong(b) * 34ul, x4 + ulong(b) * 8ul);
    }
    const float sum0 = simd_sum(acc0);
    const float sum1 = simd_sum(acc1);
    if (lane_id == 0u) {
        y[r0] = sum0;
        if (has_r1) y[r1] = sum1;
    }
}

// 32 blocks of Q4_0 = 576 B = 36 exact uint4 coalesced 128-bit loads; 2 rows/simdgroup reuse x.
kernel void gemv_q4_0_kernel(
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
    const ulong row_bytes = ulong(blocks) * 18ul;
    const device uchar* p0 = weights + ulong(r0) * row_bytes;
    const device uchar* p1 = p0 + row_bytes;
    const device float4* x4 = reinterpret_cast<const device float4*>(x);
    const bool aligned = ((ulong(p0) & 15ul) == 0ul) && ((row_bytes & 15ul) == 0ul);
    threadgroup uint4 tg_buf0[4][36];
    threadgroup uint4 tg_buf1[4][36];
    float acc0 = 0.0f, acc1 = 0.0f;
    uint b0 = 0u;
    if (aligned) {
        for (; b0 + 32u <= blocks; b0 += 32u) {
            const device uint4* s0 = reinterpret_cast<const device uint4*>(p0 + ulong(b0) * 18ul);
            const device uint4* s1 = reinterpret_cast<const device uint4*>(p1 + ulong(b0) * 18ul);
            for (uint i = lane_id; i < 36u; i += 32u) {
                tg_buf0[simd_id][i] = s0[i];
                if (has_r1) tg_buf1[simd_id][i] = s1[i];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const device float4* xb = x4 + ulong(b0 + lane_id) * 8ul;
            float4 xv[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) xv[j] = xb[j];
            const threadgroup uchar* b0p = reinterpret_cast<const threadgroup uchar*>(tg_buf0[simd_id]) + lane_id * 18u;
            acc0 += dot_q4_blk_ptr(b0p, xv);
            if (has_r1) {
                const threadgroup uchar* b1p = reinterpret_cast<const threadgroup uchar*>(tg_buf1[simd_id]) + lane_id * 18u;
                acc1 += dot_q4_blk_ptr(b1p, xv);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint b = b0 + lane_id; b < blocks; b += 32u) {
        acc0 += dot_q4_blk_dev(p0 + ulong(b) * 18ul, x4 + ulong(b) * 8ul);
        if (has_r1) acc1 += dot_q4_blk_dev(p1 + ulong(b) * 18ul, x4 + ulong(b) * 8ul);
    }
    const float sum0 = simd_sum(acc0);
    const float sum1 = simd_sum(acc1);
    if (lane_id == 0u) {
        y[r0] = sum0;
        if (has_r1) y[r1] = sum1;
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
        const device ushort* blk = reinterpret_cast<const device ushort*>(row_ptr + (ulong(b) * 34ul));
        const float d = float(as_type<half>(blk[0]));
        float w[32];
        for (uint j = 0u; j < 16u; ++j) {
            const ushort u = blk[1u + j];
            w[j * 2u] = d * float(char(u & 0xFFu));
            w[j * 2u + 1u] = d * float(char(u >> 8));
        }
        const ulong x_off = ulong(b) * 32ul;
        for (uint p = 0u; p < p_cnt; ++p) {
            const device float4* xv = reinterpret_cast<const device float4*>(x + ulong(p_base + p) * ulong(cols) + x_off);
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
        if (lane_id == 0u) y[ulong(p_base + p) * ulong(params.rows) + row] = s;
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
        const device ushort* blk = reinterpret_cast<const device ushort*>(row_ptr + (ulong(b) * 18ul));
        const float d = float(as_type<half>(blk[0]));
        float w[32];
        for (uint j = 0u; j < 8u; ++j) {
            const ushort u = blk[1u + j];
            const uchar q0 = uchar(u & 0xFFu), q1 = uchar(u >> 8);
            w[j * 2u] = d * float(int(q0 & 0x0Fu) - 8);
            w[j * 2u + 1u] = d * float(int(q1 & 0x0Fu) - 8);
            w[16u + j * 2u] = d * float(int(q0 >> 4) - 8);
            w[16u + j * 2u + 1u] = d * float(int(q1 >> 4) - 8);
        }
        const ulong x_off = ulong(b) * 32ul;
        for (uint p = 0u; p < p_cnt; ++p) {
            const device float4* xv = reinterpret_cast<const device float4*>(x + ulong(p_base + p) * ulong(cols) + x_off);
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
        if (lane_id == 0u) y[ulong(p_base + p) * ulong(params.rows) + row] = s;
    }
}
)MSL";

}

#endif
