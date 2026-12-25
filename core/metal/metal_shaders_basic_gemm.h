#ifndef EXACT_SMC_METAL_SHADERS_BASIC_GEMM_H
#define EXACT_SMC_METAL_SHADERS_BASIC_GEMM_H

namespace esmc_metal_shaders {

constexpr const char* kBasicGemmMslSource = R"MSL(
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
