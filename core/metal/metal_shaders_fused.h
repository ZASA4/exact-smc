#ifndef EXACT_SMC_METAL_SHADERS_FUSED_H
#define EXACT_SMC_METAL_SHADERS_FUSED_H

namespace esmc_metal_shaders {

constexpr const char* kFusedMslSource = R"MSL(
kernel void gemv_fused_qkv_q8_0(
    device const uchar* w_q [[buffer(0)]],
    device const uchar* w_k [[buffer(1)]],
    device const uchar* w_v [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* out_q [[buffer(4)]],
    device float* out_k [[buffer(5)]],
    device float* out_v [[buffer(6)]],
    constant FusedQkvParams& params [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]) {
    const uint row = tg_id * 2u + simd_id;
    const bool do_q = (row < params.q_rows);
    const bool do_kv = (row < params.kv_rows);
    if (!do_q && !do_kv) return;
    const uint blocks = params.blocks_per_row;
    const ulong row_off = ulong(row) * ulong(blocks) * 34ul;
    const device uchar* pq = w_q + row_off;
    const device uchar* pk = w_k + row_off;
    const device uchar* pv = w_v + row_off;
    const device float4* x4 = reinterpret_cast<const device float4*>(x);
    float aq = 0.0f, ak = 0.0f, av = 0.0f;
    for (uint b = lane_id; b < blocks; b += 32u) {
        const device float4* xb = x4 + ulong(b) * 8ul;
        const ulong bo = ulong(b) * 34ul;
        if (do_q) aq += dot_q8_blk_dev(pq + bo, xb);
        if (do_kv) {
            ak += dot_q8_blk_dev(pk + bo, xb);
            av += dot_q8_blk_dev(pv + bo, xb);
        }
    }
    if (do_q) {
        const float sq = simd_sum(aq);
        if (lane_id == 0u) out_q[row] = sq;
    }
    if (do_kv) {
        const float sk = simd_sum(ak);
        const float sv = simd_sum(av);
        if (lane_id == 0u) {
            out_k[row] = sk;
            out_v[row] = sv;
        }
    }
}

kernel void gemv_fused_qkv_q4_k(
    device const uchar* w_q [[buffer(0)]],
    device const uchar* w_k [[buffer(1)]],
    device const uchar* w_v [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device float* out_q [[buffer(4)]],
    device float* out_k [[buffer(5)]],
    device float* out_v [[buffer(6)]],
    constant FusedQkvParams& params [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]) {
    const uint row = tg_id * 2u + simd_id;
    const bool do_q = (row < params.q_rows);
    const bool do_kv = (row < params.kv_rows);
    if (!do_q && !do_kv) return;
    const uint blocks = params.blocks_per_row;
    const uint total_chunks = blocks * 4u;
    const ulong row_off = ulong(row) * ulong(blocks) * 144ul;
    const device uchar* pq = w_q + row_off;
    const device uchar* pk = w_k + row_off;
    const device uchar* pv = w_v + row_off;
    const device float4* x4 = reinterpret_cast<const device float4*>(x);
    float aq = 0.0f, ak = 0.0f, av = 0.0f;
    for (uint c = lane_id; c < total_chunks; c += 32u) {
        const uint b = c >> 2;
        const uint chunk = c & 3u;
        const ulong bo = ulong(b) * 144ul;
        const device float4* xc = x4 + ulong(c) * 16ul;
        if (do_q) aq += dot_q4k_chunk_dev(pq + bo, chunk, xc);
        if (do_kv) {
            ak += dot_q4k_chunk_dev(pk + bo, chunk, xc);
            av += dot_q4k_chunk_dev(pv + bo, chunk, xc);
        }
    }
    if (do_q) {
        const float sq = simd_sum(aq);
        if (lane_id == 0u) out_q[row] = sq;
    }
    if (do_kv) {
        const float sk = simd_sum(ak);
        const float sv = simd_sum(av);
        if (lane_id == 0u) {
            out_k[row] = sk;
            out_v[row] = sv;
        }
    }
}

kernel void gemv_fused_swiglu_q8_0(
    device const uchar* w_gate [[buffer(0)]],
    device const uchar* w_up [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* out_y [[buffer(3)]],
    constant GemvParams& params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]) {
    const uint row = tg_id * 2u + simd_id;
    if (row >= params.rows) return;
    const uint blocks = params.blocks_per_row;
    const ulong row_off = ulong(row) * ulong(blocks) * 34ul;
    const device uchar* pg = w_gate + row_off;
    const device uchar* pu = w_up + row_off;
    const device float4* x4 = reinterpret_cast<const device float4*>(x);
    float ag = 0.0f, au = 0.0f;
    for (uint b = lane_id; b < blocks; b += 32u) {
        const ulong bo = ulong(b) * 34ul;
        const device float4* xb = x4 + ulong(b) * 8ul;
        ag += dot_q8_blk_dev(pg + bo, xb);
        au += dot_q8_blk_dev(pu + bo, xb);
    }
    const float g = simd_sum(ag);
    const float u = simd_sum(au);
    if (lane_id == 0u) {
        out_y[row] = (g / (1.0f + exp(-g))) * u;
    }
}

kernel void gemv_fused_swiglu_q4_k(
    device const uchar* w_gate [[buffer(0)]],
    device const uchar* w_up [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* out_y [[buffer(3)]],
    constant GemvParams& params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]) {
    const uint row = tg_id * 2u + simd_id;
    if (row >= params.rows) return;
    const uint blocks = params.blocks_per_row;
    const uint total_chunks = blocks * 4u;
    const ulong row_off = ulong(row) * ulong(blocks) * 144ul;
    const device uchar* pg = w_gate + row_off;
    const device uchar* pu = w_up + row_off;
    const device float4* x4 = reinterpret_cast<const device float4*>(x);
    float ag = 0.0f, au = 0.0f;
    for (uint c = lane_id; c < total_chunks; c += 32u) {
        const uint b = c >> 2;
        const uint chunk = c & 3u;
        const ulong bo = ulong(b) * 144ul;
        const device float4* xc = x4 + ulong(c) * 16ul;
        ag += dot_q4k_chunk_dev(pg + bo, chunk, xc);
        au += dot_q4k_chunk_dev(pu + bo, chunk, xc);
    }
    const float g = simd_sum(ag);
    const float u = simd_sum(au);
    if (lane_id == 0u) {
        out_y[row] = (g / (1.0f + exp(-g))) * u;
    }
}
)MSL";

}

#endif
