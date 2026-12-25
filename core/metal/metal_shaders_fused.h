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

inline float2 dot_q8_blk_pair_dev(const device uchar* pg, const device uchar* pu, const device float4* x4) {
    const float dg = float(as_type<half>(*reinterpret_cast<const device ushort*>(pg)));
    const float du = float(as_type<half>(*reinterpret_cast<const device ushort*>(pu)));
    const device packed_char4* cg = reinterpret_cast<const device packed_char4*>(pg + 2u);
    const device packed_char4* cu = reinterpret_cast<const device packed_char4*>(pu + 2u);
    float ag = 0.0f, au = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const float4 xx = x4[j];
        const packed_char4 vg = cg[j];
        const packed_char4 vu = cu[j];
        ag += dot(float4(float(vg.x), float(vg.y), float(vg.z), float(vg.w)), xx);
        au += dot(float4(float(vu.x), float(vu.y), float(vu.z), float(vu.w)), xx);
    }
    return float2(dg * ag, du * au);
}

inline float2 dot_q4k_chunk_pair_dev(const device uchar* bg, const device uchar* bu, uint chunk, const device float4* x1) {
    const half2 ddm_g = *reinterpret_cast<const device half2*>(bg);
    const half2 ddm_u = *reinterpret_cast<const device half2*>(bu);
    uchar scg1 = 0u, mg1 = 0u, scg2 = 0u, mg2 = 0u;
    uchar scu1 = 0u, mu1 = 0u, scu2 = 0u, mu2 = 0u;
    get_scale_min_k4(chunk * 2u, bg + 4u, &scg1, &mg1);
    get_scale_min_k4(chunk * 2u + 1u, bg + 4u, &scg2, &mg2);
    get_scale_min_k4(chunk * 2u, bu + 4u, &scu1, &mu1);
    get_scale_min_k4(chunk * 2u + 1u, bu + 4u, &scu2, &mu2);
    const device uint4* qg4 = reinterpret_cast<const device uint4*>(bg + 16u + chunk * 32u);
    const device uint4* qu4 = reinterpret_cast<const device uint4*>(bu + 16u + chunk * 32u);
    const device float4* x2 = x1 + 8u;
    float qg1 = 0.0f, qg2 = 0.0f, qu1 = 0.0f, qu2 = 0.0f, xs1 = 0.0f, xs2 = 0.0f;
    #pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
        const uint4 vg = qg4[p], vu = qu4[p];
        const uint wg[4] = {vg.x, vg.y, vg.z, vg.w};
        const uint wu[4] = {vu.x, vu.y, vu.z, vu.w};
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint l = p * 4u + j;
            const float4 xx1 = x1[l], xx2 = x2[l];
            xs1 += xx1.x + xx1.y + xx1.z + xx1.w;
            xs2 += xx2.x + xx2.y + xx2.z + xx2.w;
            const uint g = wg[j], u = wu[j];
            qg1 += dot(float4(float(g & 15u), float((g >> 8) & 15u), float((g >> 16) & 15u), float((g >> 24) & 15u)), xx1);
            qg2 += dot(float4(float((g >> 4) & 15u), float((g >> 12) & 15u), float((g >> 20) & 15u), float((g >> 28) & 15u)), xx2);
            qu1 += dot(float4(float(u & 15u), float((u >> 8) & 15u), float((u >> 16) & 15u), float((u >> 24) & 15u)), xx1);
            qu2 += dot(float4(float((u >> 4) & 15u), float((u >> 12) & 15u), float((u >> 20) & 15u), float((u >> 28) & 15u)), xx2);
        }
    }
    const float dg = float(ddm_g.x), dmg = -float(ddm_g.y);
    const float du = float(ddm_u.x), dmu = -float(ddm_u.y);
    const float rg = fma(dg * float(scg1), qg1, fma(dmg * float(mg1), xs1, fma(dg * float(scg2), qg2, dmg * float(mg2) * xs2)));
    const float ru = fma(du * float(scu1), qu1, fma(dmu * float(mu1), xs1, fma(du * float(scu2), qu2, dmu * float(mu2) * xs2)));
    return float2(rg, ru);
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
    const uint row = tg_id * 4u + simd_id;
    if (row >= params.rows) return;
    const uint blocks = params.blocks_per_row;
    const ulong row_off = ulong(row) * ulong(blocks) * 34ul;
    const device uchar* pg = w_gate + row_off;
    const device uchar* pu = w_up + row_off;
    const device float4* x4 = reinterpret_cast<const device float4*>(x);
    float ag = 0.0f, au = 0.0f;
    for (uint b = lane_id; b < blocks; b += 32u) {
        const ulong bo = ulong(b) * 34ul;
        const float2 p = dot_q8_blk_pair_dev(pg + bo, pu + bo, x4 + ulong(b) * 8ul);
        ag += p.x; au += p.y;
    }
    const float g = simd_sum(ag), u = simd_sum(au);
    if (lane_id == 0u) out_y[row] = (g / (1.0f + exp(-g))) * u;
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
    const uint row = tg_id * 4u + simd_id;
    if (row >= params.rows) return;
    const uint blocks = params.blocks_per_row;
    const uint total_chunks = blocks * 4u;
    const ulong row_off = ulong(row) * ulong(blocks) * 144ul;
    const device uchar* pg = w_gate + row_off;
    const device uchar* pu = w_up + row_off;
    const device float4* x4 = reinterpret_cast<const device float4*>(x);
    float ag = 0.0f, au = 0.0f;
    for (uint c = lane_id; c < total_chunks; c += 32u) {
        const uint b = c >> 2, chunk = c & 3u;
        const ulong bo = ulong(b) * 144ul;
        const float2 p = dot_q4k_chunk_pair_dev(pg + bo, pu + bo, chunk, x4 + ulong(c) * 16ul);
        ag += p.x; au += p.y;
    }
    const float g = simd_sum(ag), u = simd_sum(au);
    if (lane_id == 0u) out_y[row] = (g / (1.0f + exp(-g))) * u;
}
)MSL";

}

#endif
