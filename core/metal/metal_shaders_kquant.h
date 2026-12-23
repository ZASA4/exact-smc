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

kernel void gemv_q4_k_kernel(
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
    const device uchar* row_ptr = weights + (ulong(active ? row : 0u) * ulong(blocks) * 144ul);
    float acc = 0.0f;
    for (uint base_b = 0u; base_b < blocks; base_b += 8u) {
        const uint tile_b = min(8u, blocks - base_b);
        const uint tile_elems = tile_b * 256u;
        const ulong x_base = ulong(base_b) * 256ul;
        for (uint idx = tid; idx < tile_elems; idx += 256u) {
            sx[idx] = x[x_base + idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint total_chunks = tile_b * 4u;
        if (active && lane_id < total_chunks) {
            const uint lb = lane_id >> 2;
            const uint chunk = lane_id & 3u;
            const device uchar* blk = row_ptr + ulong(base_b + lb) * 144ul;
            const half2 ddm = *reinterpret_cast<const device half2*>(blk);
            const float d = float(ddm.x);
            const float dmin = float(ddm.y);
            uchar sc1 = 0u, m1 = 0u, sc2 = 0u, m2 = 0u;
            get_scale_min_k4(chunk * 2u, blk + 4u, &sc1, &m1);
            get_scale_min_k4(chunk * 2u + 1u, blk + 4u, &sc2, &m2);
            const float d1 = d * float(sc1), mm1 = -dmin * float(m1);
            const float d2 = d * float(sc2), mm2 = -dmin * float(m2);
            const device uint4* qw4 = reinterpret_cast<const device uint4*>(blk + 16u + chunk * 32u);
            threadgroup const float4* x1 = reinterpret_cast<threadgroup const float4*>(sx + lb * 256u + chunk * 64u);
            threadgroup const float4* x2 = x1 + 8u;
            float qsum1 = 0.0f, xsum1 = 0.0f, qsum2 = 0.0f, xsum2 = 0.0f;
            for (uint p = 0u; p < 2u; ++p) {
                const uint4 qv = qw4[p];
                const uint ws[4] = {qv.x, qv.y, qv.z, qv.w};
                for (uint j = 0u; j < 4u; ++j) {
                    const uint w = ws[j];
                    const uint l = p * 4u + j;
                    const float4 xx1 = x1[l];
                    const float4 xx2 = x2[l];
                    const float4 vlo = float4(
                        float(w & 0x0Fu), float((w >> 8) & 0x0Fu),
                        float((w >> 16) & 0x0Fu), float((w >> 24) & 0x0Fu));
                    const float4 vhi = float4(
                        float((w >> 4) & 0x0Fu), float((w >> 12) & 0x0Fu),
                        float((w >> 20) & 0x0Fu), float((w >> 28) & 0x0Fu));
                    qsum1 += dot(vlo, xx1);
                    xsum1 += xx1.x + xx1.y + xx1.z + xx1.w;
                    qsum2 += dot(vhi, xx2);
                    xsum2 += xx2.x + xx2.y + xx2.z + xx2.w;
                }
            }
            acc = fma(d1, qsum1, fma(mm1, xsum1, acc));
            acc = fma(d2, qsum2, fma(mm2, xsum2, acc));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sum = simd_sum(acc);
    if (active && lane_id == 0u) {
        y[row] = sum;
    }
}

kernel void gemv_q6_k_kernel(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]) {
    threadgroup float sx[1024];
    const uint row = tg_id * 8u + simd_id;
    const bool active = (row < params.rows);
    const uint blocks = params.blocks_per_row;
    const device uchar* row_ptr = weights + (ulong(active ? row : 0u) * ulong(blocks) * 210ul);
    float acc = 0.0f;
    for (uint base_b = 0u; base_b < blocks; base_b += 4u) {
        const uint tile_b = min(4u, blocks - base_b);
        const uint tile_elems = tile_b * 256u;
        const ulong x_base = ulong(base_b) * 256ul;
        for (uint idx = tid; idx < tile_elems; idx += 256u) {
            sx[idx] = x[x_base + idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint total_chunks = tile_b * 4u;
        if (active && lane_id < total_chunks) {
            const uint lb = lane_id >> 2;
            const uint half_idx = (lane_id >> 1) & 1u;
            const uint is = lane_id & 1u;
            const device uchar* blk = row_ptr + ulong(base_b + lb) * 210ul;
            const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk + 208u)));
            const uint off = is * 16u;
            const device ushort* ql0 = reinterpret_cast<const device ushort*>(blk + half_idx * 64u + off);
            const device ushort* ql1 = ql0 + 16u;
            const device ushort* qh0 = reinterpret_cast<const device ushort*>(blk + 128u + half_idx * 32u + off);
            const device char* sc = reinterpret_cast<const device char*>(blk + 192u + half_idx * 8u);
            const float s0 = d * float(sc[is + 0u]), s2 = d * float(sc[is + 2u]);
            const float s4 = d * float(sc[is + 4u]), s6 = d * float(sc[is + 6u]);
            threadgroup const float* xv = sx + lb * 256u + half_idx * 128u + off;
            float a0 = 0.0f, a2 = 0.0f, a4 = 0.0f, a6 = 0.0f;
            for (uint l = 0u; l < 8u; ++l) {
                const ushort u0 = ql0[l], u1 = ql1[l], uh = qh0[l];
                const uint k = l * 2u;
                const uchar l0a = uchar(u0 & 0xFFu), l0b = uchar(u0 >> 8);
                const uchar l1a = uchar(u1 & 0xFFu), l1b = uchar(u1 >> 8);
                const uchar ha = uchar(uh & 0xFFu), hb = uchar(uh >> 8);
                a0 += float(int((l0a & 0x0Fu) | ((ha & 3u) << 4)) - 32) * xv[k]
                    + float(int((l0b & 0x0Fu) | ((hb & 3u) << 4)) - 32) * xv[k + 1u];
                a2 += float(int((l1a & 0x0Fu) | (((ha >> 2) & 3u) << 4)) - 32) * xv[k + 32u]
                    + float(int((l1b & 0x0Fu) | (((hb >> 2) & 3u) << 4)) - 32) * xv[k + 33u];
                a4 += float(int((l0a >> 4) | (((ha >> 4) & 3u) << 4)) - 32) * xv[k + 64u]
                    + float(int((l0b >> 4) | (((hb >> 4) & 3u) << 4)) - 32) * xv[k + 65u];
                a6 += float(int((l1a >> 4) | (((ha >> 6) & 3u) << 4)) - 32) * xv[k + 96u]
                    + float(int((l1b >> 4) | (((hb >> 6) & 3u) << 4)) - 32) * xv[k + 97u];
            }
            acc = fma(s0, a0, fma(s2, a2, fma(s4, a4, fma(s6, a6, acc))));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sum = simd_sum(acc);
    if (active && lane_id == 0u) {
        y[row] = sum;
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
    const uint blocks = params.blocks_per_row;
    const uint cols = params.cols;
    const uint total_chunks = blocks * 4u;
    const device uchar* row_ptr = weights + (ulong(row) * ulong(blocks) * 144ul);
    float acc[16];
    for (uint p = 0u; p < 16u; ++p) acc[p] = 0.0f;
    for (uint c = lane_id; c < total_chunks; c += 32u) {
        const uint b = c >> 2;
        const uint chunk = c & 3u;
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
            const uint w = qw[l];
            const uint o = l * 4u;
            w1[o + 0u] = fma(d1, float(w & 0x0Fu), mm1);
            w1[o + 1u] = fma(d1, float((w >> 8) & 0x0Fu), mm1);
            w1[o + 2u] = fma(d1, float((w >> 16) & 0x0Fu), mm1);
            w1[o + 3u] = fma(d1, float((w >> 24) & 0x0Fu), mm1);
            w2[o + 0u] = fma(d2, float((w >> 4) & 0x0Fu), mm2);
            w2[o + 1u] = fma(d2, float((w >> 12) & 0x0Fu), mm2);
            w2[o + 2u] = fma(d2, float((w >> 20) & 0x0Fu), mm2);
            w2[o + 3u] = fma(d2, float((w >> 28) & 0x0Fu), mm2);
        }
        const ulong x_off = ulong(b) * 256ul + chunk * 64u;
        for (uint p = 0u; p < p_cnt; ++p) {
            const device float4* x1 = reinterpret_cast<const device float4*>(
                x + ulong(p_base + p) * ulong(cols) + x_off);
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
    const uint blocks = params.blocks_per_row;
    const uint cols = params.cols;
    const uint total_chunks = blocks * 4u;
    const device uchar* row_ptr = weights + (ulong(row) * ulong(blocks) * 210ul);
    float acc[16];
    for (uint p = 0u; p < 16u; ++p) acc[p] = 0.0f;
    for (uint c = lane_id; c < total_chunks; c += 32u) {
        const uint b = c >> 2;
        const uint half_idx = (c >> 1) & 1u;
        const uint is = c & 1u;
        const device uchar* blk = row_ptr + ulong(b) * 210ul;
        const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk + 208u)));
        const uint off = is * 16u;
        const device ushort* ql0 = reinterpret_cast<const device ushort*>(blk + half_idx * 64u + off);
        const device ushort* ql1 = ql0 + 16u;
        const device ushort* qh0 = reinterpret_cast<const device ushort*>(blk + 128u + half_idx * 32u + off);
        const device char* sc = reinterpret_cast<const device char*>(blk + 192u + half_idx * 8u);
        const float s0 = d * float(sc[is + 0u]), s2 = d * float(sc[is + 2u]);
        const float s4 = d * float(sc[is + 4u]), s6 = d * float(sc[is + 6u]);
        float w0[16], w2[16], w4[16], w6[16];
        for (uint l = 0u; l < 8u; ++l) {
            const ushort u0 = ql0[l], u1 = ql1[l], uh = qh0[l];
            const uchar l0a = uchar(u0 & 0xFFu), l0b = uchar(u0 >> 8);
            const uchar l1a = uchar(u1 & 0xFFu), l1b = uchar(u1 >> 8);
            const uchar ha = uchar(uh & 0xFFu), hb = uchar(uh >> 8);
            const uint k = l * 2u;
            w0[k] = s0 * float(int((l0a & 0x0Fu) | ((ha & 3u) << 4)) - 32);
            w0[k + 1u] = s0 * float(int((l0b & 0x0Fu) | ((hb & 3u) << 4)) - 32);
            w2[k] = s2 * float(int((l1a & 0x0Fu) | (((ha >> 2) & 3u) << 4)) - 32);
            w2[k + 1u] = s2 * float(int((l1b & 0x0Fu) | (((hb >> 2) & 3u) << 4)) - 32);
            w4[k] = s4 * float(int((l0a >> 4) | (((ha >> 4) & 3u) << 4)) - 32);
            w4[k + 1u] = s4 * float(int((l0b >> 4) | (((hb >> 4) & 3u) << 4)) - 32);
            w6[k] = s6 * float(int((l1a >> 4) | (((ha >> 6) & 3u) << 4)) - 32);
            w6[k + 1u] = s6 * float(int((l1b >> 4) | (((hb >> 6) & 3u) << 4)) - 32);
        }
        const ulong x_off = ulong(b) * 256ul + half_idx * 128u + off;
        for (uint p = 0u; p < p_cnt; ++p) {
            const device float4* xv = reinterpret_cast<const device float4*>(
                x + ulong(p_base + p) * ulong(cols) + x_off);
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
