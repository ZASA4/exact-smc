#ifndef EXACT_SMC_METAL_MMA_SHADERS_H
#define EXACT_SMC_METAL_MMA_SHADERS_H

namespace esmc_metal_shaders {

constexpr const char* kMmaMslSource = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct MmaParams {
    uint rows;
    uint blocks_per_row;
    uint n_particles;
    uint cols;
};

inline void mma_scale_min_k4(uint j, const device uchar* q, thread uchar* d, thread uchar* m) {
    if (j < 4u) {
        *d = uchar(q[j] & 63u);
        *m = uchar(q[j + 4u] & 63u);
    } else {
        *d = uchar((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4));
        *m = uchar((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline void mma_run_qtile(
    const device float* x, uint rows, uint n_particles, uint cols,
    uint r_base, uint p_base, uint tid, uint simd_id,
    threadgroup float* tw, threadgroup float* tx, threadgroup float* tc,
    device float* y, uint mode, const device uchar* weights, uint blocks) {
    const uint sg_r = simd_id >> 1;
    const uint sg_c = simd_id & 1u;
    simdgroup_float8x8 acc(0.0f);

    const uint local_r = tid >> 3;
    const uint local_k0 = (tid & 7u) * 4u;
    const uint abs_r = r_base + local_r;
    const bool r_valid = (abs_r < rows);

    const uint tx_k = tid >> 2;
    const uint tx_p0 = (tid & 3u) * 4u;
    const uint k_stride = 36u;
    const uint p_stride = 20u;

    const ulong row_stride =
        (mode == 0u) ? (ulong(blocks) * 34ul) :
        (mode == 1u) ? (ulong(blocks) * 18ul) :
        (mode == 2u) ? (ulong(blocks) * 144ul) : (ulong(blocks) * 210ul);
    const device uchar* row_ptr = weights + ulong(r_valid ? abs_r : 0u) * row_stride;

    for (uint kb = 0u; kb < cols; kb += 32u) {
        const uint k_base = kb + local_k0;
        threadgroup float4* tw_dst = reinterpret_cast<threadgroup float4*>(tw + local_r * k_stride + local_k0);
        if (r_valid) {
            if (mode == 0u) {
                const device uchar* blk = row_ptr + ulong(kb >> 5) * 34ul;
                const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk)));
                const device char* qs = reinterpret_cast<const device char*>(blk + 2u + local_k0);
                *tw_dst = float4(float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3])) * d;
            } else if (mode == 1u) {
                const device uchar* blk = row_ptr + ulong(kb >> 5) * 18ul;
                const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk)));
                const uint ok = local_k0;
                const packed_uchar4 q4 = *reinterpret_cast<const device packed_uchar4*>(blk + 2u + (ok & 15u));
                const uint sh = (ok < 16u) ? 0u : 4u;
                *tw_dst = float4(
                    float(int((q4.x >> sh) & 15u) - 8),
                    float(int((q4.y >> sh) & 15u) - 8),
                    float(int((q4.z >> sh) & 15u) - 8),
                    float(int((q4.w >> sh) & 15u) - 8)) * d;
            } else if (mode == 2u) {
                const uint in_b = k_base & 255u;
                const uint chunk = in_b >> 6;
                const uint sub = (in_b & 63u) >> 5;
                const uint l0 = in_b & 31u;
                const device uchar* blk = row_ptr + ulong(k_base >> 8) * 144ul;
                const half2 ddm = *reinterpret_cast<const device half2*>(blk);
                uchar sc = 0u, m = 0u;
                mma_scale_min_k4(chunk * 2u + sub, blk + 4u, &sc, &m);
                const float ds = float(ddm.x) * float(sc);
                const float mm = -float(ddm.y) * float(m);
                const uint q4 = *reinterpret_cast<const device uint*>(blk + 16u + chunk * 32u + l0);
                const uint sh = sub ? 4u : 0u;
                *tw_dst = fma(float4(
                    float((q4 >> sh) & 15u),
                    float((q4 >> (8u + sh)) & 15u),
                    float((q4 >> (16u + sh)) & 15u),
                    float((q4 >> (24u + sh)) & 15u)), ds, mm);
            } else {
                const uint in_b = k_base & 255u;
                const uint h = in_b >> 7;
                const uint in_h = in_b & 127u;
                const uint qg = in_h >> 5;
                const uint l0 = in_h & 31u;
                const uint is = l0 >> 4;
                const device uchar* blk = row_ptr + ulong(k_base >> 8) * 210ul;
                const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk + 208u)));
                const float ds = d * float(char(blk[192u + h * 8u + qg * 2u + is]));
                const packed_uchar4 ql4 = *reinterpret_cast<const device packed_uchar4*>(blk + h * 64u + ((qg & 1u) * 32u) + l0);
                const packed_uchar4 qh4 = *reinterpret_cast<const device packed_uchar4*>(blk + 128u + h * 32u + l0);
                const uint lsh = (qg >= 2u) ? 4u : 0u;
                const uint hsh = qg * 2u;
                *tw_dst = float4(
                    float(int(((ql4.x >> lsh) & 15u) | (((qh4.x >> hsh) & 3u) << 4)) - 32),
                    float(int(((ql4.y >> lsh) & 15u) | (((qh4.y >> hsh) & 3u) << 4)) - 32),
                    float(int(((ql4.z >> lsh) & 15u) | (((qh4.z >> hsh) & 3u) << 4)) - 32),
                    float(int(((ql4.w >> lsh) & 15u) | (((qh4.w >> hsh) & 3u) << 4)) - 32)) * ds;
            }
        } else {
            *tw_dst = float4(0.0f);
        }

        const uint abs_xk = kb + tx_k;
        float4 xv = float4(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint abs_p = p_base + tx_p0 + j;
            if (abs_p < n_particles) xv[j] = x[ulong(abs_p) * ulong(cols) + abs_xk];
        }
        *reinterpret_cast<threadgroup float4*>(tx + tx_k * p_stride + tx_p0) = xv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, tw + (sg_r * 8u) * k_stride + kk, k_stride);
            simdgroup_load(b, tx + kk * p_stride + (sg_c * 8u), p_stride);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, tc + simd_id * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < 256u; e += 128u) {
        const uint rr = e >> 4;
        const uint pp = e & 15u;
        const uint abs_rr = r_base + rr;
        const uint abs_pp = p_base + pp;
        if (abs_rr < rows && abs_pp < n_particles) {
            const uint sr = rr >> 3;
            const uint sc = pp >> 3;
            const uint sid = sr * 2u + sc;
            y[ulong(abs_pp) * ulong(rows) + abs_rr] = tc[sid * 64u + (rr & 7u) * 8u + (pp & 7u)];
        }
    }
}

kernel void gemm_mma_q8_0(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MmaParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tw[16 * 36];
    threadgroup float tx[32 * 20];
    threadgroup float tc[4 * 64];
    mma_run_qtile(x, p.rows, p.n_particles, p.cols, tg_id.x * 16u, tg_id.y * 16u,
                  tid, simd_id, tw, tx, tc, y, 0u, weights, p.blocks_per_row);
}

kernel void gemm_mma_q4_0(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MmaParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tw[16 * 36];
    threadgroup float tx[32 * 20];
    threadgroup float tc[4 * 64];
    mma_run_qtile(x, p.rows, p.n_particles, p.cols, tg_id.x * 16u, tg_id.y * 16u,
                  tid, simd_id, tw, tx, tc, y, 1u, weights, p.blocks_per_row);
}

kernel void gemm_mma_q4_k(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MmaParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tw[16 * 36];
    threadgroup float tx[32 * 20];
    threadgroup float tc[4 * 64];
    mma_run_qtile(x, p.rows, p.n_particles, p.cols, tg_id.x * 16u, tg_id.y * 16u,
                  tid, simd_id, tw, tx, tc, y, 2u, weights, p.blocks_per_row);
}

kernel void gemm_mma_q6_k(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant MmaParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tw[16 * 36];
    threadgroup float tx[32 * 20];
    threadgroup float tc[4 * 64];
    mma_run_qtile(x, p.rows, p.n_particles, p.cols, tg_id.x * 16u, tg_id.y * 16u,
                  tid, simd_id, tw, tx, tc, y, 3u, weights, p.blocks_per_row);
}
)MSL";

}

#endif
