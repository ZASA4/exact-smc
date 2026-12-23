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

    const ulong row_stride =
        (mode == 0u) ? (ulong(blocks) * 34ul) :
        (mode == 1u) ? (ulong(blocks) * 18ul) :
        (mode == 2u) ? (ulong(blocks) * 144ul) : (ulong(blocks) * 210ul);
    const device uchar* row_ptr = weights + ulong(r_valid ? abs_r : 0u) * row_stride;

    for (uint kb = 0u; kb < cols; kb += 32u) {
        const uint k_base = kb + local_k0;
        if (r_valid) {
            if (mode == 0u) {
                const device uchar* blk = row_ptr + ulong(kb >> 5) * 34ul;
                const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk)));
                for (uint j = 0u; j < 4u; ++j) {
                    tw[local_r * 32u + local_k0 + j] = d * float(char(blk[2u + local_k0 + j]));
                }
            } else if (mode == 1u) {
                const device uchar* blk = row_ptr + ulong(kb >> 5) * 18ul;
                const float d = float(as_type<half>(*reinterpret_cast<const device ushort*>(blk)));
                for (uint j = 0u; j < 4u; ++j) {
                    const uint ok = local_k0 + j;
                    const uchar q = blk[2u + (ok & 15u)];
                    const int v = (ok < 16u) ? int(q & 0x0Fu) : int(q >> 4);
                    tw[local_r * 32u + ok] = d * float(v - 8);
                }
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
                for (uint j = 0u; j < 4u; ++j) {
                    const uchar q = blk[16u + chunk * 32u + l0 + j];
                    const uchar nib = sub ? (q >> 4) : (q & 0x0Fu);
                    tw[local_r * 32u + local_k0 + j] = fma(ds, float(nib), mm);
                }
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
                const uint ql_off = h * 64u + ((qg & 1u) * 32u) + l0;
                const uint qh_off = 128u + h * 32u + l0;
                for (uint j = 0u; j < 4u; ++j) {
                    const uchar ql = blk[ql_off + j];
                    const uchar qh = blk[qh_off + j];
                    const uchar lo = (qg >= 2u) ? (ql >> 4) : (ql & 0x0Fu);
                    const uchar hi = (qh >> (qg * 2u)) & 3u;
                    tw[local_r * 32u + local_k0 + j] = ds * float(int(lo | (hi << 4)) - 32);
                }
            }
        } else {
            for (uint j = 0u; j < 4u; ++j) tw[local_r * 32u + local_k0 + j] = 0.0f;
        }

        const uint abs_xk = kb + tx_k;
        for (uint j = 0u; j < 4u; ++j) {
            const uint abs_p = p_base + tx_p0 + j;
            tx[tx_k * 16u + tx_p0 + j] =
                (abs_p < n_particles) ? x[ulong(abs_p) * ulong(cols) + abs_xk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a, tw + (sg_r * 8u) * 32u + kk, 32u);
            simdgroup_load(b, tx + kk * 16u + (sg_c * 8u), 16u);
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
    threadgroup float tw[16 * 32];
    threadgroup float tx[32 * 16];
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
    threadgroup float tw[16 * 32];
    threadgroup float tx[32 * 16];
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
    threadgroup float tw[16 * 32];
    threadgroup float tx[32 * 16];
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
    threadgroup float tw[16 * 32];
    threadgroup float tx[32 * 16];
    threadgroup float tc[4 * 64];
    mma_run_qtile(x, p.rows, p.n_particles, p.cols, tg_id.x * 16u, tg_id.y * 16u,
                  tid, simd_id, tw, tx, tc, y, 3u, weights, p.blocks_per_row);
}
)MSL";

}

#endif
