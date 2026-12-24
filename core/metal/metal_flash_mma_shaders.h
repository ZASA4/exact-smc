#ifndef EXACT_SMC_METAL_FLASH_MMA_SHADERS_H
#define EXACT_SMC_METAL_FLASH_MMA_SHADERS_H

namespace esmc_metal_shaders {

constexpr const char* kFlashMmaMslSource = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct FlashMmaParams {
    uint n_particles;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint prefix_len;
    uint max_tail;
    uint n_splits;
    float inv_sqrt_d;
};

inline void load_kv_tile_f16(
    device const float* prefix_k,
    device const float* prefix_v,
    threadgroup half* dst_k,
    threadgroup half* dst_v,
    uint t0, uint tile_len, uint hd, uint kv_dim, uint kv_off, uint tid) {
    const uint hd4 = hd >> 2;
    const uint total_kv4 = 16u * hd4;
    threadgroup half4* dk4 = reinterpret_cast<threadgroup half4*>(dst_k);
    threadgroup half4* dv4 = reinterpret_cast<threadgroup half4*>(dst_v);
    for (uint i = tid; i < total_kv4; i += 64u) {
        const uint kr = i / hd4;
        const uint kc4 = i - kr * hd4;
        if (kr < tile_len) {
            const ulong src = ulong(t0 + kr) * ulong(kv_dim) + kv_off + (kc4 << 2);
            dk4[i] = half4(*reinterpret_cast<const device float4*>(prefix_k + src));
            dv4[i] = half4(*reinterpret_cast<const device float4*>(prefix_v + src));
        } else {
            dk4[i] = half4(0.0h);
            dv4[i] = half4(0.0h);
        }
    }
}

// Mixed-precision simdgroup_half8x8 FlashAttention-2 Split-K kernel with double-buffered FP16 SRAM
// and FP32 online-softmax + output accumulators.
// Total threadgroup SRAM: 8 KB K + 8 KB V + 0.5 KB P + 1 KB S + 8 KB O = 25.5 KB (< 32 KB).
kernel void flash_decode_mma_part_kernel(
    device const float* queries [[buffer(0)]],
    device const float* prefix_k [[buffer(1)]],
    device const float* prefix_v [[buffer(2)]],
    device const float* tail_k [[buffer(3)]],
    device const float* tail_v [[buffer(4)]],
    device const uint* tail_len [[buffer(5)]],
    device float* part_m [[buffer(6)]],
    device float* part_l [[buffer(7)]],
    device float* part_o [[buffer(8)]],
    constant FlashMmaParams& p [[buffer(9)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint head = tg_id.y;
    const uint split = tg_id.z;
    const uint q_sg_base = tg_id.x * 16u + sg_id * 8u;
    if (head >= p.n_heads || split >= p.n_splits) return;

    const uint hd = p.head_dim;
    const uint kv_dim = p.n_kv_heads * hd;
    const uint kvh = head / (p.n_heads / p.n_kv_heads);
    const uint kv_off = kvh * hd;
    const uint nd = hd >> 3;

    threadgroup half tg_k[2][16u * 128u];
    threadgroup half tg_v[2][16u * 128u];
    threadgroup half tg_p[2u * 8u * 16u];
    threadgroup float tg_s[2u * 8u * 16u];
    threadgroup float tg_o[2u * 8u * 128u];

    threadgroup half* p_ptr = tg_p + sg_id * 128u;
    threadgroup float* s_ptr = tg_s + sg_id * 128u;
    threadgroup float* o_ptr = tg_o + sg_id * 1024u;
    threadgroup half* q_stage = tg_k[0] + sg_id * 1024u;

    for (uint i = lane; i < 8u * hd; i += 32u) {
        const uint r = i / hd;
        const uint c = i - r * hd;
        const uint pid = q_sg_base + r;
        q_stage[i] = (pid < p.n_particles)
            ? half(queries[(ulong(pid) * ulong(p.n_heads) + ulong(head)) * ulong(hd) + c])
            : half(0.0h);
        o_ptr[i] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_mat[16];
    for (uint d = 0u; d < nd; ++d) {
        simdgroup_load(q_mat[d], q_stage, hd, ulong2(d * 8u, 0u), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_row = -INFINITY;
    float l_row = 0.0f;
    const uint row_idx = lane & 7u;
    const bool is_owner = (lane < 8u);

    const uint n_tiles = (p.prefix_len + 15u) >> 4;
    const uint tiles_per_split = (n_tiles + p.n_splits - 1u) / p.n_splits;
    const uint chunk = tiles_per_split << 4;
    const uint t_start = min(split * chunk, p.prefix_len);
    const uint t_end = min(t_start + chunk, p.prefix_len);

    uint buf = 0u;
    if (t_start < t_end) {
        load_kv_tile_f16(prefix_k, prefix_v, tg_k[0], tg_v[0],
                         t_start, min(16u, t_end - t_start), hd, kv_dim, kv_off, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint t0 = t_start; t0 < t_end; t0 += 16u) {
        const uint tile_len = min(16u, t_end - t0);
        const uint next_t0 = t0 + 16u;
        const uint next_buf = buf ^ 1u;
        if (next_t0 < t_end) {
            load_kv_tile_f16(prefix_k, prefix_v, tg_k[next_buf], tg_v[next_buf],
                             next_t0, min(16u, t_end - next_t0), hd, kv_dim, kv_off, tid);
        }

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d = 0u; d < nd; ++d) {
            simdgroup_half8x8 k0, k1;
            simdgroup_load(k0, tg_k[buf], hd, ulong2(d * 8u, 0u), true);
            simdgroup_load(k1, tg_k[buf], hd, ulong2(d * 8u, 8u), true);
            simdgroup_multiply_accumulate(s0, q_mat[d], k0, s0);
            simdgroup_multiply_accumulate(s1, q_mat[d], k1, s1);
        }
        simdgroup_store(s0, s_ptr, 16u, ulong2(0u, 0u), false);
        simdgroup_store(s1, s_ptr, 16u, ulong2(8u, 0u), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float alpha = 1.0f;
        if (is_owner) {
            threadgroup float* sr = s_ptr + row_idx * 16u;
            threadgroup half* pr = p_ptr + row_idx * 16u;
            float tile_max = -INFINITY;
            for (uint c = 0u; c < tile_len; ++c) {
                const float sc = sr[c] * p.inv_sqrt_d;
                sr[c] = sc;
                tile_max = max(tile_max, sc);
            }
            const float m_new = max(m_row, tile_max);
            alpha = (l_row > 0.0f) ? exp(m_row - m_new) : 0.0f;
            float l_tile = 0.0f;
            for (uint c = 0u; c < tile_len; ++c) {
                const float pv = exp(sr[c] - m_new);
                pr[c] = half(pv);
                l_tile += pv;
            }
            for (uint c = tile_len; c < 16u; ++c) pr[c] = half(0.0h);
            l_row = l_row * alpha + l_tile;
            m_row = m_new;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 8u; ++r) {
            const float ar = simd_shuffle(alpha, ushort(r));
            threadgroup float* orow = o_ptr + r * hd;
            for (uint c = lane; c < hd; c += 32u) orow[c] *= ar;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p0, p1;
        simdgroup_load(p0, p_ptr, 16u, ulong2(0u, 0u), false);
        simdgroup_load(p1, p_ptr, 16u, ulong2(8u, 0u), false);
        for (uint d = 0u; d < nd; ++d) {
            simdgroup_float8x8 o_mat;
            simdgroup_half8x8 v0, v1;
            simdgroup_load(o_mat, o_ptr, hd, ulong2(d * 8u, 0u), false);
            simdgroup_load(v0, tg_v[buf], hd, ulong2(d * 8u, 0u), false);
            simdgroup_load(v1, tg_v[buf], hd, ulong2(d * 8u, 8u), false);
            simdgroup_multiply_accumulate(o_mat, p0, v0, o_mat);
            simdgroup_multiply_accumulate(o_mat, p1, v1, o_mat);
            simdgroup_store(o_mat, o_ptr, hd, ulong2(d * 8u, 0u), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf = next_buf;
    }

    for (uint r = 0u; r < 8u; ++r) {
        const uint pid = q_sg_base + r;
        if (pid >= p.n_particles) continue;
        const ulong ph_idx = ulong(pid) * ulong(p.n_heads) + ulong(head);
        const ulong st_idx = ph_idx * ulong(p.n_splits) + ulong(split);
        float mr = simd_shuffle(m_row, ushort(r));
        float lr = simd_shuffle(l_row, ushort(r));
        threadgroup float* orow = o_ptr + r * hd;

        if (split + 1u == p.n_splits) {
            const uint tlen = tail_len[pid];
            const ulong t_base = ulong(pid) * ulong(p.max_tail) * ulong(kv_dim);
            for (uint t = 0u; t < tlen; ++t) {
                const ulong src = t_base + ulong(t) * ulong(kv_dim) + kv_off;
                float qk = 0.0f;
                for (uint c = lane; c < hd; c += 32u) {
                    qk += queries[ph_idx * ulong(hd) + c] * tail_k[src + c];
                }
                const float sc = simd_sum(qk) * p.inv_sqrt_d;
                if (lr == 0.0f) {
                    mr = sc;
                    lr = 1.0f;
                    for (uint c = lane; c < hd; c += 32u) orow[c] = tail_v[src + c];
                } else {
                    const bool grow = (sc > mr);
                    const float ao = grow ? exp(mr - sc) : 1.0f;
                    const float av = grow ? 1.0f : exp(sc - mr);
                    if (grow) { mr = sc; lr = lr * ao + 1.0f; }
                    else { lr += av; }
                    for (uint c = lane; c < hd; c += 32u) orow[c] = orow[c] * ao + tail_v[src + c] * av;
                }
            }
        }
        if (lane == 0u) {
            part_m[st_idx] = mr;
            part_l[st_idx] = lr;
        }
        const ulong out_base = st_idx * ulong(hd);
        for (uint c = lane; c < hd; c += 32u) part_o[out_base + c] = orow[c];
    }
}
)MSL";

}

#endif
