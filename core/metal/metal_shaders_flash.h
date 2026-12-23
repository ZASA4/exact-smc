#ifndef EXACT_SMC_METAL_SHADERS_FLASH_H
#define EXACT_SMC_METAL_SHADERS_FLASH_H

namespace esmc_metal_shaders {

constexpr const char* kFlashMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct FlashParams {
    uint n_particles;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint prefix_len;
    uint max_tail;
    uint n_splits;
    float inv_sqrt_d;
};

inline void online_step_dev(
    float score, const device float* vp, uint hd, uint lane,
    thread float& m, thread float& l, thread float o_reg[4]) {
    if (l == 0.0f) {
        m = score;
        l = 1.0f;
        for (uint k = 0u; k < 4u; ++k) {
            const uint d = lane + k * 32u;
            if (d < hd) o_reg[k] = vp[d];
        }
        return;
    }
    const bool grow = (score > m);
    const float ao = grow ? exp(m - score) : 1.0f;
    const float av = grow ? 1.0f : exp(score - m);
    if (grow) { m = score; l = l * ao + 1.0f; }
    else { l += av; }
    for (uint k = 0u; k < 4u; ++k) {
        const uint d = lane + k * 32u;
        if (d < hd) o_reg[k] = o_reg[k] * ao + vp[d] * av;
    }
}

kernel void flash_decode_splitk_part_kernel(
    device const float* queries [[buffer(0)]],
    device const float* prefix_k [[buffer(1)]],
    device const float* prefix_v [[buffer(2)]],
    device const float* tail_k [[buffer(3)]],
    device const float* tail_v [[buffer(4)]],
    device const uint* tail_len [[buffer(5)]],
    device float* part_m [[buffer(6)]],
    device float* part_l [[buffer(7)]],
    device float* part_o [[buffer(8)]],
    constant FlashParams& p [[buffer(9)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint part = tg_id.x;
    const uint head = tg_id.y;
    const uint split = tg_id.z;
    if (part >= p.n_particles || head >= p.n_heads || split >= p.n_splits) return;

    const uint kvh = head / (p.n_heads / p.n_kv_heads);
    const uint kv_dim = p.n_kv_heads * p.head_dim;
    const uint kv_off = kvh * p.head_dim;
    const uint hd = p.head_dim;

    const ulong q_base = (ulong(part) * ulong(p.n_heads) + ulong(head)) * ulong(hd);
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < 4u; ++k) {
        const uint d = lane + k * 32u;
        if (d < hd) q_reg[k] = queries[q_base + d];
    }

    const uint chunk = (p.prefix_len + p.n_splits - 1u) / p.n_splits;
    const uint t_start = min(split * chunk, p.prefix_len);
    const uint t_end = min(t_start + chunk, p.prefix_len);

    float m = -INFINITY;
    float l = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        const ulong src = ulong(t) * ulong(kv_dim) + kv_off;
        float psum = 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            const uint d = lane + k * 32u;
            if (d < hd) psum += q_reg[k] * prefix_k[src + d];
        }
        online_step_dev(simd_sum(psum) * p.inv_sqrt_d, prefix_v + src, hd, lane, m, l, o_reg);
    }

    if (split + 1u == p.n_splits) {
        const uint tlen = tail_len[part];
        const ulong t_base = ulong(part) * ulong(p.max_tail) * ulong(kv_dim);
        for (uint t = 0u; t < tlen; ++t) {
            const ulong src = t_base + ulong(t) * ulong(kv_dim) + kv_off;
            float psum = 0.0f;
            for (uint k = 0u; k < 4u; ++k) {
                const uint d = lane + k * 32u;
                if (d < hd) psum += q_reg[k] * tail_k[src + d];
            }
            online_step_dev(simd_sum(psum) * p.inv_sqrt_d, tail_v + src, hd, lane, m, l, o_reg);
        }
    }

    const ulong ph_idx = ulong(part) * ulong(p.n_heads) + ulong(head);
    const ulong st_idx = ph_idx * ulong(p.n_splits) + ulong(split);
    if (lane == 0u) {
        part_m[st_idx] = m;
        part_l[st_idx] = l;
    }
    const ulong o_base = st_idx * ulong(hd);
    for (uint k = 0u; k < 4u; ++k) {
        const uint d = lane + k * 32u;
        if (d < hd) part_o[o_base + d] = o_reg[k];
    }
}

kernel void flash_decode_splitk_reduce_kernel(
    device const float* part_m [[buffer(0)]],
    device const float* part_l [[buffer(1)]],
    device const float* part_o [[buffer(2)]],
    device float* out_attn [[buffer(3)]],
    constant FlashParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint part = tg_id.x;
    const uint head = tg_id.y;
    if (part >= p.n_particles || head >= p.n_heads) return;

    const uint hd = p.head_dim;
    const ulong ph_idx = ulong(part) * ulong(p.n_heads) + ulong(head);
    const ulong st_base = ph_idx * ulong(p.n_splits);

    float m_max = -INFINITY;
    for (uint s = 0u; s < p.n_splits; ++s) {
        if (part_l[st_base + s] > 0.0f) m_max = max(m_max, part_m[st_base + s]);
    }
    float l_tot = 0.0f;
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0u; s < p.n_splits; ++s) {
        const float ls = part_l[st_base + s];
        if (ls <= 0.0f) continue;
        const float w = exp(part_m[st_base + s] - m_max);
        l_tot += ls * w;
        const ulong o_base = (st_base + s) * ulong(hd);
        for (uint k = 0u; k < 4u; ++k) {
            const uint d = lane + k * 32u;
            if (d < hd) o_reg[k] += part_o[o_base + d] * w;
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const ulong out_base = ph_idx * ulong(hd);
    for (uint k = 0u; k < 4u; ++k) {
        const uint d = lane + k * 32u;
        if (d < hd) out_attn[out_base + d] = o_reg[k] * inv_l;
    }
}
)MSL";

}

#endif
