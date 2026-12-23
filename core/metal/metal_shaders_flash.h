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
    float inv_sqrt_d;
};

inline void online_step(
    float score, threadgroup const float* vp, uint hd, uint lane,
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

kernel void flash_decode_shared_prefix_kernel(
    device const float* queries [[buffer(0)]],
    device const float* prefix_k [[buffer(1)]],
    device const float* prefix_v [[buffer(2)]],
    device const float* tail_k [[buffer(3)]],
    device const float* tail_v [[buffer(4)]],
    device const uint* tail_len [[buffer(5)]],
    device float* out_attn [[buffer(6)]],
    constant FlashParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sk[16 * 128];
    threadgroup float sv[16 * 128];

    const uint head = tg_id.y;
    const uint kvh = head / (p.n_heads / p.n_kv_heads);
    const uint kv_dim = p.n_kv_heads * p.head_dim;
    const uint kv_off = kvh * p.head_dim;
    const uint hd = p.head_dim;
    const uint part = tg_id.x * 4u + simd_id;
    const bool active = (part < p.n_particles);

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const ulong q_base = (ulong(active ? part : 0u) * ulong(p.n_heads) + ulong(head)) * ulong(hd);
    if (active) {
        for (uint k = 0u; k < 4u; ++k) {
            const uint d = lane + k * 32u;
            if (d < hd) q_reg[k] = queries[q_base + d];
        }
    }

    float m = -INFINITY;
    float l = 0.0f;

    for (uint base_t = 0u; base_t < p.prefix_len; base_t += 16u) {
        const uint tile = min(16u, p.prefix_len - base_t);
        const uint total = tile * hd;
        for (uint idx = tid; idx < total; idx += 128u) {
            const uint t_loc = idx / hd;
            const uint d = idx % hd;
            const ulong src = ulong(base_t + t_loc) * ulong(kv_dim) + kv_off + d;
            sk[t_loc * 128u + d] = prefix_k[src];
            sv[t_loc * 128u + d] = prefix_v[src];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint t_loc = 0u; t_loc < tile; ++t_loc) {
                float psum = 0.0f;
                const uint base_s = t_loc * 128u;
                for (uint k = 0u; k < 4u; ++k) {
                    const uint d = lane + k * 32u;
                    if (d < hd) psum += q_reg[k] * sk[base_s + d];
                }
                online_step(simd_sum(psum) * p.inv_sqrt_d, sv + base_s, hd, lane, m, l, o_reg);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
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
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            const uint d = lane + k * 32u;
            if (d < hd) out_attn[q_base + d] = o_reg[k] * inv_l;
        }
    }
}
)MSL";

}

#endif
