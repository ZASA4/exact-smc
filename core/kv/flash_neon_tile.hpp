#ifndef EXACT_SMC_FLASH_NEON_TILE_HPP
#define EXACT_SMC_FLASH_NEON_TILE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace esmc_flash_tile {

inline float dot1(const float* a, const float* b, size_t hd) {
#if defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4u <= hd; i += 4u) acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    float sum = vaddvq_f32(acc);
    for (; i < hd; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < hd; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

inline void dot4(
    const float* q0, const float* q1, const float* q2, const float* q3,
    const float* k, size_t hd, float s[4]) {
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4u <= hd; i += 4u) {
        const float32x4_t kv = vld1q_f32(k + i);
        a0 = vfmaq_f32(a0, vld1q_f32(q0 + i), kv);
        a1 = vfmaq_f32(a1, vld1q_f32(q1 + i), kv);
        a2 = vfmaq_f32(a2, vld1q_f32(q2 + i), kv);
        a3 = vfmaq_f32(a3, vld1q_f32(q3 + i), kv);
    }
    s[0] = vaddvq_f32(a0);
    s[1] = vaddvq_f32(a1);
    s[2] = vaddvq_f32(a2);
    s[3] = vaddvq_f32(a3);
    for (; i < hd; ++i) {
        const float kv = k[i];
        s[0] += q0[i] * kv;
        s[1] += q1[i] * kv;
        s[2] += q2[i] * kv;
        s[3] += q3[i] * kv;
    }
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (size_t i = 0; i < hd; ++i) {
        const float kv = k[i];
        s0 += q0[i] * kv;
        s1 += q1[i] * kv;
        s2 += q2[i] * kv;
        s3 += q3[i] * kv;
    }
    s[0] = s0; s[1] = s1; s[2] = s2; s[3] = s3;
#endif
}

inline void online_update1(float score, const float* v, size_t hd, float& m, float& l, float* o) {
    if (l == 0.0f) {
        m = score;
        l = 1.0f;
        std::memcpy(o, v, hd * sizeof(float));
        return;
    }
    const bool grow = (score > m);
    const float ao = grow ? std::exp(m - score) : 1.0f;
    const float av = grow ? 1.0f : std::exp(score - m);
    if (grow) {
        m = score;
        l = l * ao + 1.0f;
    } else {
        l += av;
    }
#if defined(__aarch64__)
    const float32x4_t vao = vdupq_n_f32(ao);
    const float32x4_t vav = vdupq_n_f32(av);
    size_t d = 0;
    for (; d + 4u <= hd; d += 4u) {
        const float32x4_t vo = vmulq_f32(vld1q_f32(o + d), vao);
        vst1q_f32(o + d, vfmaq_f32(vo, vld1q_f32(v + d), vav));
    }
    for (; d < hd; ++d) o[d] = o[d] * ao + v[d] * av;
#else
    for (size_t d = 0; d < hd; ++d) o[d] = o[d] * ao + v[d] * av;
#endif
}

inline void online_update4(
    const float scores[4], const float* v, size_t hd,
    float m[4], float l[4], float* o0, float* o1, float* o2, float* o3) {
    if (l[0] == 0.0f && l[1] == 0.0f && l[2] == 0.0f && l[3] == 0.0f) {
        for (int k = 0; k < 4; ++k) {
            m[k] = scores[k];
            l[k] = 1.0f;
        }
        std::memcpy(o0, v, hd * sizeof(float));
        std::memcpy(o1, v, hd * sizeof(float));
        std::memcpy(o2, v, hd * sizeof(float));
        std::memcpy(o3, v, hd * sizeof(float));
        return;
    }
    float ao[4], av[4];
    for (int k = 0; k < 4; ++k) {
        const bool grow = (scores[k] > m[k]);
        ao[k] = grow ? std::exp(m[k] - scores[k]) : 1.0f;
        av[k] = grow ? 1.0f : std::exp(scores[k] - m[k]);
        if (grow) {
            m[k] = scores[k];
            l[k] = l[k] * ao[k] + 1.0f;
        } else {
            l[k] += av[k];
        }
    }
#if defined(__aarch64__)
    const float32x4_t vao0 = vdupq_n_f32(ao[0]), vav0 = vdupq_n_f32(av[0]);
    const float32x4_t vao1 = vdupq_n_f32(ao[1]), vav1 = vdupq_n_f32(av[1]);
    const float32x4_t vao2 = vdupq_n_f32(ao[2]), vav2 = vdupq_n_f32(av[2]);
    const float32x4_t vao3 = vdupq_n_f32(ao[3]), vav3 = vdupq_n_f32(av[3]);
    size_t d = 0;
    for (; d + 4u <= hd; d += 4u) {
        const float32x4_t vv = vld1q_f32(v + d);
        vst1q_f32(o0 + d, vfmaq_f32(vmulq_f32(vld1q_f32(o0 + d), vao0), vv, vav0));
        vst1q_f32(o1 + d, vfmaq_f32(vmulq_f32(vld1q_f32(o1 + d), vao1), vv, vav1));
        vst1q_f32(o2 + d, vfmaq_f32(vmulq_f32(vld1q_f32(o2 + d), vao2), vv, vav2));
        vst1q_f32(o3 + d, vfmaq_f32(vmulq_f32(vld1q_f32(o3 + d), vao3), vv, vav3));
    }
    for (; d < hd; ++d) {
        const float vv = v[d];
        o0[d] = o0[d] * ao[0] + vv * av[0];
        o1[d] = o1[d] * ao[1] + vv * av[1];
        o2[d] = o2[d] * ao[2] + vv * av[2];
        o3[d] = o3[d] * ao[3] + vv * av[3];
    }
#else
    for (size_t d = 0; d < hd; ++d) {
        const float vv = v[d];
        o0[d] = o0[d] * ao[0] + vv * av[0];
        o1[d] = o1[d] * ao[1] + vv * av[1];
        o2[d] = o2[d] * ao[2] + vv * av[2];
        o3[d] = o3[d] * ao[3] + vv * av[3];
    }
#endif
}

inline void merge_state(
    float m_src, float l_src, const float* o_src, size_t hd,
    float& m_dst, float& l_dst, float* o_dst) {
    if (l_src == 0.0f) return;
    if (l_dst == 0.0f) {
        m_dst = m_src;
        l_dst = l_src;
        std::memcpy(o_dst, o_src, hd * sizeof(float));
        return;
    }
    const float m_new = std::max(m_dst, m_src);
    const float ad = std::exp(m_dst - m_new);
    const float as = std::exp(m_src - m_new);
#if defined(__aarch64__)
    const float32x4_t vad = vdupq_n_f32(ad);
    const float32x4_t vas = vdupq_n_f32(as);
    size_t d = 0;
    for (; d + 4u <= hd; d += 4u) {
        const float32x4_t vd = vmulq_f32(vld1q_f32(o_dst + d), vad);
        vst1q_f32(o_dst + d, vfmaq_f32(vd, vld1q_f32(o_src + d), vas));
    }
    for (; d < hd; ++d) o_dst[d] = o_dst[d] * ad + o_src[d] * as;
#else
    for (size_t d = 0; d < hd; ++d) o_dst[d] = o_dst[d] * ad + o_src[d] * as;
#endif
    l_dst = l_dst * ad + l_src * as;
    m_dst = m_new;
}

}

#endif
