#ifndef EXACT_SMC_BITMASK_SIMD_HPP
#define EXACT_SMC_BITMASK_SIMD_HPP

#include "exact_smc_semantic.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace esmc_sem_internal {

inline esmc_status_t apply_bitmask_scalar(float* logits, const uint64_t* mask_bits, size_t vocab_size) {
    if (logits == nullptr || mask_bits == nullptr) return ESMC_ERR_INVALID_ARG;
    for (size_t i = 0; i < vocab_size; ++i) {
        if (((mask_bits[i >> 6] >> (i & 63u)) & uint64_t{1}) == 0) logits[i] = -INFINITY;
    }
    return ESMC_OK;
}

inline esmc_status_t apply_bitmask_simd(float* logits, const uint64_t* mask_bits, size_t vocab_size) {
    if (logits == nullptr || mask_bits == nullptr) return ESMC_ERR_INVALID_ARG;
#if defined(__aarch64__)
    const float32x4_t v_neginf = vdupq_n_f32(-INFINITY);
    static constexpr uint32_t kBits[4] = {1u, 2u, 4u, 8u};
    const uint32x4_t v_bits = vld1q_u32(kBits);
    size_t i = 0;
    for (; i + 16u <= vocab_size; i += 16u) {
        const uint32_t m16 = static_cast<uint32_t>((mask_bits[i >> 6] >> (i & 63u)) & 0xFFFFu);
        if (m16 == 0xFFFFu) continue;
        if (m16 == 0u) {
            vst1q_f32(logits + i, v_neginf);
            vst1q_f32(logits + i + 4u, v_neginf);
            vst1q_f32(logits + i + 8u, v_neginf);
            vst1q_f32(logits + i + 12u, v_neginf);
            continue;
        }
        const uint32x4_t s0 = vtstq_u32(vdupq_n_u32(m16 & 0xFu), v_bits);
        const uint32x4_t s1 = vtstq_u32(vdupq_n_u32((m16 >> 4) & 0xFu), v_bits);
        const uint32x4_t s2 = vtstq_u32(vdupq_n_u32((m16 >> 8) & 0xFu), v_bits);
        const uint32x4_t s3 = vtstq_u32(vdupq_n_u32((m16 >> 12) & 0xFu), v_bits);
        vst1q_f32(logits + i, vbslq_f32(s0, vld1q_f32(logits + i), v_neginf));
        vst1q_f32(logits + i + 4u, vbslq_f32(s1, vld1q_f32(logits + i + 4u), v_neginf));
        vst1q_f32(logits + i + 8u, vbslq_f32(s2, vld1q_f32(logits + i + 8u), v_neginf));
        vst1q_f32(logits + i + 12u, vbslq_f32(s3, vld1q_f32(logits + i + 12u), v_neginf));
    }
    for (; i + 4u <= vocab_size; i += 4u) {
        const uint32_t nib = static_cast<uint32_t>((mask_bits[i >> 6] >> (i & 63u)) & 0xFu);
        const uint32x4_t sel = vtstq_u32(vdupq_n_u32(nib), v_bits);
        vst1q_f32(logits + i, vbslq_f32(sel, vld1q_f32(logits + i), v_neginf));
    }
    for (; i < vocab_size; ++i) {
        if (((mask_bits[i >> 6] >> (i & 63u)) & uint64_t{1}) == 0) logits[i] = -INFINITY;
    }
    return ESMC_OK;
#else
    return apply_bitmask_scalar(logits, mask_bits, vocab_size);
#endif
}

}

#endif
