#ifndef EXACT_SMC_QUANT_GEMV_NEON_HPP
#define EXACT_SMC_QUANT_GEMV_NEON_HPP

#include "exact_smc_gguf.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>

namespace esmc_gemv_neon {

inline uint16_t read_u16_n(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline float dot_q8_block_neon(const int8_t* qs, const float* xb) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    for (size_t j = 0; j < 32u; j += 8u) {
        const int16x8_t q16 = vmovl_s8(vld1_s8(qs + j));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), vld1q_f32(xb + j));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vld1q_f32(xb + j + 4u));
    }
    return vaddvq_f32(vaddq_f32(s0, s1));
}

inline void q8_4rows_neon(
    const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
    const float* x, size_t blocks, float* out) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (size_t b = 0; b < blocks; ++b) {
        const float* xb = x + b * 32u;
        const float32x4_t xv0 = vld1q_f32(xb + 0u), xv1 = vld1q_f32(xb + 4u);
        const float32x4_t xv2 = vld1q_f32(xb + 8u), xv3 = vld1q_f32(xb + 12u);
        const float32x4_t xv4 = vld1q_f32(xb + 16u), xv5 = vld1q_f32(xb + 20u);
        const float32x4_t xv6 = vld1q_f32(xb + 24u), xv7 = vld1q_f32(xb + 28u);
        const uint8_t* ptrs[4] = {r0 + b * 34u, r1 + b * 34u, r2 + b * 34u, r3 + b * 34u};
        float* accs[4] = {&a0, &a1, &a2, &a3};
        for (int k = 0; k < 4; ++k) {
            const float d = esmc_fp16_to_fp32(read_u16_n(ptrs[k]));
            const int8_t* qs = reinterpret_cast<const int8_t*>(ptrs[k] + 2);
            const int16x8_t q0 = vmovl_s8(vld1_s8(qs + 0u)), q1 = vmovl_s8(vld1_s8(qs + 8u));
            const int16x8_t q2 = vmovl_s8(vld1_s8(qs + 16u)), q3 = vmovl_s8(vld1_s8(qs + 24u));
            float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))), xv0);
            float32x4_t s1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0))), xv1);
            s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))), xv2);
            s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1))), xv3);
            s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2))), xv4);
            s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q2))), xv5);
            s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3))), xv6);
            s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q3))), xv7);
            *accs[k] += d * vaddvq_f32(vaddq_f32(s0, s1));
        }
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
}

inline void q4_4rows_neon(
    const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, const uint8_t* r3,
    const float* x, size_t blocks, float* out) {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t bias = vdupq_n_s8(-8);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (size_t b = 0; b < blocks; ++b) {
        const float* xb = x + b * 32u;
        const float32x4_t xv0 = vld1q_f32(xb + 0u), xv1 = vld1q_f32(xb + 4u);
        const float32x4_t xv2 = vld1q_f32(xb + 8u), xv3 = vld1q_f32(xb + 12u);
        const float32x4_t xv4 = vld1q_f32(xb + 16u), xv5 = vld1q_f32(xb + 20u);
        const float32x4_t xv6 = vld1q_f32(xb + 24u), xv7 = vld1q_f32(xb + 28u);
        const uint8_t* ptrs[4] = {r0 + b * 18u, r1 + b * 18u, r2 + b * 18u, r3 + b * 18u};
        float* accs[4] = {&a0, &a1, &a2, &a3};
        for (int k = 0; k < 4; ++k) {
            const float d = esmc_fp16_to_fp32(read_u16_n(ptrs[k]));
            const uint8x16_t raw = vld1q_u8(ptrs[k] + 2);
            const int8x16_t qlo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_lo)), bias);
            const int8x16_t qhi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias);
            const int16x8_t lo0 = vmovl_s8(vget_low_s8(qlo)), lo1 = vmovl_s8(vget_high_s8(qlo));
            const int16x8_t hi0 = vmovl_s8(vget_low_s8(qhi)), hi1 = vmovl_s8(vget_high_s8(qhi));
            float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), xv0);
            float32x4_t s1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), xv1);
            s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), xv2);
            s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), xv3);
            s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), xv4);
            s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), xv5);
            s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), xv6);
            s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), xv7);
            *accs[k] += d * vaddvq_f32(vaddq_f32(s0, s1));
        }
    }
    out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
}

}
#endif

#endif
