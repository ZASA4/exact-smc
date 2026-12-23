#include "exact_smc_gguf.h"

#include <cmath>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

inline uint16_t read_u16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

}

extern "C" float esmc_fp16_to_fp32(uint16_t bits) {
    const uint32_t sign = (static_cast<uint32_t>(bits) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(bits) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(bits) & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float res = 0.0f;
    std::memcpy(&res, &out, sizeof(res));
    return res;
}

extern "C" uint16_t esmc_fp32_to_fp16(float value) {
    uint32_t x = 0;
    std::memcpy(&x, &value, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const uint32_t rounded = mant + 0x1000u;
    int32_t final_exp = exp;
    if (rounded & 0x00800000u) {
        mant = 0;
        ++final_exp;
        if (final_exp >= 31) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
    } else {
        mant = rounded;
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(final_exp) << 10) | (mant >> 13));
}

extern "C" esmc_status_t esmc_gemv_q8_0_scalar(
    const void* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 32u) != 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    const size_t blocks_per_row = cols / 32u;
    const auto* w_bytes = static_cast<const uint8_t*>(weights);
    for (size_t r = 0; r < rows; ++r) {
        float acc = 0.0f;
        const uint8_t* row_ptr = w_bytes + r * blocks_per_row * 34u;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row_ptr + b * 34u;
            const float d = esmc_fp16_to_fp32(read_u16(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            const float* xb = x + b * 32u;
            float block_sum = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                block_sum += static_cast<float>(qs[j]) * xb[j];
            }
            acc += d * block_sum;
        }
        y[r] = acc;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gemv_q8_0_simd(
    const void* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 32u) != 0) {
        return ESMC_ERR_INVALID_ARG;
    }
#if defined(__aarch64__)
    const size_t blocks_per_row = cols / 32u;
    const auto* w_bytes = static_cast<const uint8_t*>(weights);
    for (size_t r = 0; r < rows; ++r) {
        float acc = 0.0f;
        const uint8_t* row_ptr = w_bytes + r * blocks_per_row * 34u;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row_ptr + b * 34u;
            const float d = esmc_fp16_to_fp32(read_u16(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            const float* xb = x + b * 32u;
            float32x4_t bsum0 = vdupq_n_f32(0.0f);
            float32x4_t bsum1 = vdupq_n_f32(0.0f);
            for (size_t j = 0; j < 32u; j += 8u) {
                const int8x8_t q8 = vld1_s8(qs + j);
                const int16x8_t q16 = vmovl_s8(q8);
                const float32x4_t qlo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                const float32x4_t qhi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
                bsum0 = vfmaq_f32(bsum0, qlo, vld1q_f32(xb + j));
                bsum1 = vfmaq_f32(bsum1, qhi, vld1q_f32(xb + j + 4u));
            }
            acc += d * vaddvq_f32(vaddq_f32(bsum0, bsum1));
        }
        y[r] = acc;
    }
    return ESMC_OK;
#else
    return esmc_gemv_q8_0_scalar(weights, x, y, rows, cols);
#endif
}

extern "C" esmc_status_t esmc_gemv_q4_0_scalar(
    const void* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 32u) != 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    const size_t blocks_per_row = cols / 32u;
    const auto* w_bytes = static_cast<const uint8_t*>(weights);
    for (size_t r = 0; r < rows; ++r) {
        float acc = 0.0f;
        const uint8_t* row_ptr = w_bytes + r * blocks_per_row * 18u;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row_ptr + b * 18u;
            const float d = esmc_fp16_to_fp32(read_u16(blk));
            const uint8_t* qs = blk + 2;
            const float* xb = x + b * 32u;
            float block_sum = 0.0f;
            for (size_t j = 0; j < 16u; ++j) {
                const int lo = static_cast<int>(qs[j] & 0x0Fu) - 8;
                const int hi = static_cast<int>(qs[j] >> 4) - 8;
                block_sum += static_cast<float>(lo) * xb[j];
                block_sum += static_cast<float>(hi) * xb[j + 16u];
            }
            acc += d * block_sum;
        }
        y[r] = acc;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gemv_q4_0_simd(
    const void* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 32u) != 0) {
        return ESMC_ERR_INVALID_ARG;
    }
#if defined(__aarch64__)
    const size_t blocks_per_row = cols / 32u;
    const auto* w_bytes = static_cast<const uint8_t*>(weights);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t bias = vdupq_n_s8(-8);
    for (size_t r = 0; r < rows; ++r) {
        float acc = 0.0f;
        const uint8_t* row_ptr = w_bytes + r * blocks_per_row * 18u;
        for (size_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row_ptr + b * 18u;
            const float d = esmc_fp16_to_fp32(read_u16(blk));
            const uint8x16_t raw = vld1q_u8(blk + 2);
            const int8x16_t qlo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_lo)), bias);
            const int8x16_t qhi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias);
            const float* xb = x + b * 32u;
            int8_t buf_lo[16];
            int8_t buf_hi[16];
            vst1q_s8(buf_lo, qlo);
            vst1q_s8(buf_hi, qhi);
            float32x4_t s0 = vdupq_n_f32(0.0f);
            float32x4_t s1 = vdupq_n_f32(0.0f);
            for (size_t j = 0; j < 16u; j += 8u) {
                const int16x8_t a16 = vmovl_s8(vld1_s8(buf_lo + j));
                const int16x8_t b16 = vmovl_s8(vld1_s8(buf_hi + j));
                s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(a16))), vld1q_f32(xb + j));
                s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(a16))), vld1q_f32(xb + j + 4u));
                s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_low_s16(b16))), vld1q_f32(xb + j + 16u));
                s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(b16))), vld1q_f32(xb + j + 20u));
            }
            acc += d * vaddvq_f32(vaddq_f32(s0, s1));
        }
        y[r] = acc;
    }
    return ESMC_OK;
#else
    return esmc_gemv_q4_0_scalar(weights, x, y, rows, cols);
#endif
}

extern "C" esmc_status_t esmc_gemv_f32_simd(
    const float* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y) return ESMC_ERR_INVALID_ARG;
    for (size_t r = 0; r < rows; ++r) {
        const float* row = weights + r * cols;
#if defined(__aarch64__)
        size_t c = 0;
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (; c + 4u <= cols; c += 4u) {
            acc = vfmaq_f32(acc, vld1q_f32(row + c), vld1q_f32(x + c));
        }
        float sum = vaddvq_f32(acc);
        for (; c < cols; ++c) sum += row[c] * x[c];
        y[r] = sum;
#else
        float sum = 0.0f;
        for (size_t c = 0; c < cols; ++c) sum += row[c] * x[c];
        y[r] = sum;
#endif
    }
    return ESMC_OK;
}
