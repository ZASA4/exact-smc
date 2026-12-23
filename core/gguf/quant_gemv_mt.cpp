#include "exact_smc_gguf.h"
#include "exact_smc_pool.h"

#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

inline uint16_t read_u16_mt(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

extern "C" int32_t esmc_dot_s8_sdot(const int8_t* a, const int8_t* b) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdupq_n_s32(0);
    acc = vdotq_s32(acc, vld1q_s8(a), vld1q_s8(b));
    acc = vdotq_s32(acc, vld1q_s8(a + 16), vld1q_s8(b + 16));
    return vaddvq_s32(acc);
#else
    int32_t acc = 0;
    for (int i = 0; i < 32; ++i) {
        acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return acc;
#endif
}

struct GemvCtx {
    const uint8_t* weights;
    const float* x;
    float* y;
    size_t blocks_per_row;
};

#if defined(__aarch64__)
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
        const float32x4_t xv0 = vld1q_f32(xb + 0u);
        const float32x4_t xv1 = vld1q_f32(xb + 4u);
        const float32x4_t xv2 = vld1q_f32(xb + 8u);
        const float32x4_t xv3 = vld1q_f32(xb + 12u);
        const float32x4_t xv4 = vld1q_f32(xb + 16u);
        const float32x4_t xv5 = vld1q_f32(xb + 20u);
        const float32x4_t xv6 = vld1q_f32(xb + 24u);
        const float32x4_t xv7 = vld1q_f32(xb + 28u);

        const uint8_t* ptrs[4] = {r0 + b * 34u, r1 + b * 34u, r2 + b * 34u, r3 + b * 34u};
        float* accs[4] = {&a0, &a1, &a2, &a3};
        for (int k = 0; k < 4; ++k) {
            const float d = esmc_fp16_to_fp32(read_u16_mt(ptrs[k]));
            const int8_t* qs = reinterpret_cast<const int8_t*>(ptrs[k] + 2);
            const int16x8_t q0 = vmovl_s8(vld1_s8(qs + 0u));
            const int16x8_t q1 = vmovl_s8(vld1_s8(qs + 8u));
            const int16x8_t q2 = vmovl_s8(vld1_s8(qs + 16u));
            const int16x8_t q3 = vmovl_s8(vld1_s8(qs + 24u));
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
        const float32x4_t xv0 = vld1q_f32(xb + 0u);
        const float32x4_t xv1 = vld1q_f32(xb + 4u);
        const float32x4_t xv2 = vld1q_f32(xb + 8u);
        const float32x4_t xv3 = vld1q_f32(xb + 12u);
        const float32x4_t xv4 = vld1q_f32(xb + 16u);
        const float32x4_t xv5 = vld1q_f32(xb + 20u);
        const float32x4_t xv6 = vld1q_f32(xb + 24u);
        const float32x4_t xv7 = vld1q_f32(xb + 28u);

        const uint8_t* ptrs[4] = {r0 + b * 18u, r1 + b * 18u, r2 + b * 18u, r3 + b * 18u};
        float* accs[4] = {&a0, &a1, &a2, &a3};
        for (int k = 0; k < 4; ++k) {
            const float d = esmc_fp16_to_fp32(read_u16_mt(ptrs[k]));
            const uint8x16_t raw = vld1q_u8(ptrs[k] + 2);
            const int8x16_t qlo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_lo)), bias);
            const int8x16_t qhi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias);
            const int16x8_t lo0 = vmovl_s8(vget_low_s8(qlo));
            const int16x8_t lo1 = vmovl_s8(vget_high_s8(qlo));
            const int16x8_t hi0 = vmovl_s8(vget_low_s8(qhi));
            const int16x8_t hi1 = vmovl_s8(vget_high_s8(qhi));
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
#endif

void q8_0_worker(size_t start, size_t end, void* raw_ctx) {
    const auto* ctx = static_cast<const GemvCtx*>(raw_ctx);
    const size_t blocks = ctx->blocks_per_row;
    const size_t row_bytes = blocks * 34u;
    size_t r = start;
#if defined(__aarch64__)
    for (; r + 4u <= end; r += 4u) {
        q8_4rows_neon(
            ctx->weights + r * row_bytes,
            ctx->weights + (r + 1u) * row_bytes,
            ctx->weights + (r + 2u) * row_bytes,
            ctx->weights + (r + 3u) * row_bytes,
            ctx->x, blocks, ctx->y + r);
    }
    for (; r < end; ++r) {
        const uint8_t* row_ptr = ctx->weights + r * row_bytes;
        float acc = 0.0f;
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* blk = row_ptr + b * 34u;
            const float d = esmc_fp16_to_fp32(read_u16_mt(blk));
            acc += d * dot_q8_block_neon(reinterpret_cast<const int8_t*>(blk + 2), ctx->x + b * 32u);
        }
        ctx->y[r] = acc;
    }
#else
    for (; r + 4u <= end; r += 4u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const uint8_t* p0 = ctx->weights + r * row_bytes;
        const uint8_t* p1 = p0 + row_bytes;
        const uint8_t* p2 = p1 + row_bytes;
        const uint8_t* p3 = p2 + row_bytes;
        for (size_t b = 0; b < blocks; ++b) {
            const float* xb = ctx->x + b * 32u;
            const uint8_t* b0 = p0 + b * 34u;
            const uint8_t* b1 = p1 + b * 34u;
            const uint8_t* b2 = p2 + b * 34u;
            const uint8_t* b3 = p3 + b * 34u;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                const float xj = xb[j];
                s0 += static_cast<float>(reinterpret_cast<const int8_t*>(b0 + 2)[j]) * xj;
                s1 += static_cast<float>(reinterpret_cast<const int8_t*>(b1 + 2)[j]) * xj;
                s2 += static_cast<float>(reinterpret_cast<const int8_t*>(b2 + 2)[j]) * xj;
                s3 += static_cast<float>(reinterpret_cast<const int8_t*>(b3 + 2)[j]) * xj;
            }
            a0 += esmc_fp16_to_fp32(read_u16_mt(b0)) * s0;
            a1 += esmc_fp16_to_fp32(read_u16_mt(b1)) * s1;
            a2 += esmc_fp16_to_fp32(read_u16_mt(b2)) * s2;
            a3 += esmc_fp16_to_fp32(read_u16_mt(b3)) * s3;
        }
        ctx->y[r] = a0; ctx->y[r + 1u] = a1; ctx->y[r + 2u] = a2; ctx->y[r + 3u] = a3;
    }
    for (; r < end; ++r) {
        const uint8_t* row_ptr = ctx->weights + r * row_bytes;
        float acc = 0.0f;
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* blk = row_ptr + b * 34u;
            const float d = esmc_fp16_to_fp32(read_u16_mt(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            const float* xb = ctx->x + b * 32u;
            float s = 0.0f;
            for (size_t j = 0; j < 32u; ++j) s += static_cast<float>(qs[j]) * xb[j];
            acc += d * s;
        }
        ctx->y[r] = acc;
    }
#endif
}

void q4_0_worker(size_t start, size_t end, void* raw_ctx) {
    const auto* ctx = static_cast<const GemvCtx*>(raw_ctx);
    const size_t blocks = ctx->blocks_per_row;
    const size_t row_bytes = blocks * 18u;
    size_t r = start;
#if defined(__aarch64__)
    for (; r + 4u <= end; r += 4u) {
        q4_4rows_neon(
            ctx->weights + r * row_bytes,
            ctx->weights + (r + 1u) * row_bytes,
            ctx->weights + (r + 2u) * row_bytes,
            ctx->weights + (r + 3u) * row_bytes,
            ctx->x, blocks, ctx->y + r);
    }
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t bias = vdupq_n_s8(-8);
    for (; r < end; ++r) {
        const uint8_t* row_ptr = ctx->weights + r * row_bytes;
        float acc = 0.0f;
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* blk = row_ptr + b * 18u;
            const float d = esmc_fp16_to_fp32(read_u16_mt(blk));
            const uint8x16_t raw = vld1q_u8(blk + 2);
            const int8x16_t qlo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_lo)), bias);
            const int8x16_t qhi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias);
            const float* xb = ctx->x + b * 32u;
            const int16x8_t lo0 = vmovl_s8(vget_low_s8(qlo));
            const int16x8_t lo1 = vmovl_s8(vget_high_s8(qlo));
            const int16x8_t hi0 = vmovl_s8(vget_low_s8(qhi));
            const int16x8_t hi1 = vmovl_s8(vget_high_s8(qhi));
            float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), vld1q_f32(xb + 0u));
            float32x4_t s1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vld1q_f32(xb + 4u));
            s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), vld1q_f32(xb + 8u));
            s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vld1q_f32(xb + 12u));
            s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), vld1q_f32(xb + 16u));
            s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vld1q_f32(xb + 20u));
            s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), vld1q_f32(xb + 24u));
            s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vld1q_f32(xb + 28u));
            acc += d * vaddvq_f32(vaddq_f32(s0, s1));
        }
        ctx->y[r] = acc;
    }
#else
    for (; r < end; ++r) {
        const uint8_t* row_ptr = ctx->weights + r * row_bytes;
        float acc = 0.0f;
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* blk = row_ptr + b * 18u;
            const float d = esmc_fp16_to_fp32(read_u16_mt(blk));
            const uint8_t* qs = blk + 2;
            const float* xb = ctx->x + b * 32u;
            float s = 0.0f;
            for (size_t j = 0; j < 16u; ++j) {
                s += static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * xb[j];
                s += static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * xb[j + 16u];
            }
            acc += d * s;
        }
        ctx->y[r] = acc;
    }
#endif
}

}

extern "C" esmc_status_t esmc_gemv_q8_0_mt(
    const void* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 32u) != 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    if (rows == 0) return ESMC_OK;
    GemvCtx ctx{static_cast<const uint8_t*>(weights), x, y, cols / 32u};
    return esmc_parallel_for(rows, 16u, q8_0_worker, &ctx);
}

extern "C" esmc_status_t esmc_gemv_q4_0_mt(
    const void* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 32u) != 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    if (rows == 0) return ESMC_OK;
    GemvCtx ctx{static_cast<const uint8_t*>(weights), x, y, cols / 32u};
    return esmc_parallel_for(rows, 16u, q4_0_worker, &ctx);
}
