#include "exact_smc_kquants.h"
#include "exact_smc_gguf.h"
#include "exact_smc_pool.h"

#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = static_cast<uint8_t>(q[j] & 63u);
        *m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline float q4_k_row_scalar(const esmc_block_q4_K_t* row, const float* x, size_t blocks) {
    double acc = 0.0;
    for (size_t b = 0; b < blocks; ++b) {
        const esmc_block_q4_K_t& blk = row[b];
        const double d = static_cast<double>(esmc_fp16_to_fp32(blk.d));
        const double dmin = static_cast<double>(esmc_fp16_to_fp32(blk.dmin));
        const uint8_t* q = blk.qs;
        const float* xb = x + b * 256u;
        int is = 0;
        for (size_t j = 0; j < 256u; j += 64u) {
            uint8_t sc = 0, m = 0;
            get_scale_min_k4(is, blk.scales, &sc, &m);
            const double d1 = d * static_cast<double>(sc);
            const double m1 = dmin * static_cast<double>(m);
            get_scale_min_k4(is + 1, blk.scales, &sc, &m);
            const double d2 = d * static_cast<double>(sc);
            const double m2 = dmin * static_cast<double>(m);
            for (size_t l = 0; l < 32u; ++l) {
                acc += (d1 * static_cast<double>(q[l] & 0x0Fu) - m1) * static_cast<double>(xb[j + l]);
            }
            for (size_t l = 0; l < 32u; ++l) {
                acc += (d2 * static_cast<double>(q[l] >> 4) - m2) * static_cast<double>(xb[j + 32u + l]);
            }
            q += 32;
            is += 2;
        }
    }
    return static_cast<float>(acc);
}

inline float q6_k_row_scalar(const esmc_block_q6_K_t* row, const float* x, size_t blocks) {
    double acc = 0.0;
    for (size_t b = 0; b < blocks; ++b) {
        const esmc_block_q6_K_t& blk = row[b];
        const double d = static_cast<double>(esmc_fp16_to_fp32(blk.d));
        const uint8_t* ql = blk.ql;
        const uint8_t* qh = blk.qh;
        const int8_t* sc = blk.scales;
        const float* xb = x + b * 256u;
        for (size_t n = 0; n < 256u; n += 128u) {
            for (size_t l = 0; l < 32u; ++l) {
                const size_t is = l / 16u;
                const int8_t q1 = static_cast<int8_t>((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                acc += (d * static_cast<double>(sc[is + 0u]) * static_cast<double>(q1)) * static_cast<double>(xb[n + l]);
                acc += (d * static_cast<double>(sc[is + 2u]) * static_cast<double>(q2)) * static_cast<double>(xb[n + l + 32u]);
                acc += (d * static_cast<double>(sc[is + 4u]) * static_cast<double>(q3)) * static_cast<double>(xb[n + l + 64u]);
                acc += (d * static_cast<double>(sc[is + 6u]) * static_cast<double>(q4)) * static_cast<double>(xb[n + l + 96u]);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return static_cast<float>(acc);
}

#if defined(__aarch64__)
inline float q4_k_row_neon(const esmc_block_q4_K_t* row, const float* x, size_t blocks) {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    double total = 0.0;
    for (size_t b = 0; b < blocks; ++b) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        const esmc_block_q4_K_t& blk = row[b];
        const float d = esmc_fp16_to_fp32(blk.d);
        const float dmin = esmc_fp16_to_fp32(blk.dmin);
        const uint8_t* q = blk.qs;
        const float* xb = x + b * 256u;
        int is = 0;
        for (size_t j = 0; j < 256u; j += 64u) {
            uint8_t sc = 0, m = 0;
            get_scale_min_k4(is, blk.scales, &sc, &m);
            const float32x4_t d1 = vdupq_n_f32(d * static_cast<float>(sc));
            const float32x4_t m1 = vdupq_n_f32(-dmin * static_cast<float>(m));
            get_scale_min_k4(is + 1, blk.scales, &sc, &m);
            const float32x4_t d2 = vdupq_n_f32(d * static_cast<float>(sc));
            const float32x4_t m2 = vdupq_n_f32(-dmin * static_cast<float>(m));

            for (size_t k = 0; k < 2u; ++k) {
                const uint8x16_t raw = vld1q_u8(q + k * 16u);
                const uint8x16_t lo = vandq_u8(raw, mask_lo);
                const uint8x16_t hi = vshrq_n_u8(raw, 4);
                const uint16x8_t lo0 = vmovl_u8(vget_low_u8(lo));
                const uint16x8_t lo1 = vmovl_u8(vget_high_u8(lo));
                const uint16x8_t hi0 = vmovl_u8(vget_low_u8(hi));
                const uint16x8_t hi1 = vmovl_u8(vget_high_u8(hi));
                const float* xl = xb + j + k * 16u;
                const float* xh = xb + j + 32u + k * 16u;

                acc = vfmaq_f32(acc, vfmaq_f32(m1, d1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo0)))), vld1q_f32(xl + 0u));
                acc = vfmaq_f32(acc, vfmaq_f32(m1, d1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo0)))), vld1q_f32(xl + 4u));
                acc = vfmaq_f32(acc, vfmaq_f32(m1, d1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo1)))), vld1q_f32(xl + 8u));
                acc = vfmaq_f32(acc, vfmaq_f32(m1, d1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo1)))), vld1q_f32(xl + 12u));

                acc = vfmaq_f32(acc, vfmaq_f32(m2, d2, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi0)))), vld1q_f32(xh + 0u));
                acc = vfmaq_f32(acc, vfmaq_f32(m2, d2, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi0)))), vld1q_f32(xh + 4u));
                acc = vfmaq_f32(acc, vfmaq_f32(m2, d2, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi1)))), vld1q_f32(xh + 8u));
                acc = vfmaq_f32(acc, vfmaq_f32(m2, d2, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi1)))), vld1q_f32(xh + 12u));
            }
            q += 32;
            is += 2;
        }
        total += static_cast<double>(vaddvq_f32(acc));
    }
    return static_cast<float>(total);
}

inline void accum_u8_s32(float32x4_t& acc, float scale, const uint8x16_t raw, const float* x) {
    const int8x16_t s8 = vsubq_s8(vreinterpretq_s8_u8(raw), vdupq_n_s8(32));
    const int16x8_t lo = vmovl_s8(vget_low_s8(s8));
    const int16x8_t hi = vmovl_s8(vget_high_s8(s8));
    const float32x4_t sv = vdupq_n_f32(scale);
    acc = vfmaq_f32(acc, vmulq_f32(sv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)))), vld1q_f32(x + 0u));
    acc = vfmaq_f32(acc, vmulq_f32(sv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)))), vld1q_f32(x + 4u));
    acc = vfmaq_f32(acc, vmulq_f32(sv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)))), vld1q_f32(x + 8u));
    acc = vfmaq_f32(acc, vmulq_f32(sv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)))), vld1q_f32(x + 12u));
}

inline float q6_k_row_neon(const esmc_block_q6_K_t* row, const float* x, size_t blocks) {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const uint8x16_t mask_2 = vdupq_n_u8(0x03u);
    double total = 0.0;
    for (size_t b = 0; b < blocks; ++b) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        const esmc_block_q6_K_t& blk = row[b];
        const float d = esmc_fp16_to_fp32(blk.d);
        const uint8_t* ql = blk.ql;
        const uint8_t* qh = blk.qh;
        const int8_t* sc = blk.scales;
        const float* xb = x + b * 256u;
        for (size_t n = 0; n < 256u; n += 128u) {
            for (size_t is = 0; is < 2u; ++is) {
                const size_t off = is * 16u;
                const uint8x16_t l0 = vld1q_u8(ql + off);
                const uint8x16_t l1 = vld1q_u8(ql + 32u + off);
                const uint8x16_t hv = vld1q_u8(qh + off);
                const uint8x16_t q1 = vorrq_u8(vandq_u8(l0, mask_lo), vshlq_n_u8(vandq_u8(hv, mask_2), 4));
                const uint8x16_t q2 = vorrq_u8(vandq_u8(l1, mask_lo), vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 2), mask_2), 4));
                const uint8x16_t q3 = vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 4), mask_2), 4));
                const uint8x16_t q4 = vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(hv, 6), mask_2), 4));
                const float* xn = xb + n + off;
                accum_u8_s32(acc, d * static_cast<float>(sc[is + 0u]), q1, xn + 0u);
                accum_u8_s32(acc, d * static_cast<float>(sc[is + 2u]), q2, xn + 32u);
                accum_u8_s32(acc, d * static_cast<float>(sc[is + 4u]), q3, xn + 64u);
                accum_u8_s32(acc, d * static_cast<float>(sc[is + 6u]), q4, xn + 96u);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        total += static_cast<double>(vaddvq_f32(acc));
    }
    return static_cast<float>(total);
}
#endif

struct KQuantCtx {
    const void* weights;
    const float* x;
    float* y;
    size_t blocks;
};

void q4_k_worker(size_t start, size_t end, void* raw) {
    const auto* ctx = static_cast<const KQuantCtx*>(raw);
    const auto* w = static_cast<const esmc_block_q4_K_t*>(ctx->weights);
    for (size_t r = start; r < end; ++r) {
#if defined(__aarch64__)
        ctx->y[r] = q4_k_row_neon(w + r * ctx->blocks, ctx->x, ctx->blocks);
#else
        ctx->y[r] = q4_k_row_scalar(w + r * ctx->blocks, ctx->x, ctx->blocks);
#endif
    }
}

void q6_k_worker(size_t start, size_t end, void* raw) {
    const auto* ctx = static_cast<const KQuantCtx*>(raw);
    const auto* w = static_cast<const esmc_block_q6_K_t*>(ctx->weights);
    for (size_t r = start; r < end; ++r) {
#if defined(__aarch64__)
        ctx->y[r] = q6_k_row_neon(w + r * ctx->blocks, ctx->x, ctx->blocks);
#else
        ctx->y[r] = q6_k_row_scalar(w + r * ctx->blocks, ctx->x, ctx->blocks);
#endif
    }
}

}

extern "C" esmc_status_t esmc_gemv_q4_k_scalar(
    const void* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    const size_t blocks = cols / 256u;
    const auto* w = static_cast<const esmc_block_q4_K_t*>(weights);
    for (size_t r = 0; r < rows; ++r) {
        y[r] = q4_k_row_scalar(w + r * blocks, x, blocks);
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gemv_q4_k_mt(
    const void* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    if (rows == 0) return ESMC_OK;
    KQuantCtx ctx{weights, x, y, cols / 256u};
    return esmc_parallel_for(rows, 16u, q4_k_worker, &ctx);
}

extern "C" esmc_status_t esmc_gemv_q6_k_scalar(
    const void* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    const size_t blocks = cols / 256u;
    const auto* w = static_cast<const esmc_block_q6_K_t*>(weights);
    for (size_t r = 0; r < rows; ++r) {
        y[r] = q6_k_row_scalar(w + r * blocks, x, blocks);
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gemv_q6_k_mt(
    const void* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    if (rows == 0) return ESMC_OK;
    KQuantCtx ctx{weights, x, y, cols / 256u};
    return esmc_parallel_for(rows, 16u, q6_k_worker, &ctx);
}
