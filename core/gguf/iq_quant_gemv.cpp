#include "exact_smc_iq_quants.h"
#include "exact_smc_gguf.h"
#include "exact_smc_pool.h"
#include "iq_quant_scalar.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

extern "C" const int8_t esmc_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

namespace {

#if defined(__aarch64__)
inline float q2_k_row_neon(const esmc_block_q2_K_t* row, const float* x, size_t blocks) {
    double total = 0.0;
    const uint8x16_t m2 = vdupq_n_u8(3u);
    for (size_t b = 0; b < blocks; ++b) {
        const auto& blk = row[b];
        const float d = esmc_fp16_to_fp32(blk.d), dmin = esmc_fp16_to_fp32(blk.dmin);
        float32x4_t acc = vdupq_n_f32(0.0f);
        const uint8_t* q = blk.qs;
        const float* xb = x + b * 256u;
        int is = 0;
        for (size_t n = 0; n < 256u; n += 128u) {
            const uint8x16_t qlo = vld1q_u8(q), qhi = vld1q_u8(q + 16u);
            for (int j = 0; j < 4; ++j) {
                const int sh = j * 2;
                const uint8x16_t s0 = vandq_u8(vshlq_u8(qlo, vdupq_n_s8(-sh)), m2);
                const uint8x16_t s1 = vandq_u8(vshlq_u8(qhi, vdupq_n_s8(-sh)), m2);
                auto dot16 = [&](uint8x16_t qv, uint8_t sc, const float* xp) {
                    const float32x4_t dl = vdupq_n_f32(d * float(sc & 15u));
                    const float32x4_t ml = vdupq_n_f32(-dmin * float(sc >> 4));
                    const uint16x8_t lo = vmovl_u8(vget_low_u8(qv)), hi = vmovl_u8(vget_high_u8(qv));
                    acc = vfmaq_f32(acc, vfmaq_f32(ml, dl, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo)))), vld1q_f32(xp));
                    acc = vfmaq_f32(acc, vfmaq_f32(ml, dl, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo)))), vld1q_f32(xp + 4));
                    acc = vfmaq_f32(acc, vfmaq_f32(ml, dl, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi)))), vld1q_f32(xp + 8));
                    acc = vfmaq_f32(acc, vfmaq_f32(ml, dl, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi)))), vld1q_f32(xp + 12));
                };
                dot16(s0, blk.scales[is++], xb + n + j * 32u);
                dot16(s1, blk.scales[is++], xb + n + j * 32u + 16u);
            }
            q += 32;
        }
        total += double(vaddvq_f32(acc));
    }
    return static_cast<float>(total);
}

inline float q3_k_row_neon(const esmc_block_q3_K_t* row, const float* x, size_t blocks) {
    double total = 0.0;
    int8_t scales[16]{};
    const uint8x16_t m2 = vdupq_n_u8(3u);
    for (size_t b = 0; b < blocks; ++b) {
        const auto& blk = row[b];
        const float d_all = esmc_fp16_to_fp32(blk.d);
        esmc_iq::unpack_q3_scales(blk.scales, scales);
        float32x4_t acc = vdupq_n_f32(0.0f);
        const uint8_t* q = blk.qs;
        const uint8x16_t h0 = vld1q_u8(blk.hmask), h1 = vld1q_u8(blk.hmask + 16u);
        const float* xb = x + b * 256u;
        uint8_t m = 1u;
        int is = 0;
        for (size_t n = 0; n < 256u; n += 128u) {
            const uint8x16_t qlo = vld1q_u8(q), qhi = vld1q_u8(q + 16u);
            for (int j = 0; j < 4; ++j) {
                const int sh = j * 2;
                const uint8x16_t mv = vdupq_n_u8(m);
                auto dot16 = [&](uint8x16_t qv, uint8x16_t hv, int8_t sc, const float* xp) {
                    const uint8x16_t low2 = vandq_u8(vshlq_u8(qv, vdupq_n_s8(-sh)), m2);
                    const uint8x16_t sub4 = vbicq_u8(vdupq_n_u8(4u), vtstq_u8(hv, mv));
                    const int8x16_t s8 = vsubq_s8(vreinterpretq_s8_u8(low2), vreinterpretq_s8_u8(sub4));
                    const float32x4_t dl = vdupq_n_f32(d_all * float(int(sc) - 32));
                    const int16x8_t lo = vmovl_s8(vget_low_s8(s8)), hi = vmovl_s8(vget_high_s8(s8));
                    acc = vfmaq_f32(acc, vmulq_f32(dl, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)))), vld1q_f32(xp));
                    acc = vfmaq_f32(acc, vmulq_f32(dl, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)))), vld1q_f32(xp + 4));
                    acc = vfmaq_f32(acc, vmulq_f32(dl, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)))), vld1q_f32(xp + 8));
                    acc = vfmaq_f32(acc, vmulq_f32(dl, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)))), vld1q_f32(xp + 12));
                };
                dot16(qlo, h0, scales[is++], xb + n + j * 32u);
                dot16(qhi, h1, scales[is++], xb + n + j * 32u + 16u);
                m = uint8_t(m << 1);
            }
            q += 32;
        }
        total += double(vaddvq_f32(acc));
    }
    return static_cast<float>(total);
}

inline float iq4_xs_row_neon(const esmc_block_iq4_XS_t* row, const float* x, size_t blocks) {
    const int8x16_t lut = vld1q_s8(esmc_kvalues_iq4nl);
    const uint8x16_t m4 = vdupq_n_u8(0x0Fu);
    double total = 0.0;
    for (size_t b = 0; b < blocks; ++b) {
        const auto& blk = row[b];
        const float d = esmc_fp16_to_fp32(blk.d);
        float32x4_t acc = vdupq_n_f32(0.0f);
        const float* xb = x + b * 256u;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((blk.scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0Fu) |
                           (((blk.scales_h >> (2 * ib)) & 3u) << 4);
            const float32x4_t dl = vdupq_n_f32(d * float(ls - 32));
            const uint8x16_t raw = vld1q_u8(blk.qs + ib * 16);
            auto dot16 = [&](int8x16_t qv, const float* xp) {
                const int16x8_t lo = vmovl_s8(vget_low_s8(qv)), hi = vmovl_s8(vget_high_s8(qv));
                acc = vfmaq_f32(acc, vmulq_f32(dl, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)))), vld1q_f32(xp));
                acc = vfmaq_f32(acc, vmulq_f32(dl, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)))), vld1q_f32(xp + 4));
                acc = vfmaq_f32(acc, vmulq_f32(dl, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)))), vld1q_f32(xp + 8));
                acc = vfmaq_f32(acc, vmulq_f32(dl, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)))), vld1q_f32(xp + 12));
            };
            dot16(vqtbl1q_s8(lut, vandq_u8(raw, m4)), xb + ib * 32);
            dot16(vqtbl1q_s8(lut, vshrq_n_u8(raw, 4)), xb + ib * 32 + 16);
        }
        total += double(vaddvq_f32(acc));
    }
    return static_cast<float>(total);
}
#endif

struct IqJob { const void* w; const float* x; float* y; size_t blocks; int kind; };

void iq_worker(size_t begin, size_t end, void* raw) {
    const auto* j = static_cast<const IqJob*>(raw);
    for (size_t r = begin; r < end; ++r) {
#if defined(__aarch64__)
        if (j->kind == 0) j->y[r] = q2_k_row_neon(static_cast<const esmc_block_q2_K_t*>(j->w) + r * j->blocks, j->x, j->blocks);
        else if (j->kind == 1) j->y[r] = q3_k_row_neon(static_cast<const esmc_block_q3_K_t*>(j->w) + r * j->blocks, j->x, j->blocks);
        else j->y[r] = iq4_xs_row_neon(static_cast<const esmc_block_iq4_XS_t*>(j->w) + r * j->blocks, j->x, j->blocks);
#else
        if (j->kind == 0) j->y[r] = esmc_iq::q2_k_row_scalar(static_cast<const esmc_block_q2_K_t*>(j->w) + r * j->blocks, j->x, j->blocks);
        else if (j->kind == 1) j->y[r] = esmc_iq::q3_k_row_scalar(static_cast<const esmc_block_q3_K_t*>(j->w) + r * j->blocks, j->x, j->blocks);
        else j->y[r] = esmc_iq::iq4_xs_row_scalar(static_cast<const esmc_block_iq4_XS_t*>(j->w) + r * j->blocks, j->x, j->blocks);
#endif
    }
}

}

extern "C" void esmc_dequantize_row_iq4_xs(const esmc_block_iq4_XS_t* row, float* out, size_t cols) {
    if (!row || !out || (cols % 256u) != 0) return;
    const size_t blocks = cols / 256u;
    for (size_t b = 0; b < blocks; ++b) {
        const auto& blk = row[b];
        const float d = esmc_fp16_to_fp32(blk.d);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((blk.scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0Fu) |
                           (((blk.scales_h >> (2 * ib)) & 3u) << 4);
            const float dl = d * float(ls - 32);
            const uint8_t* q = blk.qs + ib * 16;
            float* o = out + b * 256u + ib * 32;
            for (int j = 0; j < 16; ++j) {
                o[j] = dl * float(esmc_kvalues_iq4nl[q[j] & 0x0Fu]);
                o[j + 16] = dl * float(esmc_kvalues_iq4nl[q[j] >> 4]);
            }
        }
    }
}

extern "C" esmc_status_t esmc_gemv_q2_k_scalar(const void* w, const float* x, float* y, size_t r, size_t c) {
    if (!w || !x || !y || c == 0 || (c % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    for (size_t i = 0; i < r; ++i) y[i] = esmc_iq::q2_k_row_scalar(static_cast<const esmc_block_q2_K_t*>(w) + i * (c / 256u), x, c / 256u);
    return ESMC_OK;
}
extern "C" esmc_status_t esmc_gemv_q2_k_mt(const void* w, const float* x, float* y, size_t r, size_t c) {
    if (!w || !x || !y || c == 0 || (c % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    if (r == 0) return ESMC_OK;
    IqJob j{w, x, y, c / 256u, 0}; return esmc_parallel_for(r, 16u, iq_worker, &j);
}
extern "C" esmc_status_t esmc_gemm_q2_k(const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    if (!w || !x || !y || n == 0 || c == 0 || (c % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    for (size_t p = 0; p < n; ++p) { const auto rc = esmc_gemv_q2_k_mt(w, x + p * c, y + p * r, r, c); if (rc != ESMC_OK) return rc; }
    return ESMC_OK;
}
extern "C" esmc_status_t esmc_gemv_q3_k_scalar(const void* w, const float* x, float* y, size_t r, size_t c) {
    if (!w || !x || !y || c == 0 || (c % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    for (size_t i = 0; i < r; ++i) y[i] = esmc_iq::q3_k_row_scalar(static_cast<const esmc_block_q3_K_t*>(w) + i * (c / 256u), x, c / 256u);
    return ESMC_OK;
}
extern "C" esmc_status_t esmc_gemv_q3_k_mt(const void* w, const float* x, float* y, size_t r, size_t c) {
    if (!w || !x || !y || c == 0 || (c % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    if (r == 0) return ESMC_OK;
    IqJob j{w, x, y, c / 256u, 1}; return esmc_parallel_for(r, 16u, iq_worker, &j);
}
extern "C" esmc_status_t esmc_gemm_q3_k(const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    if (!w || !x || !y || n == 0 || c == 0 || (c % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    for (size_t p = 0; p < n; ++p) { const auto rc = esmc_gemv_q3_k_mt(w, x + p * c, y + p * r, r, c); if (rc != ESMC_OK) return rc; }
    return ESMC_OK;
}
extern "C" esmc_status_t esmc_gemv_iq4_xs_scalar(const void* w, const float* x, float* y, size_t r, size_t c) {
    if (!w || !x || !y || c == 0 || (c % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    for (size_t i = 0; i < r; ++i) y[i] = esmc_iq::iq4_xs_row_scalar(static_cast<const esmc_block_iq4_XS_t*>(w) + i * (c / 256u), x, c / 256u);
    return ESMC_OK;
}
extern "C" esmc_status_t esmc_gemv_iq4_xs_mt(const void* w, const float* x, float* y, size_t r, size_t c) {
    if (!w || !x || !y || c == 0 || (c % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    if (r == 0) return ESMC_OK;
    IqJob j{w, x, y, c / 256u, 2}; return esmc_parallel_for(r, 16u, iq_worker, &j);
}
extern "C" esmc_status_t esmc_gemm_iq4_xs(const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    if (!w || !x || !y || n == 0 || c == 0 || (c % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    for (size_t p = 0; p < n; ++p) { const auto rc = esmc_gemv_iq4_xs_mt(w, x + p * c, y + p * r, r, c); if (rc != ESMC_OK) return rc; }
    return ESMC_OK;
}
