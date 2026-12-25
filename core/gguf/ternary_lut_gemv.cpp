#include "exact_smc_ternary.h"
#include "exact_smc_gguf.h"
#include "exact_smc_pool.h"
#include "ternary_tmac_neon.hpp"

#include <cstdint>
#include <vector>

namespace {

inline int8_t clamp_trit(int8_t t) { return t < 0 ? int8_t(-1) : (t > 0 ? int8_t(1) : int8_t(0)); }

struct LutCtx {
    bool is_tq1 = false;
    const void* weights = nullptr;
    const float* sx_blocks = nullptr;
    const esmc_tmac::PairLut16* luts = nullptr;
    const std::array<esmc_tmac::Tq1LutEntry, 256>* tq1_dt = nullptr;
    float* y = nullptr;
    size_t blocks = 0;
};

void lut_row_worker(size_t begin, size_t end, void* raw) {
    auto* c = static_cast<LutCtx*>(raw);
    size_t r = begin;
#ifdef ESMC_HAS_NEON_LUT
    for (; r + 4u <= end; r += 4u) {
        float32x4_t row_sum = vdupq_n_f32(0.0f);
        for (size_t b = 0; b < c->blocks; ++b) {
            const esmc_tmac::PairLut16* bl = c->luts + b * 128u;
            int32x4_t isum = vdupq_n_s32(0);
            float d_arr[4];
            if (!c->is_tq1) {
                const auto* w = static_cast<const esmc_block_tq2_0_t*>(c->weights);
                esmc_tmac::tmac_tq2_4rows(w, r, c->blocks, b, bl, &isum);
                for (size_t k = 0; k < 4u; ++k) d_arr[k] = esmc_fp16_to_fp32(w[(r + k) * c->blocks + b].d);
            } else {
                const auto* w = static_cast<const esmc_block_tq1_0_t*>(c->weights);
                esmc_tmac::tmac_tq1_4rows(w, r, c->blocks, b, bl, *c->tq1_dt, &isum);
                for (size_t k = 0; k < 4u; ++k) d_arr[k] = esmc_fp16_to_fp32(w[(r + k) * c->blocks + b].d);
            }
            const float32x4_t sc = vmulq_n_f32(vld1q_f32(d_arr), c->sx_blocks[b]);
            row_sum = vmlaq_f32(row_sum, sc, vcvtq_f32_s32(isum));
        }
        vst1q_f32(c->y + r, row_sum);
    }
#endif
    for (; r < end; ++r) {
        float row_sum = 0.0f;
        for (size_t b = 0; b < c->blocks; ++b) {
            const esmc_tmac::PairLut16* bl = c->luts + b * 128u;
            int32_t isum = 0;
            float d = 0.0f;
            if (!c->is_tq1) {
                const auto& blk = static_cast<const esmc_block_tq2_0_t*>(c->weights)[r * c->blocks + b];
                d = esmc_fp16_to_fp32(blk.d);
                for (size_t j = 0; j < 64u; ++j) {
                    const uint8_t byte = blk.qs[j];
                    isum += esmc_tmac::lookup_pair_scalar(bl[2u * j], byte & 0x0Fu);
                    isum += esmc_tmac::lookup_pair_scalar(bl[2u * j + 1u], uint8_t(byte >> 4));
                }
            } else {
                const auto& blk = static_cast<const esmc_block_tq1_0_t*>(c->weights)[r * c->blocks + b];
                d = esmc_fp16_to_fp32(blk.d);
                int8_t trits[256];
                esmc_unpack_tq1_0(&blk, trits);
                for (size_t p = 0; p < 128u; ++p) {
                    const uint8_t code = uint8_t((trits[2u * p] + 1) | ((trits[2u * p + 1u] + 1) << 2));
                    isum += esmc_tmac::lookup_pair_scalar(bl[p], code);
                }
            }
            row_sum += d * c->sx_blocks[b] * float(isum);
        }
        c->y[r] = row_sum;
    }
}

}

extern "C" esmc_status_t esmc_pack_tq2_0(const int8_t trits[256], uint16_t d_f16, esmc_block_tq2_0_t* out) {
    if (!trits || !out) return ESMC_ERR_INVALID_ARG;
    for (size_t j = 0; j < 64u; ++j) {
        uint8_t byte = 0u;
        for (size_t k = 0; k < 4u; ++k) byte |= uint8_t(uint8_t(clamp_trit(trits[j * 4u + k]) + 1) << (2u * k));
        out->qs[j] = byte;
    }
    out->d = d_f16;
    return ESMC_OK;
}

extern "C" void esmc_unpack_tq2_0(const esmc_block_tq2_0_t* blk, int8_t out_trits[256]) {
    if (!blk || !out_trits) return;
    for (size_t j = 0; j < 64u; ++j) {
        const uint8_t byte = blk->qs[j];
        for (size_t k = 0; k < 4u; ++k) {
            const uint8_t c = (byte >> (2u * k)) & 3u;
            out_trits[j * 4u + k] = (c < 3u) ? int8_t(int(c) - 1) : int8_t(0);
        }
    }
}

extern "C" esmc_status_t esmc_pack_tq1_0(const int8_t trits[256], uint16_t d_f16, esmc_block_tq1_0_t* out) {
    if (!trits || !out) return ESMC_ERR_INVALID_ARG;
    static constexpr uint8_t kPow3[5] = {1u, 3u, 9u, 27u, 81u};
    for (size_t j = 0; j < 48u; ++j) {
        uint8_t v = 0u;
        for (size_t k = 0; k < 5u; ++k) v = uint8_t(v + uint8_t(clamp_trit(trits[j * 5u + k]) + 1) * kPow3[k]);
        out->qs[j] = v;
    }
    for (size_t j = 0; j < 4u; ++j) {
        uint8_t v = 0u;
        for (size_t k = 0; k < 4u; ++k) v |= uint8_t(uint8_t(clamp_trit(trits[240u + j * 4u + k]) + 1) << (2u * k));
        out->qh[j] = v;
    }
    out->d = d_f16;
    return ESMC_OK;
}

extern "C" void esmc_unpack_tq1_0(const esmc_block_tq1_0_t* blk, int8_t out_trits[256]) {
    if (!blk || !out_trits) return;
    for (size_t j = 0; j < 48u; ++j) {
        uint8_t v = blk->qs[j];
        for (size_t k = 0; k < 5u; ++k) { out_trits[j * 5u + k] = int8_t(int(v % 3u) - 1); v = uint8_t(v / 3u); }
    }
    for (size_t j = 0; j < 4u; ++j) {
        const uint8_t v = blk->qh[j];
        for (size_t k = 0; k < 4u; ++k) {
            const uint8_t c = (v >> (2u * k)) & 3u;
            out_trits[240u + j * 4u + k] = (c < 3u) ? int8_t(int(c) - 1) : int8_t(0);
        }
    }
}

extern "C" esmc_status_t esmc_gemv_tq2_0_scalar(
    const esmc_block_tq2_0_t* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    const size_t blocks = cols / 256u;
    int8_t trits[256];
    for (size_t r = 0; r < rows; ++r) {
        float acc = 0.0f;
        for (size_t b = 0; b < blocks; ++b) {
            const auto& blk = weights[r * blocks + b];
            esmc_unpack_tq2_0(&blk, trits);
            const float* xb = x + b * 256u;
            float bsum = 0.0f;
            for (size_t i = 0; i < 256u; ++i) bsum += float(trits[i]) * xb[i];
            acc += esmc_fp16_to_fp32(blk.d) * bsum;
        }
        y[r] = acc;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gemv_tq1_0_scalar(
    const esmc_block_tq1_0_t* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    const size_t blocks = cols / 256u;
    int8_t trits[256];
    for (size_t r = 0; r < rows; ++r) {
        float acc = 0.0f;
        for (size_t b = 0; b < blocks; ++b) {
            const auto& blk = weights[r * blocks + b];
            esmc_unpack_tq1_0(&blk, trits);
            const float* xb = x + b * 256u;
            float bsum = 0.0f;
            for (size_t i = 0; i < 256u; ++i) bsum += float(trits[i]) * xb[i];
            acc += esmc_fp16_to_fp32(blk.d) * bsum;
        }
        y[r] = acc;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gemv_tq2_0_lut_mt(
    const esmc_block_tq2_0_t* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    if (rows == 0) return ESMC_OK;
    const size_t blocks = cols / 256u;
    std::vector<float> sx; std::vector<esmc_tmac::PairLut16> luts;
    esmc_tmac::build_block_luts(x, blocks, sx, luts);
    LutCtx ctx{false, weights, sx.data(), luts.data(), &esmc_tmac::tq1_decode_table(), y, blocks};
    return esmc_parallel_for(rows, 16u, lut_row_worker, &ctx);
}

extern "C" esmc_status_t esmc_gemv_tq1_0_lut_mt(
    const esmc_block_tq1_0_t* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    if (rows == 0) return ESMC_OK;
    const size_t blocks = cols / 256u;
    std::vector<float> sx; std::vector<esmc_tmac::PairLut16> luts;
    esmc_tmac::build_block_luts(x, blocks, sx, luts);
    LutCtx ctx{true, weights, sx.data(), luts.data(), &esmc_tmac::tq1_decode_table(), y, blocks};
    return esmc_parallel_for(rows, 16u, lut_row_worker, &ctx);
}
