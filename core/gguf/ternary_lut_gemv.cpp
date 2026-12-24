#include "exact_smc_ternary.h"
#include "exact_smc_gguf.h"
#include "exact_smc_pool.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define ESMC_HAS_NEON_LUT 1
#endif

namespace {

inline int8_t clamp_trit(int8_t t) { return t < 0 ? int8_t(-1) : (t > 0 ? int8_t(1) : int8_t(0)); }

// Build split 14-bit-accurate int16 LUT (hi: int8, lo: uint8) for 2-trit codes c = (t0+1) | ((t1+1)<<2).
// Entries 0..15 give t0*q0 + t1*q1 with ZERO multiplications in inner lookup loop.
struct PairLut16 {
    uint8_t lo[16];
    int8_t hi[16];
};

inline void build_pair_lut(int16_t q0, int16_t q1, PairLut16* out) {
    for (int i = 0; i < 16; ++i) {
        const int c0 = i & 3;
        const int c1 = (i >> 2) & 3;
        const int t0 = (c0 < 3) ? (c0 - 1) : 0;
        const int t1 = (c1 < 3) ? (c1 - 1) : 0;
        const int16_t v = int16_t(t0 * q0 + t1 * q1);
        out->lo[i] = uint8_t(v & 0xFF);
        out->hi[i] = int8_t((uint16_t(v) >> 8) & 0xFF);
    }
}

inline int16_t lookup_pair_scalar(const PairLut16& lut, uint8_t code) {
    const uint16_t u = uint16_t(lut.lo[code]) | (uint16_t(uint8_t(lut.hi[code])) << 8);
    return static_cast<int16_t>(u);
}

#ifdef ESMC_HAS_NEON_LUT
inline int32_t dot_tq2_block_neon(const esmc_block_tq2_0_t& blk, const PairLut16* luts) {
    auto lookup_byte = [&](uint8_t b, size_t p0) -> int32_t {
        const uint8x16_t i0 = vdupq_n_u8(uint8_t(b & 0x0Fu));
        const uint8x16_t i1 = vdupq_n_u8(uint8_t((b >> 4) & 0x0Fu));
        const uint8x16_t lo0 = vqtbl1q_u8(vld1q_u8(luts[p0].lo), i0);
        const int8x16_t hi0 = vqtbl1q_s8(vld1q_s8(luts[p0].hi), i0);
        const uint8x16_t lo1 = vqtbl1q_u8(vld1q_u8(luts[p0 + 1u].lo), i1);
        const int8x16_t hi1 = vqtbl1q_s8(vld1q_s8(luts[p0 + 1u].hi), i1);
        const int16_t s0 = static_cast<int16_t>(
            uint16_t(vgetq_lane_u8(lo0, 0)) | (uint16_t(uint8_t(vgetq_lane_s8(hi0, 0))) << 8));
        const int16_t s1 = static_cast<int16_t>(
            uint16_t(vgetq_lane_u8(lo1, 0)) | (uint16_t(uint8_t(vgetq_lane_s8(hi1, 0))) << 8));
        return int32_t(s0) + int32_t(s1);
    };
    int32x4_t acc = vdupq_n_s32(0);
    for (size_t j = 0; j < 64u; j += 4u) {
        const int32_t v[4] = {
            lookup_byte(blk.qs[j + 0u], (j + 0u) * 2u),
            lookup_byte(blk.qs[j + 1u], (j + 1u) * 2u),
            lookup_byte(blk.qs[j + 2u], (j + 2u) * 2u),
            lookup_byte(blk.qs[j + 3u], (j + 3u) * 2u),
        };
        acc = vaddq_s32(acc, vld1q_s32(v));
    }
    return vaddvq_s32(acc);
}
#endif

struct LutCtx {
    bool is_tq1 = false;
    const void* weights = nullptr;
    const float* sx_blocks = nullptr;
    const PairLut16* luts = nullptr;
    float* y = nullptr;
    size_t blocks = 0;
};

void lut_row_worker(size_t begin, size_t end, void* raw) {
    auto* c = static_cast<LutCtx*>(raw);
    for (size_t r = begin; r < end; ++r) {
        float row_sum = 0.0f;
        for (size_t b = 0; b < c->blocks; ++b) {
            const PairLut16* bl = c->luts + b * 128u;
            int32_t isum = 0;
            float d = 0.0f;
            if (!c->is_tq1) {
                const auto& blk = static_cast<const esmc_block_tq2_0_t*>(c->weights)[r * c->blocks + b];
                d = esmc_fp16_to_fp32(blk.d);
#ifdef ESMC_HAS_NEON_LUT
                isum = dot_tq2_block_neon(blk, bl);
#else
                for (size_t j = 0; j < 64u; ++j) {
                    const uint8_t byte = blk.qs[j];
                    isum += lookup_pair_scalar(bl[2 * j], byte & 0x0Fu);
                    isum += lookup_pair_scalar(bl[2 * j + 1], (byte >> 4) & 0x0Fu);
                }
#endif
            } else {
                const auto& blk = static_cast<const esmc_block_tq1_0_t*>(c->weights)[r * c->blocks + b];
                d = esmc_fp16_to_fp32(blk.d);
                int8_t trits[256];
                esmc_unpack_tq1_0(&blk, trits);
                for (size_t p = 0; p < 128u; ++p) {
                    const uint8_t code = uint8_t((trits[2 * p] + 1) | ((trits[2 * p + 1] + 1) << 2));
                    isum += lookup_pair_scalar(bl[p], code);
                }
            }
            row_sum += d * c->sx_blocks[b] * float(isum);
        }
        c->y[r] = row_sum;
    }
}

void build_block_luts(const float* x, size_t blocks, std::vector<float>& sx_out, std::vector<PairLut16>& luts_out) {
    sx_out.resize(blocks);
    luts_out.resize(blocks * 128u);
    for (size_t b = 0; b < blocks; ++b) {
        const float* xb = x + b * 256u;
        float amax = 0.0f;
        for (size_t i = 0; i < 256u; ++i) amax = std::max(amax, std::fabs(xb[i]));
        const float sx = (amax > 0.0f) ? (amax / 16380.0f) : 0.0f;
        const float inv = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
        sx_out[b] = sx;
        PairLut16* bl = luts_out.data() + b * 128u;
        for (size_t p = 0; p < 128u; ++p) {
            const int16_t q0 = int16_t(std::lrint(xb[2 * p] * inv));
            const int16_t q1 = int16_t(std::lrint(xb[2 * p + 1] * inv));
            build_pair_lut(q0, q1, &bl[p]);
        }
    }
}

}

extern "C" esmc_status_t esmc_pack_tq2_0(const int8_t trits[256], uint16_t d_f16, esmc_block_tq2_0_t* out) {
    if (!trits || !out) return ESMC_ERR_INVALID_ARG;
    for (size_t j = 0; j < 64u; ++j) {
        uint8_t byte = 0u;
        for (size_t k = 0; k < 4u; ++k) {
            const uint8_t c = uint8_t(clamp_trit(trits[j * 4u + k]) + 1);
            byte |= uint8_t(c << (2u * k));
        }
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
        for (size_t k = 0; k < 5u; ++k) {
            v = uint8_t(v + uint8_t(clamp_trit(trits[j * 5u + k]) + 1) * kPow3[k]);
        }
        out->qs[j] = v;
    }
    for (size_t j = 0; j < 4u; ++j) {
        uint8_t v = 0u;
        for (size_t k = 0; k < 4u; ++k) {
            v |= uint8_t(uint8_t(clamp_trit(trits[240u + j * 4u + k]) + 1) << (2u * k));
        }
        out->qh[j] = v;
    }
    out->d = d_f16;
    return ESMC_OK;
}

extern "C" void esmc_unpack_tq1_0(const esmc_block_tq1_0_t* blk, int8_t out_trits[256]) {
    if (!blk || !out_trits) return;
    for (size_t j = 0; j < 48u; ++j) {
        uint8_t v = blk->qs[j];
        for (size_t k = 0; k < 5u; ++k) {
            out_trits[j * 5u + k] = int8_t(int(v % 3u) - 1);
            v = uint8_t(v / 3u);
        }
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
    std::vector<float> sx; std::vector<PairLut16> luts;
    build_block_luts(x, blocks, sx, luts);
    LutCtx ctx{false, weights, sx.data(), luts.data(), y, blocks};
    return esmc_parallel_for(rows, 16u, lut_row_worker, &ctx);
}

extern "C" esmc_status_t esmc_gemv_tq1_0_lut_mt(
    const esmc_block_tq1_0_t* weights, const float* x, float* y, size_t rows, size_t cols) {
    if (!weights || !x || !y || cols == 0 || (cols % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    if (rows == 0) return ESMC_OK;
    const size_t blocks = cols / 256u;
    std::vector<float> sx; std::vector<PairLut16> luts;
    build_block_luts(x, blocks, sx, luts);
    LutCtx ctx{true, weights, sx.data(), luts.data(), y, blocks};
    return esmc_parallel_for(rows, 16u, lut_row_worker, &ctx);
}
