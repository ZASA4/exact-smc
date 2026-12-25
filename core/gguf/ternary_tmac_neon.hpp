#ifndef EXACT_SMC_TERNARY_TMAC_NEON_HPP
#define EXACT_SMC_TERNARY_TMAC_NEON_HPP

#include "exact_smc_ternary.h"
#include "exact_smc_gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define ESMC_HAS_NEON_LUT 1
#endif

namespace esmc_tmac {

// Split int16 T-MAC 16-entry LUT (lo: uint8, hi: int8) for 2-trit code c = (t0+1) | ((t1+1)<<2).
struct PairLut16 {
    uint8_t lo[16];
    int8_t hi[16];
};

// Precomputed base-3 decode table for TQ1_0 (zero %3 / /3 divisions in hot loop).
struct Tq1LutEntry { uint8_t p01; uint8_t p23; uint8_t t4; };

inline const std::array<Tq1LutEntry, 256>& tq1_decode_table() {
    static const std::array<Tq1LutEntry, 256> tbl = []() {
        std::array<Tq1LutEntry, 256> t{};
        for (int i = 0; i < 256; ++i) {
            int v = i;
            int d[5]{};
            for (int k = 0; k < 5; ++k) { d[k] = v % 3; v /= 3; }
            t[size_t(i)].p01 = uint8_t(d[0] | (d[1] << 2));
            t[size_t(i)].p23 = uint8_t(d[2] | (d[3] << 2));
            t[size_t(i)].t4 = uint8_t(d[4]);
        }
        return t;
    }();
    return tbl;
}

inline void build_pair_lut(int16_t q0, int16_t q1, PairLut16* out) {
    for (int i = 0; i < 16; ++i) {
        const int c0 = i & 3, c1 = (i >> 2) & 3;
        const int t0 = (c0 < 3) ? (c0 - 1) : 0;
        const int t1 = (c1 < 3) ? (c1 - 1) : 0;
        const int16_t v = int16_t(t0 * q0 + t1 * q1);
        out->lo[i] = uint8_t(v & 0xFF);
        out->hi[i] = int8_t((uint16_t(v) >> 8) & 0xFF);
    }
}

inline int16_t lookup_pair_scalar(const PairLut16& lut, uint8_t code) {
    return static_cast<int16_t>(
        uint16_t(lut.lo[code]) | (uint16_t(uint8_t(lut.hi[code])) << 8));
}

inline void build_block_luts(
    const float* x, size_t blocks, std::vector<float>& sx_out, std::vector<PairLut16>& luts_out) {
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
            build_pair_lut(int16_t(std::lrint(xb[2u * p] * inv)),
                           int16_t(std::lrint(xb[2u * p + 1u] * inv)), &bl[p]);
        }
    }
}

#ifdef ESMC_HAS_NEON_LUT
inline int32x4_t tmac_lookup4(const PairLut16& lut, uint8_t c0, uint8_t c1, uint8_t c2, uint8_t c3) {
    const uint8_t idx_arr[16] = {c0, c1, c2, c3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    const uint8x16_t idx = vld1q_u8(idx_arr);
    const uint8x16_t lo = vqtbl1q_u8(vld1q_u8(lut.lo), idx);
    const int8x16_t hi = vqtbl1q_s8(vld1q_s8(lut.hi), idx);
    const int16x8_t v16 = vreinterpretq_s16_u16(vorrq_u16(
        vmovl_u8(vget_low_u8(lo)),
        vshll_n_u8(vreinterpret_u8_s8(vget_low_s8(hi)), 8)));
    return vmovl_s16(vget_low_s16(v16));
}

inline void tmac_tq2_4rows(
    const esmc_block_tq2_0_t* w, size_t r0, size_t blocks, size_t b,
    const PairLut16* bl, int32x4_t* acc) {
    const uint8_t* q0 = w[(r0 + 0u) * blocks + b].qs;
    const uint8_t* q1 = w[(r0 + 1u) * blocks + b].qs;
    const uint8_t* q2 = w[(r0 + 2u) * blocks + b].qs;
    const uint8_t* q3 = w[(r0 + 3u) * blocks + b].qs;
    for (size_t j = 0; j < 64u; ++j) {
        const uint8_t b0 = q0[j], b1 = q1[j], b2 = q2[j], b3 = q3[j];
        *acc = vaddq_s32(*acc, tmac_lookup4(bl[2u * j], b0 & 15u, b1 & 15u, b2 & 15u, b3 & 15u));
        *acc = vaddq_s32(*acc, tmac_lookup4(bl[2u * j + 1u],
            uint8_t(b0 >> 4), uint8_t(b1 >> 4), uint8_t(b2 >> 4), uint8_t(b3 >> 4)));
    }
}

inline void tmac_tq1_4rows(
    const esmc_block_tq1_0_t* w, size_t r0, size_t blocks, size_t b,
    const PairLut16* bl, const std::array<Tq1LutEntry, 256>& dt, int32x4_t* acc) {
    const auto& k0 = w[(r0 + 0u) * blocks + b];
    const auto& k1 = w[(r0 + 1u) * blocks + b];
    const auto& k2 = w[(r0 + 2u) * blocks + b];
    const auto& k3 = w[(r0 + 3u) * blocks + b];
    for (size_t j = 0; j < 48u; ++j) {
        const auto& e0 = dt[k0.qs[j]], &e1 = dt[k1.qs[j]], &e2 = dt[k2.qs[j]], &e3 = dt[k3.qs[j]];
        const size_t tbase = j * 5u, p = tbase >> 1;
        if ((tbase & 1u) == 0u) {
            *acc = vaddq_s32(*acc, tmac_lookup4(bl[p], e0.p01, e1.p01, e2.p01, e3.p01));
            *acc = vaddq_s32(*acc, tmac_lookup4(bl[p + 1u], e0.p23, e1.p23, e2.p23, e3.p23));
            *acc = vaddq_s32(*acc, tmac_lookup4(bl[p + 2u],
                uint8_t(e0.t4 | 4u), uint8_t(e1.t4 | 4u), uint8_t(e2.t4 | 4u), uint8_t(e3.t4 | 4u)));
        } else {
            *acc = vaddq_s32(*acc, tmac_lookup4(bl[p],
                uint8_t(1u | ((e0.p01 & 3u) << 2)), uint8_t(1u | ((e1.p01 & 3u) << 2)),
                uint8_t(1u | ((e2.p01 & 3u) << 2)), uint8_t(1u | ((e3.p01 & 3u) << 2))));
            *acc = vaddq_s32(*acc, tmac_lookup4(bl[p + 1u],
                uint8_t(((e0.p01 >> 2) & 3u) | ((e0.p23 & 3u) << 2)),
                uint8_t(((e1.p01 >> 2) & 3u) | ((e1.p23 & 3u) << 2)),
                uint8_t(((e2.p01 >> 2) & 3u) | ((e2.p23 & 3u) << 2)),
                uint8_t(((e3.p01 >> 2) & 3u) | ((e3.p23 & 3u) << 2))));
            *acc = vaddq_s32(*acc, tmac_lookup4(bl[p + 2u],
                uint8_t(((e0.p23 >> 2) & 3u) | (e0.t4 << 2)),
                uint8_t(((e1.p23 >> 2) & 3u) | (e1.t4 << 2)),
                uint8_t(((e2.p23 >> 2) & 3u) | (e2.t4 << 2)),
                uint8_t(((e3.p23 >> 2) & 3u) | (e3.t4 << 2))));
        }
    }
    for (size_t j = 0; j < 4u; ++j) {
        const size_t p = 120u + j * 2u;
        *acc = vaddq_s32(*acc, tmac_lookup4(bl[p],
            k0.qh[j] & 15u, k1.qh[j] & 15u, k2.qh[j] & 15u, k3.qh[j] & 15u));
        *acc = vaddq_s32(*acc, tmac_lookup4(bl[p + 1u],
            uint8_t(k0.qh[j] >> 4), uint8_t(k1.qh[j] >> 4),
            uint8_t(k2.qh[j] >> 4), uint8_t(k3.qh[j] >> 4)));
    }
}
#endif

}

#endif
