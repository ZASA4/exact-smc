#ifndef EXACT_SMC_IQ_QUANT_SCALAR_HPP
#define EXACT_SMC_IQ_QUANT_SCALAR_HPP

#include "exact_smc_iq_quants.h"
#include "exact_smc_gguf.h"

#include <cstring>

namespace esmc_iq {

inline void unpack_q3_scales(const uint8_t sc[12], int8_t out[16]) {
    uint32_t aux[4]{};
    std::memcpy(aux, sc, 12);
    const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu, tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
    aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
    std::memcpy(out, aux, 16);
}

inline float q2_k_row_scalar(const esmc_block_q2_K_t* row, const float* x, size_t blocks) {
    double acc = 0.0;
    for (size_t b = 0; b < blocks; ++b) {
        const auto& blk = row[b];
        const double d = esmc_fp16_to_fp32(blk.d), dmin = esmc_fp16_to_fp32(blk.dmin);
        const uint8_t* q = blk.qs;
        const float* xb = x + b * 256u;
        int is = 0;
        for (size_t n = 0; n < 256u; n += 128u) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = blk.scales[is++];
                double dl = d * double(sc & 0x0Fu), ml = dmin * double(sc >> 4);
                for (size_t l = 0; l < 16u; ++l)
                    acc += (dl * double((q[l] >> shift) & 3u) - ml) * double(xb[n + j * 32u + l]);
                sc = blk.scales[is++];
                dl = d * double(sc & 0x0Fu); ml = dmin * double(sc >> 4);
                for (size_t l = 0; l < 16u; ++l)
                    acc += (dl * double((q[l + 16u] >> shift) & 3u) - ml) * double(xb[n + j * 32u + 16u + l]);
                shift += 2;
            }
            q += 32;
        }
    }
    return static_cast<float>(acc);
}

inline float q3_k_row_scalar(const esmc_block_q3_K_t* row, const float* x, size_t blocks) {
    double acc = 0.0;
    int8_t scales[16]{};
    for (size_t b = 0; b < blocks; ++b) {
        const auto& blk = row[b];
        const double d_all = esmc_fp16_to_fp32(blk.d);
        unpack_q3_scales(blk.scales, scales);
        const uint8_t* q = blk.qs;
        const uint8_t* hm = blk.hmask;
        const float* xb = x + b * 256u;
        uint8_t m = 1u;
        int is = 0;
        for (size_t n = 0; n < 256u; n += 128u) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                double dl = d_all * double(int(scales[is++]) - 32);
                for (size_t l = 0; l < 16u; ++l)
                    acc += dl * double(int((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4)) * double(xb[n + j * 32u + l]);
                dl = d_all * double(int(scales[is++]) - 32);
                for (size_t l = 0; l < 16u; ++l)
                    acc += dl * double(int((q[l + 16u] >> shift) & 3u) - ((hm[l + 16u] & m) ? 0 : 4)) * double(xb[n + j * 32u + 16u + l]);
                shift += 2;
                m = uint8_t(m << 1);
            }
            q += 32;
        }
    }
    return static_cast<float>(acc);
}

inline float iq4_xs_row_scalar(const esmc_block_iq4_XS_t* row, const float* x, size_t blocks) {
    double acc = 0.0;
    for (size_t b = 0; b < blocks; ++b) {
        const auto& blk = row[b];
        const double d = esmc_fp16_to_fp32(blk.d);
        const uint8_t* qs = blk.qs;
        const float* xb = x + b * 256u;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((blk.scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0Fu) |
                           (((blk.scales_h >> (2 * ib)) & 3u) << 4);
            const double dl = d * double(ls - 32);
            const uint8_t* q = qs + ib * 16;
            const float* xib = xb + ib * 32;
            for (int j = 0; j < 16; ++j) {
                acc += dl * double(esmc_kvalues_iq4nl[q[j] & 0x0Fu]) * double(xib[j]);
                acc += dl * double(esmc_kvalues_iq4nl[q[j] >> 4]) * double(xib[j + 16]);
            }
        }
    }
    return static_cast<float>(acc);
}

}

#endif
