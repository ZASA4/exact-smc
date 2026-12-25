#include "exact_smc_iq_quants.h"
#include "exact_smc_gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int test_iq_quants() {
    static_assert(sizeof(esmc_block_q2_K_t) == 84, "Q2_K must be 84 bytes");
    static_assert(sizeof(esmc_block_q3_K_t) == 110, "Q3_K must be 110 bytes");
    static_assert(sizeof(esmc_block_iq4_XS_t) == 136, "IQ4_XS must be 136 bytes");

    static constexpr int8_t kRef[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    for (int i = 0; i < 16; ++i) {
        if (esmc_kvalues_iq4nl[i] != kRef[i]) return 1;
    }

    // Exact IQ4_XS lookup reconstruction test.
    esmc_block_iq4_XS_t demo{};
    demo.d = esmc_fp32_to_fp16(0.125f);
    demo.scales_h = 0x5555u; // low 2 bits = 01 -> +16 per ib; with scales_l=1 -> ls=33 -> dl=d*(33-32)=0.125
    for (int i = 0; i < 4; ++i) demo.scales_l[i] = 0x11u;
    for (int j = 0; j < 16; ++j) demo.qs[j] = uint8_t(j | ((15 - j) << 4));
    float deq[256]{};
    esmc_dequantize_row_iq4_xs(&demo, deq, 256u);
    // For ib=0: ls = (1) | ((1)<<4) = 17 -> dl = 0.125*(17-32) = -1.875.
    const float dl0 = 0.125f * float(17 - 32);
    for (int j = 0; j < 16; ++j) {
        if (std::fabs(deq[j] - dl0 * float(kRef[j])) > 1e-5f) return 2;
        if (std::fabs(deq[j + 16] - dl0 * float(kRef[15 - j])) > 1e-5f) return 3;
    }

    // 4096x4096 NEON vs Scalar parity across Q2_K, Q3_K, IQ4_XS.
    constexpr size_t kRows = 4096, kCols = 4096, kBlks = kCols / 256u;
    std::vector<esmc_block_q2_K_t> w2(kRows * kBlks);
    std::vector<esmc_block_q3_K_t> w3(kRows * kBlks);
    std::vector<esmc_block_iq4_XS_t> w4(kRows * kBlks);
    std::vector<float> x(kCols), ys(kRows), ym(kRows);
    for (size_t i = 0; i < kCols; ++i) x[i] = std::sin(float(i) * 0.029f) * 0.2f;
    const uint16_t d = esmc_fp32_to_fp16(0.015625f), dmin = esmc_fp32_to_fp16(0.0078125f);
    for (size_t r = 0; r < kRows; ++r) {
        for (size_t b = 0; b < kBlks; ++b) {
            const size_t idx = r * kBlks + b;
            w2[idx].d = d; w2[idx].dmin = dmin;
            for (size_t k = 0; k < 16; ++k) w2[idx].scales[k] = uint8_t(((idx + k) & 7u) | (((idx + k * 3u) & 7u) << 4));
            for (size_t k = 0; k < 64; ++k) w2[idx].qs[k] = uint8_t((idx * 5u + k * 13u) & 0xFFu);

            w3[idx].d = d;
            for (size_t k = 0; k < 32; ++k) w3[idx].hmask[k] = uint8_t((idx * 7u + k * 11u) & 0xFFu);
            for (size_t k = 0; k < 64; ++k) w3[idx].qs[k] = uint8_t((idx * 3u + k * 17u) & 0xFFu);
            for (size_t k = 0; k < 12; ++k) w3[idx].scales[k] = uint8_t((idx * 13u + k * 5u) & 0xFFu);

            w4[idx].d = d;
            w4[idx].scales_h = uint16_t((idx * 37u) & 0xFFFFu);
            for (size_t k = 0; k < 4; ++k) w4[idx].scales_l[k] = uint8_t((idx * 19u + k * 7u) & 0xFFu);
            for (size_t k = 0; k < 128; ++k) w4[idx].qs[k] = uint8_t((idx * 11u + k * 23u) & 0xFFu);
        }
    }

    auto max_err = [&]() {
        double e = 0.0;
        for (size_t r = 0; r < kRows; ++r) e = std::max(e, std::fabs(double(ys[r] - ym[r])));
        return e;
    };
    if (esmc_gemv_q2_k_scalar(w2.data(), x.data(), ys.data(), kRows, kCols) != ESMC_OK) return 4;
    if (esmc_gemv_q2_k_mt(w2.data(), x.data(), ym.data(), kRows, kCols) != ESMC_OK) return 5;
    const double e2 = max_err();
    if (esmc_gemv_q3_k_scalar(w3.data(), x.data(), ys.data(), kRows, kCols) != ESMC_OK) return 6;
    if (esmc_gemv_q3_k_mt(w3.data(), x.data(), ym.data(), kRows, kCols) != ESMC_OK) return 7;
    const double e3 = max_err();
    if (esmc_gemv_iq4_xs_scalar(w4.data(), x.data(), ys.data(), kRows, kCols) != ESMC_OK) return 8;
    if (esmc_gemv_iq4_xs_mt(w4.data(), x.data(), ym.data(), kRows, kCols) != ESMC_OK) return 9;
    const double e4 = max_err();

    if (e2 > 2e-4 || e3 > 2e-4 || e4 > 2e-4) {
        std::fprintf(stderr, "FAIL: iq_quants err q2=%.3e q3=%.3e iq4=%.3e\n", e2, e3, e4);
        return 10;
    }
    std::printf("  IQ-Quants 4096x4096 (84/110/136B): Q2_K=%.2e Q3_K=%.2e IQ4_XS=%.2e\n", e2, e3, e4);
    return 0;
}
