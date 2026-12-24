#include "exact_smc_ternary.h"
#include "exact_smc_gguf.h"
#include "exact_smc_metal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int test_ternary() {
    // 1. Exact bit-for-bit pack/unpack round-trip across {-1, 0, +1}.
    int8_t trits[256], out2[256], out1[256];
    for (int i = 0; i < 256; ++i) trits[i] = int8_t((i % 3) - 1);
    const uint16_t d = esmc_fp32_to_fp16(0.03125f);
    esmc_block_tq2_0_t b2{};
    esmc_block_tq1_0_t b1{};
    if (esmc_pack_tq2_0(trits, d, &b2) != ESMC_OK) return 1;
    if (esmc_pack_tq1_0(trits, d, &b1) != ESMC_OK) return 2;
    esmc_unpack_tq2_0(&b2, out2);
    esmc_unpack_tq1_0(&b1, out1);
    for (int i = 0; i < 256; ++i) {
        if (out2[i] != trits[i] || out1[i] != trits[i]) {
            std::fprintf(stderr, "FAIL: ternary round-trip mismatch at %d\n", i);
            return 3;
        }
    }
    const double comp_tq1 = double(256u * sizeof(float)) / double(sizeof(esmc_block_tq1_0_t));
    if (comp_tq1 < 15.0) return 4;

    // 2. Parity across NEON LUT vs Scalar vs Metal GPU.
    constexpr size_t kRows = 256, kCols = 1024, kBlks = kCols / 256u;
    std::vector<esmc_block_tq2_0_t> w2(kRows * kBlks);
    std::vector<esmc_block_tq1_0_t> w1(kRows * kBlks);
    for (size_t r = 0; r < kRows; ++r) {
        for (size_t b = 0; b < kBlks; ++b) {
            for (int i = 0; i < 256; ++i) {
                trits[i] = int8_t(int((r * 13u + b * 7u + size_t(i) * 5u) % 3u) - 1);
            }
            const uint16_t ds = esmc_fp32_to_fp16(0.015625f + float((r + b) & 3u) * 0.0078125f);
            esmc_pack_tq2_0(trits, ds, &w2[r * kBlks + b]);
            esmc_pack_tq1_0(trits, ds, &w1[r * kBlks + b]);
        }
    }
    std::vector<float> x(kCols), y2_s(kRows), y2_l(kRows), y2_m(kRows), y1_s(kRows), y1_l(kRows), y1_m(kRows);
    for (size_t i = 0; i < kCols; ++i) x[i] = std::sin(float(i) * 0.07f) * 0.4f;

    if (esmc_gemv_tq2_0_scalar(w2.data(), x.data(), y2_s.data(), kRows, kCols) != ESMC_OK) return 5;
    if (esmc_gemv_tq2_0_lut_mt(w2.data(), x.data(), y2_l.data(), kRows, kCols) != ESMC_OK) return 6;
    if (esmc_metal_gemv_tq2_0(w2.data(), x.data(), y2_m.data(), kRows, kCols) != ESMC_OK) return 7;
    if (esmc_gemv_tq1_0_scalar(w1.data(), x.data(), y1_s.data(), kRows, kCols) != ESMC_OK) return 8;
    if (esmc_gemv_tq1_0_lut_mt(w1.data(), x.data(), y1_l.data(), kRows, kCols) != ESMC_OK) return 9;
    if (esmc_metal_gemv_tq1_0(w1.data(), x.data(), y1_m.data(), kRows, kCols) != ESMC_OK) return 10;

    auto max_err = [](const std::vector<float>& a, const std::vector<float>& b) {
        double e = 0.0;
        for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::fabs(double(a[i] - b[i])));
        return e;
    };
    const double e2l = max_err(y2_s, y2_l), e2m = max_err(y2_s, y2_m);
    const double e1l = max_err(y1_s, y1_l), e1m = max_err(y1_s, y1_m);
    if (e2l > 2e-4 || e1l > 2e-4 || e2m > 5e-4 || e1m > 5e-4) {
        std::fprintf(stderr, "FAIL: ternary err tq2(lut=%.3e metal=%.3e) tq1(lut=%.3e metal=%.3e)\n",
                     e2l, e2m, e1l, e1m);
        return 11;
    }
    std::printf("  BitNet TQ1_0(%.2fx, lut=%.1e metal=%.1e) TQ2_0(lut=%.1e metal=%.1e)\n",
                comp_tq1, e1l, e1m, e2l, e2m);
    return 0;
}
