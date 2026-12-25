#include "exact_smc_moe.h"
#include "exact_smc_arch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
std::vector<uint8_t> make_q8(size_t rows, size_t cols, uint32_t seed) {
    const size_t blocks = cols / 32u;
    std::vector<uint8_t> buf(rows * blocks * 34u, 0u);
    const uint16_t d = esmc_fp32_to_fp16(0.015625f);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < blocks; ++b) {
            uint8_t* p = buf.data() + (r * blocks + b) * 34u;
            std::memcpy(p, &d, 2);
            for (size_t i = 0; i < 32u; ++i) {
                p[2u + i] = uint8_t(int8_t(int((seed * 73u + r * 29u + b * 17u + i * 11u) % 21u) - 10));
            }
        }
    }
    return buf;
}
}

int test_moe() {
    constexpr uint32_t kDim = 64, kFfn = 128, kE = 8, kK = 2;
    std::vector<std::vector<uint8_t>> wg(kE), wu(kE), wd(kE);
    std::vector<esmc_moe_expert_t> experts(kE);
    for (uint32_t e = 0; e < kE; ++e) {
        wg[e] = make_q8(kFfn, kDim, 10u + e * 3u);
        wu[e] = make_q8(kFfn, kDim, 11u + e * 3u);
        wd[e] = make_q8(kDim, kFfn, 12u + e * 3u);
        experts[e] = {ESMC_GGML_Q8_0, wg[e].data(), wu[e].data(), wd[e].data()};
    }
    auto sg = make_q8(kFfn, kDim, 101u), su = make_q8(kFfn, kDim, 102u), sd = make_q8(kDim, kFfn, 103u);
    esmc_moe_expert_t shared{ESMC_GGML_Q8_0, sg.data(), su.data(), sd.data()};

    std::vector<float> gate_w(size_t(kE) * kDim), x(kDim), y_sp(kDim), y_dn(kDim);
    for (size_t i = 0; i < gate_w.size(); ++i) gate_w[i] = 0.05f * std::sin(float(i) * 0.21f);
    for (uint32_t i = 0; i < kDim; ++i) x[i] = 0.2f * std::cos(float(i) * 0.13f);

    esmc_moe_layer_t layer{kDim, kFfn, kE, kK, gate_w.data(), experts.data(), &shared};
    esmc_moe_stats_t st{};
    if (esmc_moe_forward(&layer, x.data(), y_sp.data(), &st) != ESMC_OK) return 1;
    if (esmc_moe_forward_dense_ref(&layer, x.data(), y_dn.data()) != ESMC_OK) return 2;

    double max_err = 0.0;
    for (uint32_t i = 0; i < kDim; ++i) max_err = std::max(max_err, std::fabs(double(y_sp[i] - y_dn[i])));
    const double red = double(st.dense_weight_bytes) / double(std::max<uint64_t>(1u, st.active_weight_bytes));
    if (max_err > 1e-4 || red < 3.5) {
        std::fprintf(stderr, "FAIL: moe err=%.3e red=%.2fx\n", max_err, red);
        return 3;
    }

    // Sliding-window attention parity test: tokens before [pos - W + 1] must have zero effect.
    constexpr uint32_t kSeq = 24, kWin = 6, kH = 4, kKvH = 2, kHd = 16, kKvD = kKvH * kHd;
    std::vector<float> q(kH * kHd), k(kSeq * kKvD), v(kSeq * kKvD), oa(kH * kHd), ob(kH * kHd);
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(float(i) * 0.3f);
    for (size_t i = 0; i < k.size(); ++i) { k[i] = std::cos(float(i) * 0.11f); v[i] = std::sin(float(i) * 0.07f); }
    if (esmc_sliding_window_attention(q.data(), k.data(), v.data(), 23u, kWin, kH, kKvH, kHd, oa.data()) != ESMC_OK) return 4;
    for (uint32_t t = 0; t < 24u - kWin; ++t) {
        for (uint32_t d = 0; d < kKvD; ++d) {
            k[size_t(t) * kKvD + d] = 999.0f;
            v[size_t(t) * kKvD + d] = -999.0f;
        }
    }
    if (esmc_sliding_window_attention(q.data(), k.data(), v.data(), 23u, kWin, kH, kKvH, kHd, ob.data()) != ESMC_OK) return 5;
    for (size_t i = 0; i < oa.size(); ++i) {
        if (std::fabs(oa[i] - ob[i]) > 1e-6f) return 6;
    }
    if (std::strcmp(esmc_arch_name(ESMC_ARCH_MIXTRAL), "mixtral") != 0 ||
        std::strcmp(esmc_arch_name(ESMC_ARCH_DEEPSEEK_MOE), "deepseek_moe") != 0) return 7;

    std::printf("  MoE(8xTop-2+shared): err=%.2e weight_reduction=%.2fx SWA(W=%u)=PASS\n", max_err, red, kWin);
    return 0;
}
