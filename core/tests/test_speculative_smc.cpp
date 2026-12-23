#include "exact_smc_speculative.h"
#include "exact_smc_engine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

inline double rng_u01(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return double(z >> 11) * (1.0 / 9007199254740992.0);
}

inline uint32_t sample_cat(const float* p, size_t v, double u) {
    double acc = 0.0;
    for (size_t i = 0; i < v; ++i) {
        acc += p[i];
        if (acc >= u) return uint32_t(i);
    }
    return uint32_t(v - 1u);
}

}

int test_speculative_smc() {
    constexpr uint32_t kDraft = 4;
    constexpr size_t kVocab = 4;
    const float logits_arr[kVocab] = {1.2f, 0.4f, -0.3f, 2.5f};
    const uint8_t vmask[kVocab] = {1, 1, 1, 0};

    float p_exact[kVocab]{};
    double log_z_exact = 0.0;
    if (esmc_log_softmax_valid(logits_arr, vmask, kVocab, p_exact, &log_z_exact) != ESMC_OK) return 1;

    const float q_aligned[kVocab] = {p_exact[0] * 0.96f, p_exact[1] * 1.05f, p_exact[2] * 1.03f, 0.0f};
    float q_norm[kVocab]{};
    float qs = q_aligned[0] + q_aligned[1] + q_aligned[2];
    for (size_t i = 0; i < kVocab; ++i) q_norm[i] = q_aligned[i] / qs;

    const float q_mismatched[kVocab] = {0.15f, 0.70f, 0.15f, 0.0f};

    std::vector<float> d_probs(kDraft * kVocab), t_logits(kDraft * kVocab);
    std::vector<uint8_t> masks(kDraft * kVocab);
    for (uint32_t j = 0; j < kDraft; ++j) {
        for (size_t v = 0; v < kVocab; ++v) {
            d_probs[j * kVocab + v] = q_mismatched[v];
            t_logits[j * kVocab + v] = logits_arr[v];
            masks[j * kVocab + v] = vmask[v];
        }
    }

    constexpr uint32_t kTrials = 12000;
    std::array<double, kVocab> counts{};
    double total_emitted = 0.0;
    uint64_t rng = 0xCAFEBABE12345678ULL;
    uint32_t d_toks[kDraft]{}, emitted[kDraft]{};

    for (uint32_t t = 0; t < kTrials; ++t) {
        for (uint32_t j = 0; j < kDraft; ++j) d_toks[j] = sample_cat(q_mismatched, kVocab, rng_u01(rng));
        esmc_spec_result_t res{};
        if (esmc_spec_verify_step(
                kDraft, kVocab, d_toks, d_probs.data(), t_logits.data(), masks.data(),
                nullptr, 0.0, &rng, emitted, &res) != ESMC_OK) return 2;
        if (res.dead_end != 0u || res.emitted_count == 0u || !std::isfinite(res.delta_log_weight)) return 3;
        const double expected_lw = double(res.emitted_count) * log_z_exact;
        if (std::fabs(res.delta_log_weight - expected_lw) > 1e-12) return 4;
        for (uint32_t i = 0; i < res.emitted_count; ++i) {
            if (emitted[i] >= kVocab || vmask[emitted[i]] == 0u) return 5;
            counts[emitted[i]] += 1.0;
        }
        total_emitted += res.emitted_count;
    }
    double tvd = 0.0;
    for (size_t v = 0; v < kVocab; ++v) tvd += std::fabs(counts[v] / total_emitted - double(p_exact[v]));
    tvd *= 0.5;
    if (tvd >= 0.015) {
        std::fprintf(stderr, "FAIL: speculative TVD=%.5f >= 0.015\n", tvd);
        return 6;
    }

    for (uint32_t j = 0; j < kDraft; ++j) {
        for (size_t v = 0; v < kVocab; ++v) d_probs[j * kVocab + v] = q_norm[v];
    }
    double sum_acc = 0.0;
    for (uint32_t t = 0; t < 2000; ++t) {
        for (uint32_t j = 0; j < kDraft; ++j) d_toks[j] = sample_cat(q_norm, kVocab, rng_u01(rng));
        esmc_spec_result_t res{};
        if (esmc_spec_verify_step(
                kDraft, kVocab, d_toks, d_probs.data(), t_logits.data(), masks.data(),
                nullptr, 0.0, &rng, emitted, &res) != ESMC_OK) return 7;
        sum_acc += res.accepted_count;
    }
    const double avg_acc = sum_acc / 2000.0;
    if (avg_acc < 2.5) {
        std::fprintf(stderr, "FAIL: avg_accepted=%.3f < 2.5\n", avg_acc);
        return 8;
    }

    uint32_t viols = 0, bad_num = 0;
    for (uint32_t t = 0; t < 1000; ++t) {
        for (uint32_t j = 0; j < kDraft; ++j) {
            d_toks[j] = uint32_t((t + j) % (kVocab + 2u));
            for (size_t v = 0; v < kVocab; ++v) {
                d_probs[j * kVocab + v] = (t % 5u == 0u) ? -1.0f : ((t % 7u == 0u) ? std::numeric_limits<float>::quiet_NaN() : 0.25f);
                t_logits[j * kVocab + v] = (t % 9u == 0u) ? std::numeric_limits<float>::infinity() : logits_arr[v];
                masks[j * kVocab + v] = (t % 11u == 0u) ? 0u : vmask[v];
            }
        }
        esmc_spec_result_t res{};
        if (esmc_spec_verify_step(
                kDraft, kVocab, d_toks, d_probs.data(), t_logits.data(), masks.data(),
                nullptr, 0.0, &rng, emitted, &res) != ESMC_OK) return 9;
        if (!std::isfinite(res.delta_log_weight) || !std::isfinite(res.final_log_psi)) ++bad_num;
        if (!res.dead_end) {
            for (uint32_t i = 0; i < res.emitted_count; ++i) {
                if (emitted[i] >= kVocab || masks[i * kVocab + emitted[i]] == 0u) ++viols;
            }
        }
    }
    if (viols != 0u || bad_num != 0u) return 10;

    std::printf("  SpecSMC(K=4) TVD=%.5f avg_accepted=%.2f adv_viol=0/1000 nan=0\n", tvd, avg_acc);
    return 0;
}
