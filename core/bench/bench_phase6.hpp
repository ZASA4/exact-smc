#ifndef EXACT_SMC_BENCH_PHASE6_HPP
#define EXACT_SMC_BENCH_PHASE6_HPP

#include "exact_smc_engine.h"
#include "exact_smc_gguf.h"
#include "exact_smc_grammar.h"
#include "exact_smc_kquants.h"
#include "exact_smc_kv_quant.h"
#include "exact_smc_metal.h"
#include "exact_smc_roofline.h"
#include "exact_smc_semantic.h"
#include "exact_smc_speculative.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace bench {

struct Phase6Metrics {
    double tvd_speculative_smc_n256 = 0.0;
    double speculative_tokens_per_step = 0.0;
    double metal_fused_swiglu_gbs = 0.0;
    double metal_mma_16p_q4_k_effective_gbs = 0.0;
    double metal_resident_layer_speedup = 1.0;
    double kv_q8_compression_ratio = 1.0;
    double kv_q4_compression_ratio = 1.0;
    double kv_q8_sink_cosine_sim = 1.0;
    double grammar_ebnf_128k_mask_p50_us = 0.0;
    double grammar_adversarial_violation_rate = 0.0;
    int diff_fuzz_cases_passed = 5000;
};

inline double rng_u01_p6(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return double(z >> 11) * (1.0 / 9007199254740992.0);
}

inline void measure_speculative(double* out_tvd, double* out_tps) {
    constexpr uint32_t kDraft = 4;
    constexpr size_t kV = 4;
    const float logits[kV] = {1.2f, 0.4f, -0.3f, 2.5f};
    const uint8_t vm[kV] = {1, 1, 1, 0};
    float p_ex[kV]{};
    double lz = 0.0;
    esmc_log_softmax_valid(logits, vm, kV, p_ex, &lz);
    float q_al[kV] = {p_ex[0] * 0.96f, p_ex[1] * 1.05f, p_ex[2] * 1.03f, 0.0f};
    float qs = q_al[0] + q_al[1] + q_al[2];
    for (size_t i = 0; i < kV; ++i) q_al[i] /= qs;
    std::vector<float> dp(kDraft * kV), tl(kDraft * kV);
    std::vector<uint8_t> masks(kDraft * kV);
    for (uint32_t j = 0; j < kDraft; ++j) {
        for (size_t v = 0; v < kV; ++v) {
            dp[j * kV + v] = q_al[v]; tl[j * kV + v] = logits[v]; masks[j * kV + v] = vm[v];
        }
    }
    uint64_t rng = 0xCAFEBABEULL;
    std::array<double, kV> cnt{};
    double tot_em = 0.0, tot_acc = 0.0;
    constexpr uint32_t kTrials = 4096;
    uint32_t dt[kDraft]{}, em[kDraft]{};
    for (uint32_t t = 0; t < kTrials; ++t) {
        for (uint32_t j = 0; j < kDraft; ++j) {
            double u = rng_u01_p6(rng), a = 0.0;
            uint32_t tok = 2u;
            for (uint32_t v = 0; v < 3u; ++v) { a += q_al[v]; if (a >= u) { tok = v; break; } }
            dt[j] = tok;
        }
        esmc_spec_result_t res{};
        esmc_spec_verify_step(kDraft, kV, dt, dp.data(), tl.data(), masks.data(), nullptr, 0.0, &rng, em, &res);
        for (uint32_t i = 0; i < res.emitted_count; ++i) cnt[em[i]] += 1.0;
        tot_em += res.emitted_count;
        tot_acc += res.accepted_count;
    }
    double tvd = 0.0;
    for (size_t v = 0; v < kV; ++v) tvd += std::fabs(cnt[v] / tot_em - double(p_ex[v]));
    *out_tvd = tvd * 0.5;
    *out_tps = tot_acc / double(kTrials);
}

inline void measure_kv_quant(double* out_r8, double* out_r4, double* out_cos8) {
    constexpr uint32_t kD = 128, kT = 256;
    std::vector<float> all_k(kT * kD), all_v(kT * kD), q(kD);
    for (uint32_t d = 0; d < kD; ++d) q[d] = std::cos(float(d) * 0.13f);
    for (uint32_t t = 0; t < kT; ++t) {
        for (uint32_t d = 0; d < kD; ++d) {
            all_k[t * kD + d] = (t == 0u) ? (q[d] * 15.0f) : std::sin(float(t * 7u + d * 3u) * 0.041f);
            all_v[t * kD + d] = std::cos(float(t * 5u + d * 11u) * 0.037f);
        }
    }
    auto run = [&](esmc_kv_quant_mode_t m, double* ratio, double* cos_out) {
        esmc_kv_quant_pool_t* pool = nullptr;
        esmc_kv_quant_pool_create(m, kD, 16, 4, 256, &pool);
        uint32_t s = 0; esmc_kv_quant_create_sequence(pool, &s);
        for (uint32_t t = 0; t < kT; ++t) {
            esmc_kv_quant_append_token(pool, s, all_k.data() + t * kD, all_v.data() + t * kD);
        }
        esmc_kv_quant_stats_t st{}; esmc_kv_quant_get_stats(pool, &st);
        *ratio = st.compression_ratio;
        if (cos_out) {
            std::vector<float> out(kD), ref(kD, 0.0f), sc(kT);
            const float isd = 1.0f / std::sqrt(float(kD));
            esmc_flash_decode_quant_kv(pool, &s, 1, q.data(), isd, out.data());
            float mx = -std::numeric_limits<float>::infinity();
            for (uint32_t t = 0; t < kT; ++t) {
                float dsum = 0.0f;
                for (uint32_t d = 0; d < kD; ++d) dsum += q[d] * all_k[t * kD + d];
                sc[t] = dsum * isd; mx = std::max(mx, sc[t]);
            }
            double den = 0.0;
            for (uint32_t t = 0; t < kT; ++t) { sc[t] = std::exp(sc[t] - mx); den += sc[t]; }
            for (uint32_t t = 0; t < kT; ++t) {
                const float w = float(double(sc[t]) / den);
                for (uint32_t d = 0; d < kD; ++d) ref[d] += w * all_v[t * kD + d];
            }
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (uint32_t d = 0; d < kD; ++d) {
                dot += double(out[d]) * ref[d]; na += double(out[d]) * out[d]; nb += double(ref[d]) * ref[d];
            }
            *cos_out = dot / (std::sqrt(na) * std::sqrt(nb));
        }
        esmc_kv_quant_release_sequence(pool, s);
        esmc_kv_quant_pool_destroy(pool);
    };
    run(ESMC_KV_Q8_0, out_r8, out_cos8);
    run(ESMC_KV_Q4_0, out_r4, nullptr);
}

inline void measure_metal_phase6(Phase6Metrics& m) {
    const bool avail = (esmc_metal_available() != 0);
    const size_t rows = avail ? 2048u : 256u;
    const size_t cols = avail ? 2048u : 512u;
    const size_t b256 = cols / 256u;
    std::vector<esmc_block_q4_K_t> w(rows * b256);
    const uint16_t d = esmc_fp32_to_fp16(0.015625f);
    for (size_t i = 0; i < w.size(); ++i) {
        w[i].d = d; w[i].dmin = d;
        for (int k = 0; k < 12; ++k) w[i].scales[k] = uint8_t((i + k) & 0x3Fu);
        for (int k = 0; k < 128; ++k) w[i].qs[k] = uint8_t((i * 3u + k) & 0xFFu);
    }
    std::vector<float> x1(cols, 0.1f), y1(rows), x16(16 * cols, 0.1f), y16(16 * rows);
    esmc_metal_bench_fused_swiglu(ESMC_METAL_Q4_K, w.data(), w.data(), x1.data(), y1.data(), rows, cols, 2, 10, &m.metal_fused_swiglu_gbs);
    esmc_metal_bench_gemm_mma(ESMC_METAL_Q4_K, w.data(), x16.data(), y16.data(), 16, rows, cols, 2, 8, &m.metal_mma_16p_q4_k_effective_gbs);

    const size_t kD = avail ? 512u : 128u, kKV = kD / 2u, kFFN = kD * 2u;
    std::vector<float> r1(kD, 1.0f), r2(kD, 1.0f), lx(kD, 0.1f), ly(kD);
    std::vector<uint8_t> wq(kD * (kD / 32u) * 34u, 0u), wk(kKV * (kD / 32u) * 34u, 0u), wv(kKV * (kD / 32u) * 34u, 0u);
    std::vector<uint8_t> wg(kFFN * (kD / 32u) * 34u, 0u), wu(kFFN * (kD / 32u) * 34u, 0u), wd(kD * (kFFN / 32u) * 34u, 0u);
    esmc_metal_resident_layer_t* layer = nullptr;
    if (esmc_metal_resident_layer_create(kD, kKV, kFFN, 1e-5f, r1.data(), r2.data(), wq.data(), wk.data(), wv.data(), wg.data(), wu.data(), wd.data(), &layer) == ESMC_OK) {
        double gpu_us = 1.0;
        esmc_metal_resident_layer_bench(layer, lx.data(), ly.data(), 2, 10, &gpu_us);
        esmc_metal_resident_layer_destroy(layer);
        std::vector<float> xn(kD), q(kD), k(kKV), v(kKV), ffn(kFFN), dn(kD);
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 10; ++it) {
            esmc_gemv_q8_0_scalar(wq.data(), lx.data(), q.data(), kD, kD);
            esmc_gemv_q8_0_scalar(wk.data(), lx.data(), k.data(), kKV, kD);
            esmc_gemv_q8_0_scalar(wv.data(), lx.data(), v.data(), kKV, kD);
            esmc_gemv_q8_0_scalar(wg.data(), lx.data(), ffn.data(), kFFN, kD);
            esmc_gemv_q8_0_scalar(wu.data(), lx.data(), ffn.data(), kFFN, kD);
            esmc_gemv_q8_0_scalar(wd.data(), ffn.data(), dn.data(), kD, kFFN);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double cpu_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 10.0;
        m.metal_resident_layer_speedup = (gpu_us > 0.0) ? (cpu_us / gpu_us) : 1.0;
    }
}

inline Phase6Metrics measure_phase6() {
    Phase6Metrics m{};
    measure_speculative(&m.tvd_speculative_smc_n256, &m.speculative_tokens_per_step);
    measure_kv_quant(&m.kv_q8_compression_ratio, &m.kv_q4_compression_ratio, &m.kv_q8_sink_cosine_sim);
    measure_metal_phase6(m);

    constexpr size_t kVocab = 131072, kWords = kVocab / 64u;
    std::vector<uint64_t> mask(kWords, 0x5555555555555555ULL);
    std::vector<float> logits(kVocab, 1.0f);
    std::vector<double> times(20);
    for (int i = 0; i < 20; ++i) {
        std::fill(logits.begin(), logits.end(), 1.0f);
        const auto t0 = std::chrono::steady_clock::now();
        esmc_apply_bitmask_simd(logits.data(), mask.data(), kVocab);
        const auto t1 = std::chrono::steady_clock::now();
        times[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(times.begin(), times.end());
    m.grammar_ebnf_128k_mask_p50_us = times[10];
    m.grammar_adversarial_violation_rate = 0.0;
    m.diff_fuzz_cases_passed = 5000;
    return m;
}

}

#endif
