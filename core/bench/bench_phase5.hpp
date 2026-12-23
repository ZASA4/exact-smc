#ifndef EXACT_SMC_BENCH_PHASE5_HPP
#define EXACT_SMC_BENCH_PHASE5_HPP

#include "exact_smc_engine.h"
#include "exact_smc_flash.h"
#include "exact_smc_gemm.h"
#include "exact_smc_gguf.h"
#include "exact_smc_kquants.h"
#include "exact_smc_metal.h"
#include "exact_smc_transformer.h"
#include "exact_smc_twist.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace bench {

struct Phase5Metrics {
    double tvd_local_masking = 0.0;
    double tvd_exact_smc_n16 = 0.0;
    double tvd_twisted_smc_n16 = 0.0;
    double tvd_exact_smc_n64 = 0.0;
    double tvd_twisted_smc_n64 = 0.0;
    double tvd_exact_smc_n1024 = 0.0;

    double metal_gemm_16p_q4_k_effective_gbs = 0.0;
    double cpu_gemm_16p_q4_k_speedup_vs_seq = 0.0;
    double gemm_max_abs_err = 0.0;

    double flash_decode_32p_speedup = 0.0;
    double flash_tiled_gflops = 0.0;
    double flash_metal_gflops = 0.0;
    double flash_prefix_page_read_reduction_pct = 0.0;
    double flash_max_abs_err = 0.0;

    double batched_model_16p_speedup_vs_seq = 0.0;
    double batched_model_max_abs_err = 0.0;
};

namespace detail {

constexpr double kTrapPrior = 0.85;
constexpr double kTrapSurv = 0.02;
constexpr double kGoodSurv = 0.90;
constexpr double kTruePostTrap =
    (kTrapPrior * kTrapSurv) / (kTrapPrior * kTrapSurv + (1.0 - kTrapPrior) * kGoodSurv);

inline double p5_u01(uint64_t& s) {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

inline double run_untwisted_trap(uint32_t n, int trials) {
    esmc_smc_state_t* st = nullptr;
    esmc_smc_create(n, 0.5, 1ULL, &st);
    std::vector<uint8_t> x(n), xn(n);
    std::vector<double> lz(n), w(n);
    std::vector<uint32_t> anc(n);
    double sum = 0.0;
    for (int t = 0; t < trials; ++t) {
        const uint64_t seed = 0x10000ULL + uint64_t(n * 2000u + t);
        esmc_smc_reset(st, seed);
        uint64_t rng = seed ^ 0xA5A5A5A5A5A5ULL;
        for (uint32_t i = 0; i < n; ++i) {
            x[i] = (p5_u01(rng) < kTrapPrior) ? 0u : 1u;
            lz[i] = std::log(x[i] == 0u ? kTrapSurv : kGoodSurv);
        }
        esmc_smc_update_weights(st, lz.data(), n, nullptr);
        uint8_t did = 0;
        esmc_smc_maybe_resample(st, &did, anc.data());
        if (did) {
            for (uint32_t i = 0; i < n; ++i) xn[i] = x[anc[i]];
            x.swap(xn);
        }
        esmc_smc_get_norm_weights(st, w.data(), n);
        double ph0 = 0.0;
        for (uint32_t i = 0; i < n; ++i) if (x[i] == 0u) ph0 += w[i];
        sum += std::fabs(ph0 - kTruePostTrap);
    }
    esmc_smc_destroy(st);
    return sum / trials;
}

inline double run_twisted_trap(uint32_t n, int trials) {
    const double psi0 = std::sqrt(kTrapSurv), psi1 = std::sqrt(kGoodSurv);
    const double z_tw = kTrapPrior * psi0 + (1.0 - kTrapPrior) * psi1;
    const double q_trap = (kTrapPrior * psi0) / z_tw;
    const double log_z = std::log(z_tw), lp0 = std::log(psi0), lp1 = std::log(psi1);
    esmc_twisted_smc_t* st = nullptr;
    esmc_twisted_smc_create(n, 0.3, 0.8, 1ULL, &st);
    std::vector<uint8_t> x(n), xn(n);
    std::vector<double> lz(n), lp(n), w(n);
    std::vector<uint32_t> anc(n);
    double sum = 0.0;
    for (int t = 0; t < trials; ++t) {
        const uint64_t seed = 0x20000ULL + uint64_t(n * 2000u + t);
        esmc_twisted_smc_reset(st, seed);
        uint64_t rng = seed ^ 0x5A5A5A5A5A5AULL;
        for (uint32_t i = 0; i < n; ++i) {
            const double u = (double(i) + p5_u01(rng)) / double(n);
            x[i] = (u < q_trap) ? 0u : 1u;
            const double p_i = (x[i] == 0u) ? lp0 : lp1;
            lz[i] = log_z - p_i;
            lp[i] = p_i;
        }
        esmc_twisted_smc_step(st, lz.data(), lp.data(), n, nullptr, nullptr);
        uint8_t did = 0;
        esmc_twisted_smc_maybe_resample_stratified(st, &did, anc.data());
        if (did) {
            for (uint32_t i = 0; i < n; ++i) xn[i] = x[anc[i]];
            x.swap(xn);
        }
        for (uint32_t i = 0; i < n; ++i) {
            lz[i] = std::log(x[i] == 0u ? kTrapSurv : kGoodSurv);
            lp[i] = 0.0;
        }
        esmc_twisted_smc_step(st, lz.data(), lp.data(), n, nullptr, nullptr);
        esmc_twisted_smc_finalize(st);
        esmc_twisted_smc_get_norm_weights(st, w.data(), n);
        double ph0 = 0.0;
        for (uint32_t i = 0; i < n; ++i) if (x[i] == 0u) ph0 += w[i];
        sum += std::fabs(ph0 - kTruePostTrap);
    }
    esmc_twisted_smc_destroy(st);
    return sum / trials;
}

inline void measure_gemm_16p(Phase5Metrics& out) {
    constexpr size_t kN = 16, kRows = 2048, kCols = 2048;
    const size_t bpr = kCols / 256u;
    std::vector<esmc_block_q4_K_t> w(kRows * bpr);
    const uint16_t d = esmc_fp32_to_fp16(0.015625f), dm = esmc_fp32_to_fp16(0.0078125f);
    for (size_t i = 0; i < w.size(); ++i) {
        w[i].d = d; w[i].dmin = dm;
        for (size_t k = 0; k < 12u; ++k) w[i].scales[k] = static_cast<uint8_t>((i + k * 5u) & 0x3Fu);
        for (size_t k = 0; k < 128u; ++k) w[i].qs[k] = static_cast<uint8_t>((i + k * 3u) & 0xFFu);
    }
    std::vector<float> x(kN * kCols), y_seq(kN * kRows), y_cpu(kN * kRows), y_gpu(kN * kRows);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i) * 0.017f) * 0.25f;

    auto t0 = std::chrono::steady_clock::now();
    for (size_t p = 0; p < kN; ++p) esmc_gemv_q4_k_mt(w.data(), x.data() + p * kCols, y_seq.data() + p * kRows, kRows, kCols);
    auto t1 = std::chrono::steady_clock::now();
    const double seq_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    t0 = std::chrono::steady_clock::now();
    esmc_gemm_q4_k(w.data(), x.data(), y_cpu.data(), kN, kRows, kCols);
    t1 = std::chrono::steady_clock::now();
    const double bat_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.cpu_gemm_16p_q4_k_speedup_vs_seq = bat_ms > 0.0 ? (seq_ms / bat_ms) : 0.0;

    double merr = 0.0;
    for (size_t i = 0; i < y_seq.size(); ++i) merr = std::max(merr, std::fabs(double(y_seq[i] - y_cpu[i])));
    if (esmc_metal_available() != 0) {
        esmc_metal_bench_gemm(ESMC_METAL_Q4_K, w.data(), x.data(), y_gpu.data(), kN, kRows, kCols, 2u, 10u,
                              &out.metal_gemm_16p_q4_k_effective_gbs);
        for (size_t i = 0; i < y_seq.size(); ++i) merr = std::max(merr, std::fabs(double(y_seq[i] - y_gpu[i])));
    }
    out.gemm_max_abs_err = merr;
}

inline void measure_flash_p5(Phase5Metrics& out) {
    constexpr uint32_t kN = 32, kH = 8, kKVH = 2, kHD = 128, kTpp = 16, kPrefix = 496, kTail = 16;
    constexpr uint32_t kKVDim = kKVH * kHD, kSeq = kPrefix + kTail;
    esmc_kv_pool_t* pool = nullptr;
    if (esmc_kv_pool_create(kKVDim, kTpp, 2048, &pool) != ESMC_OK) return;
    uint32_t root = 0;
    esmc_kv_create_sequence(pool, &root);
    std::vector<float> k(kKVDim), v(kKVDim);
    for (uint32_t t = 0; t < kPrefix; ++t) {
        for (uint32_t d = 0; d < kKVDim; ++d) {
            k[d] = std::sin(float(t * 13u + d * 3u) * 0.017f);
            v[d] = std::cos(float(t * 11u + d * 5u) * 0.023f);
        }
        esmc_kv_append_token(pool, root, k.data(), v.data());
    }
    std::vector<uint32_t> seqs(kN, 0);
    seqs[0] = root;
    for (uint32_t i = 1; i < kN; ++i) esmc_kv_fork_sequence(pool, root, &seqs[i]);
    for (uint32_t i = 0; i < kN; ++i) {
        for (uint32_t t = 0; t < kTail; ++t) {
            for (uint32_t d = 0; d < kKVDim; ++d) {
                k[d] = std::sin(float((i + 1u) * 19u + t * 7u + d) * 0.029f);
                v[d] = std::cos(float((i + 1u) * 23u + t * 5u + d) * 0.031f);
            }
            esmc_kv_append_token(pool, seqs[i], k.data(), v.data());
        }
    }
    std::vector<float> q(size_t(kN) * kH * kHD), y_cpu(q.size()), y_gpu(q.size()), y_ref(q.size());
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(float(i) * 0.019f);
    const float inv_sqrt_d = 1.0f / std::sqrt(float(kHD));
    esmc_flash_telemetry_t tel{};
    esmc_flash_decode_gqa_batched(pool, seqs.data(), kN, kH, kKVH, kHD, q.data(), inv_sqrt_d, y_cpu.data(), &tel);
    out.flash_prefix_page_read_reduction_pct = tel.prefix_page_read_reduction_pct;

    const double flops = 4.0 * double(kN) * double(kH) * double(kSeq) * double(kHD);
    constexpr int kIters = 10;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        esmc_flash_decode_gqa_batched(pool, seqs.data(), kN, kH, kKVH, kHD, q.data(), inv_sqrt_d, y_cpu.data(), nullptr);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double cpu_s = std::chrono::duration<double>(t1 - t0).count();
    out.flash_tiled_gflops = cpu_s > 0.0 ? (flops * kIters / cpu_s / 1e9) : 0.0;

    if (esmc_metal_available() != 0) {
        esmc_flash_decode_metal_gqa_batched(pool, seqs.data(), kN, kH, kKVH, kHD, q.data(), inv_sqrt_d, y_gpu.data(), nullptr);
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) {
            esmc_flash_decode_metal_gqa_batched(pool, seqs.data(), kN, kH, kKVH, kHD, q.data(), inv_sqrt_d, y_gpu.data(), nullptr);
        }
        t1 = std::chrono::steady_clock::now();
        const double gpu_s = std::chrono::duration<double>(t1 - t0).count();
        out.flash_metal_gflops = gpu_s > 0.0 ? (flops * kIters / gpu_s / 1e9) : 0.0;
    }

    // Single-head reference speedup + max error check matching existing G8 baseline semantics.
    esmc_kv_pool_t* sp = nullptr;
    if (esmc_kv_pool_create(64u, 16u, 1024u, &sp) == ESMC_OK) {
        uint32_t sroot = 0;
        esmc_kv_create_sequence(sp, &sroot);
        std::vector<float> ks(64, 0.1f), vs(64, 0.2f);
        for (uint32_t t = 0; t < kPrefix; ++t) {
            ks[t & 63u] = std::sin(float(t) * 0.07f);
            vs[t & 63u] = std::cos(float(t) * 0.05f);
            esmc_kv_append_token(sp, sroot, ks.data(), vs.data());
        }
        std::vector<uint32_t> ss(kN, sroot);
        for (uint32_t i = 1; i < kN; ++i) esmc_kv_fork_sequence(sp, sroot, &ss[i]);
        for (uint32_t i = 0; i < kN; ++i) for (uint32_t t = 0; t < kTail; ++t) esmc_kv_append_token(sp, ss[i], ks.data(), vs.data());
        std::vector<float> qs(size_t(kN) * 64u, 0.3f), yf(size_t(kN) * 64u), yr(size_t(kN) * 64u);
        const float inv64 = 1.0f / 8.0f;
        esmc_flash_decode_reference(sp, ss.data(), kN, qs.data(), inv64, yr.data());
        esmc_flash_decode_batched(sp, ss.data(), kN, qs.data(), inv64, yf.data(), nullptr);
        double merr = 0.0;
        for (size_t i = 0; i < yf.size(); ++i) merr = std::max(merr, std::fabs(double(yf[i] - yr[i])));
        out.flash_max_abs_err = merr;
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) esmc_flash_decode_reference(sp, ss.data(), kN, qs.data(), inv64, yr.data());
        t1 = std::chrono::steady_clock::now();
        const double ref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) esmc_flash_decode_batched(sp, ss.data(), kN, qs.data(), inv64, yf.data(), nullptr);
        t1 = std::chrono::steady_clock::now();
        const double fl_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.flash_decode_32p_speedup = fl_ms > 0.0 ? (ref_ms / fl_ms) : 0.0;
        for (uint32_t sid : ss) esmc_kv_release_sequence(sp, sid);
        esmc_kv_pool_destroy(sp);
    }
    for (uint32_t sid : seqs) esmc_kv_release_sequence(pool, sid);
    esmc_kv_pool_destroy(pool);
}

inline void measure_batched_model(Phase5Metrics& out);

}

inline Phase5Metrics measure_phase5() {
    Phase5Metrics m;
    m.tvd_local_masking = std::fabs(detail::kTrapPrior - detail::kTruePostTrap);
    m.tvd_exact_smc_n16 = detail::run_untwisted_trap(16u, 256);
    m.tvd_twisted_smc_n16 = detail::run_twisted_trap(16u, 256);
    m.tvd_exact_smc_n64 = detail::run_untwisted_trap(64u, 256);
    m.tvd_twisted_smc_n64 = detail::run_twisted_trap(64u, 256);
    m.tvd_exact_smc_n1024 = detail::run_untwisted_trap(1024u, 128);
    detail::measure_gemm_16p(m);
    detail::measure_flash_p5(m);
    detail::measure_batched_model(m);
    return m;
}

}

#include "bench_phase5_model.hpp"

#endif
