#ifndef EXACT_SMC_BENCH_PHASE5_GEMM_HPP
#define EXACT_SMC_BENCH_PHASE5_GEMM_HPP

#include "exact_smc_gemm.h"
#include "exact_smc_gguf.h"
#include "exact_smc_kquants.h"
#include "exact_smc_metal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace bench {
namespace detail {

inline void measure_gemm_16p_impl(
    double* out_metal_gbs, double* out_cpu_speedup, double* out_max_err) {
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
    *out_cpu_speedup = bat_ms > 0.0 ? (seq_ms / bat_ms) : 0.0;

    double merr = 0.0;
    for (size_t i = 0; i < y_seq.size(); ++i) merr = std::max(merr, std::fabs(double(y_seq[i] - y_cpu[i])));
    if (esmc_metal_available() != 0) {
        esmc_metal_bench_gemm(ESMC_METAL_Q4_K, w.data(), x.data(), y_gpu.data(), kN, kRows, kCols, 2u, 10u,
                              out_metal_gbs);
        for (size_t i = 0; i < y_seq.size(); ++i) merr = std::max(merr, std::fabs(double(y_seq[i] - y_gpu[i])));
    }
    *out_max_err = merr;
}

}
}

#endif
