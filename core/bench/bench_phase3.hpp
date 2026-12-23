#ifndef EXACT_SMC_BENCH_PHASE3_HPP
#define EXACT_SMC_BENCH_PHASE3_HPP

#include "exact_smc_gguf.h"
#include "exact_smc_kquants.h"
#include "exact_smc_metal.h"
#include "exact_smc_pcec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace bench {

struct Phase3Metrics {
    double cpu_mt_q8_0_gbs = 0.0;
    double cpu_mt_q4_0_gbs = 0.0;
    double cpu_mt_q4_k_gbs = 0.0;
    double cpu_mt_q6_k_gbs = 0.0;
    double kquant_max_abs_err = 0.0;
    bool metal_available = false;
    std::string metal_device = "none";
    double metal_q8_0_gbs = 0.0;
    double metal_q4_0_gbs = 0.0;
    double metal_q4_k_gbs = 0.0;
    double metal_q6_k_gbs = 0.0;
    double metal_cpu_max_abs_err = 0.0;
    double pcec_verify_latency_us = 0.0;
    double pcec_tamper_detection_rate = 0.0;
};

inline Phase3Metrics measure_phase3() {
    Phase3Metrics m;
    constexpr size_t kRows = 4096, kCols = 4096;
    const size_t b32 = kCols / 32u;
    const size_t b256 = kCols / 256u;

    std::vector<uint8_t> q8(kRows * b32 * 34u);
    std::vector<uint8_t> q4(kRows * b32 * 18u);
    std::vector<esmc_block_q4_K_t> q4k(kRows * b256);
    std::vector<esmc_block_q6_K_t> q6k(kRows * b256);
    std::vector<float> x(kCols), y_mt(kRows), y_ref(kRows), y_gpu(kRows);
    for (size_t i = 0; i < kCols; ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.25f;
    }
    const uint16_t d = esmc_fp32_to_fp16(0.015625f);
    const uint16_t dmin = esmc_fp32_to_fp16(0.0078125f);
    for (size_t r = 0; r < kRows; ++r) {
        for (size_t b = 0; b < b32; ++b) {
            uint8_t* p8 = q8.data() + (r * b32 + b) * 34u;
            std::memcpy(p8, &d, 2);
            for (size_t j = 0; j < 32u; ++j) p8[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((r + b + j) % 17u) - 8));
            uint8_t* p4 = q4.data() + (r * b32 + b) * 18u;
            std::memcpy(p4, &d, 2);
            for (size_t j = 0; j < 16u; ++j) p4[2 + j] = static_cast<uint8_t>((((r + j) & 0x0Fu) << 4) | ((b + j) & 0x0Fu));
        }
        for (size_t b = 0; b < b256; ++b) {
            const size_t idx = r * b256 + b;
            q4k[idx].d = d;
            q4k[idx].dmin = dmin;
            for (size_t k = 0; k < 12u; ++k) q4k[idx].scales[k] = static_cast<uint8_t>((idx + k * 5u) & 0x3Fu);
            for (size_t k = 0; k < 128u; ++k) q4k[idx].qs[k] = static_cast<uint8_t>((idx + k * 3u) & 0xFFu);
            q6k[idx].d = d;
            for (size_t k = 0; k < 128u; ++k) q6k[idx].ql[k] = static_cast<uint8_t>((idx + k * 7u) & 0xFFu);
            for (size_t k = 0; k < 64u; ++k) q6k[idx].qh[k] = static_cast<uint8_t>((idx + k * 11u) & 0xFFu);
            for (size_t k = 0; k < 16u; ++k) q6k[idx].scales[k] = static_cast<int8_t>(static_cast<int>((idx + k) % 15u) - 7);
        }
    }

    constexpr int kIters = 10;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) esmc_gemv_q8_0_mt(q8.data(), x.data(), y_mt.data(), kRows, kCols);
    auto t1 = std::chrono::steady_clock::now();
    m.cpu_mt_q8_0_gbs = (static_cast<double>(q8.size()) * kIters) / std::chrono::duration<double>(t1 - t0).count() / 1e9;

    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) esmc_gemv_q4_0_mt(q4.data(), x.data(), y_mt.data(), kRows, kCols);
    t1 = std::chrono::steady_clock::now();
    m.cpu_mt_q4_0_gbs = (static_cast<double>(q4.size()) * kIters) / std::chrono::duration<double>(t1 - t0).count() / 1e9;

    constexpr size_t kErrRows = 256;
    esmc_gemv_q4_k_scalar(q4k.data(), x.data(), y_ref.data(), kErrRows, kCols);
    esmc_gemv_q4_k_mt(q4k.data(), x.data(), y_mt.data(), kErrRows, kCols);
    double kerr = 0.0;
    for (size_t r = 0; r < kErrRows; ++r) kerr = std::max(kerr, std::fabs(static_cast<double>(y_ref[r] - y_mt[r])));
    esmc_gemv_q6_k_scalar(q6k.data(), x.data(), y_ref.data(), kErrRows, kCols);
    esmc_gemv_q6_k_mt(q6k.data(), x.data(), y_mt.data(), kErrRows, kCols);
    for (size_t r = 0; r < kErrRows; ++r) kerr = std::max(kerr, std::fabs(static_cast<double>(y_ref[r] - y_mt[r])));
    m.kquant_max_abs_err = kerr;

    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) esmc_gemv_q4_k_mt(q4k.data(), x.data(), y_mt.data(), kRows, kCols);
    t1 = std::chrono::steady_clock::now();
    const double q4k_bytes = static_cast<double>(q4k.size() * sizeof(esmc_block_q4_K_t));
    m.cpu_mt_q4_k_gbs = (q4k_bytes * kIters) / std::chrono::duration<double>(t1 - t0).count() / 1e9;

    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) esmc_gemv_q6_k_mt(q6k.data(), x.data(), y_mt.data(), kRows, kCols);
    t1 = std::chrono::steady_clock::now();
    const double q6k_bytes = static_cast<double>(q6k.size() * sizeof(esmc_block_q6_K_t));
    m.cpu_mt_q6_k_gbs = (q6k_bytes * kIters) / std::chrono::duration<double>(t1 - t0).count() / 1e9;

    m.metal_available = (esmc_metal_available() != 0);
    char dname[128]{};
    if (esmc_metal_device_name(dname, sizeof(dname)) == ESMC_OK) {
        m.metal_device = dname;
    }
    if (m.metal_available) {
        double merr = 0.0;
        esmc_gemv_q8_0_mt(q8.data(), x.data(), y_mt.data(), kRows, kCols);
        esmc_metal_bench_gemv(ESMC_METAL_Q8_0, q8.data(), x.data(), y_gpu.data(), kRows, kCols, 4u, 20u, &m.metal_q8_0_gbs);
        for (size_t r = 0; r < kRows; ++r) merr = std::max(merr, std::fabs(static_cast<double>(y_mt[r] - y_gpu[r])));

        esmc_gemv_q4_0_mt(q4.data(), x.data(), y_mt.data(), kRows, kCols);
        esmc_metal_bench_gemv(ESMC_METAL_Q4_0, q4.data(), x.data(), y_gpu.data(), kRows, kCols, 4u, 20u, &m.metal_q4_0_gbs);
        for (size_t r = 0; r < kRows; ++r) merr = std::max(merr, std::fabs(static_cast<double>(y_mt[r] - y_gpu[r])));

        esmc_gemv_q4_k_mt(q4k.data(), x.data(), y_mt.data(), kRows, kCols);
        esmc_metal_bench_gemv(ESMC_METAL_Q4_K, q4k.data(), x.data(), y_gpu.data(), kRows, kCols, 4u, 20u, &m.metal_q4_k_gbs);
        for (size_t r = 0; r < kRows; ++r) merr = std::max(merr, std::fabs(static_cast<double>(y_mt[r] - y_gpu[r])));

        esmc_gemv_q6_k_mt(q6k.data(), x.data(), y_mt.data(), kRows, kCols);
        esmc_metal_bench_gemv(ESMC_METAL_Q6_K, q6k.data(), x.data(), y_gpu.data(), kRows, kCols, 4u, 20u, &m.metal_q6_k_gbs);
        for (size_t r = 0; r < kRows; ++r) merr = std::max(merr, std::fabs(static_cast<double>(y_mt[r] - y_gpu[r])));
        m.metal_cpu_max_abs_err = merr;
    }

    uint8_t leaves[6][32];
    for (int i = 0; i < 6; ++i) {
        const uint8_t b = static_cast<uint8_t>(i + 1);
        esmc_sha256(&b, 1, leaves[i]);
    }
    const uint8_t key[] = "bench-pcec-key";
    esmc_pcec_t cert{};
    esmc_pcec_build(leaves, key, sizeof(key) - 1u, &cert);
    constexpr int kVerifyIters = 500;
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kVerifyIters; ++i) esmc_pcec_verify(&cert, key, sizeof(key) - 1u);
    t1 = std::chrono::steady_clock::now();
    m.pcec_verify_latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kVerifyIters;

    uint8_t raw[sizeof(esmc_pcec_t)];
    std::memcpy(raw, &cert, sizeof(cert));
    int detected = 0;
    for (size_t i = 0; i < 256u; ++i) {
        const size_t bi = (i * 17u) % sizeof(cert);
        const uint8_t bit = static_cast<uint8_t>(1u << (i & 7u));
        raw[bi] ^= bit;
        esmc_pcec_t bad{};
        std::memcpy(&bad, raw, sizeof(cert));
        if (esmc_pcec_verify(&bad, key, sizeof(key) - 1u) == 0) ++detected;
        raw[bi] ^= bit;
    }
    m.pcec_tamper_detection_rate = static_cast<double>(detected) / 256.0;
    return m;
}

}

#endif
