#include "exact_smc_gemm.h"
#include "exact_smc_gguf.h"
#include "exact_smc_kquants.h"
#include "exact_smc_metal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

double max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(static_cast<double>(a[i] - b[i])));
    }
    return m;
}

}

int test_gemm_batch() {
    constexpr size_t kRows = 128;
    constexpr size_t kCols = 512;
    const size_t b32 = kCols / 32u;
    const size_t b256 = kCols / 256u;
    const size_t batches[] = {1u, 4u, 8u, 16u, 32u};

    std::vector<uint8_t> q8(kRows * b32 * 34u);
    std::vector<uint8_t> q4(kRows * b32 * 18u);
    std::vector<esmc_block_q4_K_t> q4k(kRows * b256);
    std::vector<esmc_block_q6_K_t> q6k(kRows * b256);

    const uint16_t d = esmc_fp32_to_fp16(0.015625f);
    const uint16_t dmin = esmc_fp32_to_fp16(0.0078125f);
    for (size_t r = 0; r < kRows; ++r) {
        for (size_t b = 0; b < b32; ++b) {
            uint8_t* p8 = q8.data() + (r * b32 + b) * 34u;
            std::memcpy(p8, &d, 2);
            for (size_t j = 0; j < 32u; ++j) {
                p8[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((r * 3u + b * 5u + j) % 19u) - 9));
            }
            uint8_t* p4 = q4.data() + (r * b32 + b) * 18u;
            std::memcpy(p4, &d, 2);
            for (size_t j = 0; j < 16u; ++j) {
                p4[2 + j] = static_cast<uint8_t>((((r + j * 3u) & 0x0Fu) << 4) | ((b + j * 5u) & 0x0Fu));
            }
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

    const bool has_metal = (esmc_metal_available() != 0);
    double worst_cpu = 0.0;
    double worst_metal = 0.0;

    for (size_t n : batches) {
        std::vector<float> x(n * kCols);
        for (size_t p = 0; p < n; ++p) {
            for (size_t c = 0; c < kCols; ++c) {
                x[p * kCols + c] = std::sin(static_cast<float>(p * 31u + c * 7u) * 0.021f) * 0.25f;
            }
        }
        std::vector<float> ref(n * kRows), cpu(n * kRows), gpu(n * kRows);

        for (size_t p = 0; p < n; ++p) {
            if (esmc_gemv_q8_0_mt(q8.data(), x.data() + p * kCols, ref.data() + p * kRows, kRows, kCols) != ESMC_OK) return 1;
        }
        if (esmc_gemm_q8_0(q8.data(), x.data(), cpu.data(), n, kRows, kCols) != ESMC_OK) return 2;
        double err = max_diff(ref, cpu);
        worst_cpu = std::max(worst_cpu, err);
        if (err > 2e-4) {
            std::fprintf(stderr, "FAIL: CPU GEMM Q8_0 N=%zu err=%.3e\n", n, err);
            return 3;
        }
        if (esmc_metal_gemm_q8_0(q8.data(), x.data(), gpu.data(), n, kRows, kCols) != ESMC_OK) return 4;
        double merr = max_diff(ref, gpu);
        worst_metal = std::max(worst_metal, merr);
        if (merr > (has_metal ? 5e-4 : 2e-4)) {
            std::fprintf(stderr, "FAIL: Metal GEMM Q8_0 N=%zu err=%.3e\n", n, merr);
            return 5;
        }
        if (n >= 8u) {
            if (esmc_metal_gemm_mma_q8_0(q8.data(), x.data(), gpu.data(), n, kRows, kCols) != ESMC_OK) return 5;
            double mma_err = max_diff(ref, gpu);
            worst_metal = std::max(worst_metal, mma_err);
            if (mma_err > 5e-4) {
                std::fprintf(stderr, "FAIL: MMA GEMM Q8_0 N=%zu err=%.3e\n", n, mma_err);
                return 5;
            }
        }

        for (size_t p = 0; p < n; ++p) {
            if (esmc_gemv_q4_0_mt(q4.data(), x.data() + p * kCols, ref.data() + p * kRows, kRows, kCols) != ESMC_OK) return 6;
        }
        if (esmc_gemm_q4_0(q4.data(), x.data(), cpu.data(), n, kRows, kCols) != ESMC_OK) return 7;
        err = max_diff(ref, cpu);
        worst_cpu = std::max(worst_cpu, err);
        if (err > 2e-4) {
            std::fprintf(stderr, "FAIL: CPU GEMM Q4_0 N=%zu err=%.3e\n", n, err);
            return 8;
        }
        if (esmc_metal_gemm_q4_0(q4.data(), x.data(), gpu.data(), n, kRows, kCols) != ESMC_OK) return 9;
        merr = max_diff(ref, gpu);
        worst_metal = std::max(worst_metal, merr);
        if (merr > (has_metal ? 5e-4 : 2e-4)) {
            std::fprintf(stderr, "FAIL: Metal GEMM Q4_0 N=%zu err=%.3e\n", n, merr);
            return 10;
        }
        if (n >= 8u) {
            if (esmc_metal_gemm_mma_q4_0(q4.data(), x.data(), gpu.data(), n, kRows, kCols) != ESMC_OK) return 10;
            double mma_err = max_diff(ref, gpu);
            worst_metal = std::max(worst_metal, mma_err);
            if (mma_err > 5e-4) {
                std::fprintf(stderr, "FAIL: MMA GEMM Q4_0 N=%zu err=%.3e\n", n, mma_err);
                return 10;
            }
        }

        for (size_t p = 0; p < n; ++p) {
            if (esmc_gemv_q4_k_mt(q4k.data(), x.data() + p * kCols, ref.data() + p * kRows, kRows, kCols) != ESMC_OK) return 11;
        }
        if (esmc_gemm_q4_k(q4k.data(), x.data(), cpu.data(), n, kRows, kCols) != ESMC_OK) return 12;
        err = max_diff(ref, cpu);
        worst_cpu = std::max(worst_cpu, err);
        if (err > 2e-4) {
            std::fprintf(stderr, "FAIL: CPU GEMM Q4_K N=%zu err=%.3e\n", n, err);
            return 13;
        }
        if (esmc_metal_gemm_q4_k(q4k.data(), x.data(), gpu.data(), n, kRows, kCols) != ESMC_OK) return 14;
        merr = max_diff(ref, gpu);
        worst_metal = std::max(worst_metal, merr);
        if (merr > (has_metal ? 5e-4 : 2e-4)) {
            std::fprintf(stderr, "FAIL: Metal GEMM Q4_K N=%zu err=%.3e\n", n, merr);
            return 15;
        }
        if (n >= 8u) {
            if (esmc_metal_gemm_mma_q4_k(q4k.data(), x.data(), gpu.data(), n, kRows, kCols) != ESMC_OK) return 15;
            double mma_err = max_diff(ref, gpu);
            worst_metal = std::max(worst_metal, mma_err);
            if (mma_err > 5e-4) {
                std::fprintf(stderr, "FAIL: MMA GEMM Q4_K N=%zu err=%.3e\n", n, mma_err);
                return 15;
            }
        }

        for (size_t p = 0; p < n; ++p) {
            if (esmc_gemv_q6_k_mt(q6k.data(), x.data() + p * kCols, ref.data() + p * kRows, kRows, kCols) != ESMC_OK) return 16;
        }
        if (esmc_gemm_q6_k(q6k.data(), x.data(), cpu.data(), n, kRows, kCols) != ESMC_OK) return 17;
        err = max_diff(ref, cpu);
        worst_cpu = std::max(worst_cpu, err);
        if (err > 2e-4) {
            std::fprintf(stderr, "FAIL: CPU GEMM Q6_K N=%zu err=%.3e\n", n, err);
            return 18;
        }
        if (esmc_metal_gemm_q6_k(q6k.data(), x.data(), gpu.data(), n, kRows, kCols) != ESMC_OK) return 19;
        merr = max_diff(ref, gpu);
        worst_metal = std::max(worst_metal, merr);
        if (merr > (has_metal ? 5e-4 : 2e-4)) {
            std::fprintf(stderr, "FAIL: Metal GEMM Q6_K N=%zu err=%.3e\n", n, merr);
            return 20;
        }
        if (n >= 8u) {
            if (esmc_metal_gemm_mma_q6_k(q6k.data(), x.data(), gpu.data(), n, kRows, kCols) != ESMC_OK) return 20;
            double mma_err = max_diff(ref, gpu);
            worst_metal = std::max(worst_metal, mma_err);
            if (mma_err > 5e-4) {
                std::fprintf(stderr, "FAIL: MMA GEMM Q6_K N=%zu err=%.3e\n", n, mma_err);
                return 20;
            }
        }
    }

    if (esmc_gemm_q4_0(nullptr, nullptr, nullptr, 0u, 0u, 0u) == ESMC_OK) return 21;
    std::printf("  GEMM batch parity (N=1..32, 4 quants): cpu_err=%.2e metal_err=%.2e (metal=%d)\n",
                worst_cpu, worst_metal, has_metal ? 1 : 0);
    return 0;
}
