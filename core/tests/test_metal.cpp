#include "exact_smc_metal.h"
#include "exact_smc_gguf.h"
#include "exact_smc_kquants.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

double max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    double err = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::fabs(static_cast<double>(a[i] - b[i])));
    }
    return err;
}

}

int test_metal() {
    char name[128]{};
    if (esmc_metal_device_name(name, sizeof(name)) != ESMC_OK || name[0] == '\0') {
        std::fprintf(stderr, "FAIL: esmc_metal_device_name returned empty\n");
        return 1;
    }
    const int avail = esmc_metal_available();
    const size_t rows = avail ? 4096u : 256u;
    const size_t cols = avail ? 4096u : 512u;
    const size_t b32 = cols / 32u;
    const size_t b256 = cols / 256u;

    std::vector<uint8_t> q8(rows * b32 * 34u);
    std::vector<uint8_t> q4(rows * b32 * 18u);
    std::vector<esmc_block_q4_K_t> q4k(rows * b256);
    std::vector<esmc_block_q6_K_t> q6k(rows * b256);
    std::vector<float> x(cols), y_ref(rows), y_gpu(rows);
    for (size_t i = 0; i < cols; ++i) {
        x[i] = std::cos(static_cast<float>(i) * 0.041f) * 0.25f;
    }
    const uint16_t d = esmc_fp32_to_fp16(0.015625f);
    const uint16_t dmin = esmc_fp32_to_fp16(0.0078125f);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < b32; ++b) {
            const size_t seed = r * 17u + b * 13u;
            uint8_t* p8 = q8.data() + (r * b32 + b) * 34u;
            std::memcpy(p8, &d, 2);
            for (size_t j = 0; j < 32u; ++j) {
                p8[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((seed + j) % 21u) - 10));
            }
            uint8_t* p4 = q4.data() + (r * b32 + b) * 18u;
            std::memcpy(p4, &d, 2);
            for (size_t j = 0; j < 16u; ++j) {
                const uint8_t lo = static_cast<uint8_t>((seed + j) & 0x0Fu);
                const uint8_t hi = static_cast<uint8_t>((seed + j * 5u + 3u) & 0x0Fu);
                p4[2 + j] = static_cast<uint8_t>((hi << 4) | lo);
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

    if (esmc_gemv_q8_0_scalar(q8.data(), x.data(), y_ref.data(), rows, cols) != ESMC_OK) return 2;
    if (esmc_metal_gemv_q8_0(q8.data(), x.data(), y_gpu.data(), rows, cols) != ESMC_OK) return 3;
    const double err_q8 = max_abs_err(y_ref, y_gpu);
    if (err_q8 > 5e-4) {
        std::fprintf(stderr, "FAIL: metal Q8_0 max_abs_err=%.6g > 5e-4\n", err_q8);
        return 4;
    }

    if (esmc_gemv_q4_0_scalar(q4.data(), x.data(), y_ref.data(), rows, cols) != ESMC_OK) return 5;
    if (esmc_metal_gemv_q4_0(q4.data(), x.data(), y_gpu.data(), rows, cols) != ESMC_OK) return 6;
    const double err_q4 = max_abs_err(y_ref, y_gpu);
    if (err_q4 > 5e-4) {
        std::fprintf(stderr, "FAIL: metal Q4_0 max_abs_err=%.6g > 5e-4\n", err_q4);
        return 7;
    }

    if (esmc_gemv_q4_k_scalar(q4k.data(), x.data(), y_ref.data(), rows, cols) != ESMC_OK) return 8;
    if (esmc_metal_gemv_q4_k(q4k.data(), x.data(), y_gpu.data(), rows, cols) != ESMC_OK) return 9;
    const double err_q4k = max_abs_err(y_ref, y_gpu);
    if (err_q4k > 5e-4) {
        std::fprintf(stderr, "FAIL: metal Q4_K max_abs_err=%.6g > 5e-4\n", err_q4k);
        return 10;
    }

    if (esmc_gemv_q6_k_scalar(q6k.data(), x.data(), y_ref.data(), rows, cols) != ESMC_OK) return 11;
    if (esmc_metal_gemv_q6_k(q6k.data(), x.data(), y_gpu.data(), rows, cols) != ESMC_OK) return 12;
    const double err_q6k = max_abs_err(y_ref, y_gpu);
    if (err_q6k > 5e-4) {
        std::fprintf(stderr, "FAIL: metal Q6_K max_abs_err=%.6g > 5e-4\n", err_q6k);
        return 13;
    }

    esmc_metal_ctx_t* ctx = nullptr;
    if (esmc_metal_ctx_create(ESMC_METAL_Q8_0, rows, cols, &ctx) != ESMC_OK || !ctx) return 14;
    if (!esmc_metal_ctx_weights_ptr(ctx) || !esmc_metal_ctx_x_ptr(ctx) || !esmc_metal_ctx_y_ptr(ctx)) {
        esmc_metal_ctx_destroy(ctx);
        return 15;
    }
    std::memcpy(esmc_metal_ctx_weights_ptr(ctx), q8.data(), q8.size());
    std::memcpy(esmc_metal_ctx_x_ptr(ctx), x.data(), x.size() * sizeof(float));
    if (esmc_metal_ctx_dispatch(ctx, 2u) != ESMC_OK) {
        esmc_metal_ctx_destroy(ctx);
        return 16;
    }
    std::memcpy(y_gpu.data(), esmc_metal_ctx_y_ptr(ctx), rows * sizeof(float));
    esmc_metal_ctx_destroy(ctx);
    if (esmc_gemv_q8_0_scalar(q8.data(), x.data(), y_ref.data(), rows, cols) != ESMC_OK) return 17;
    if (max_abs_err(y_ref, y_gpu) > 5e-4) return 18;

    double gpu_gbs = 0.0;
    if (avail) {
        const auto t0 = std::chrono::steady_clock::now();
        esmc_gemv_q8_0_scalar(q8.data(), x.data(), y_ref.data(), rows, cols);
        const auto t1 = std::chrono::steady_clock::now();
        const double cpu_1t_gbs = static_cast<double>(q8.size()) / std::chrono::duration<double>(t1 - t0).count() / 1e9;
        if (esmc_metal_bench_gemv(ESMC_METAL_Q8_0, q8.data(), x.data(), y_gpu.data(), rows, cols, 4u, 20u, &gpu_gbs) != ESMC_OK) {
            return 19;
        }
        if (gpu_gbs <= cpu_1t_gbs * 3.0) {
            std::fprintf(stderr, "FAIL: metal Q8_0 gbs=%.2f did not beat 3x cpu_1t=%.2f\n", gpu_gbs, cpu_1t_gbs);
            return 20;
        }
    }
    std::printf(
        "  Metal avail=%d device=%s q8=%.2e q4=%.2e q4k=%.2e q6k=%.2e bench_q8=%.2f GB/s\n",
        avail, name, err_q8, err_q4, err_q4k, err_q6k, gpu_gbs);
    return 0;
}
