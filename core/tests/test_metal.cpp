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

int verify_fused_kernels(
    const std::vector<uint8_t>& q8,
    const std::vector<esmc_block_q4_K_t>& q4k,
    const std::vector<float>& x,
    size_t rows,
    size_t cols) {
    const size_t q_rows = rows / 2u;
    const size_t kv_rows = rows / 4u;
    std::vector<float> rq(q_rows), rk(kv_rows), rv(kv_rows);
    std::vector<float> oq(q_rows), ok(kv_rows), ov(kv_rows);
    std::vector<float> r_swi(q_rows), o_swi(q_rows), ru(q_rows);

    auto test_one = [&](bool use_q4k) -> int {
        const size_t b_size = use_q4k ? (cols / 256u) * sizeof(esmc_block_q4_K_t) : (cols / 32u) * 34u;
        const uint8_t* base = use_q4k ? reinterpret_cast<const uint8_t*>(q4k.data()) : q8.data();
        const void* wq = base;
        const void* wk = base + q_rows * b_size;
        const void* wv = base + (q_rows + kv_rows) * b_size;
        if (use_q4k) {
            if (esmc_gemv_q4_k_scalar(wq, x.data(), rq.data(), q_rows, cols) != ESMC_OK) return 1;
            if (esmc_gemv_q4_k_scalar(wk, x.data(), rk.data(), kv_rows, cols) != ESMC_OK) return 1;
            if (esmc_gemv_q4_k_scalar(wv, x.data(), rv.data(), kv_rows, cols) != ESMC_OK) return 1;
            if (esmc_metal_gemv_fused_qkv_q4_k(wq, wk, wv, x.data(), oq.data(), ok.data(), ov.data(), q_rows, kv_rows, cols) != ESMC_OK) return 1;
        } else {
            if (esmc_gemv_q8_0_scalar(wq, x.data(), rq.data(), q_rows, cols) != ESMC_OK) return 1;
            if (esmc_gemv_q8_0_scalar(wk, x.data(), rk.data(), kv_rows, cols) != ESMC_OK) return 1;
            if (esmc_gemv_q8_0_scalar(wv, x.data(), rv.data(), kv_rows, cols) != ESMC_OK) return 1;
            if (esmc_metal_gemv_fused_qkv_q8_0(wq, wk, wv, x.data(), oq.data(), ok.data(), ov.data(), q_rows, kv_rows, cols) != ESMC_OK) return 1;
        }
        const double eqkv = std::max({max_abs_err(rq, oq), max_abs_err(rk, ok), max_abs_err(rv, ov)});
        if (eqkv > 5e-4) {
            std::fprintf(stderr, "FAIL: fused QKV (%s) err=%.6g\n", use_q4k ? "q4k" : "q8", eqkv);
            return 2;
        }
        std::vector<float> x_swi(cols);
        for (size_t i = 0; i < cols; ++i) x_swi[i] = x[i] * 0.1f;
        const void* wu = base + q_rows * b_size;
        if (use_q4k) {
            if (esmc_gemv_q4_k_scalar(base, x_swi.data(), rq.data(), q_rows, cols) != ESMC_OK) return 3;
            if (esmc_gemv_q4_k_scalar(wu, x_swi.data(), ru.data(), q_rows, cols) != ESMC_OK) return 3;
            if (esmc_metal_gemv_fused_swiglu_q4_k(base, wu, x_swi.data(), o_swi.data(), q_rows, cols) != ESMC_OK) return 3;
        } else {
            if (esmc_gemv_q8_0_scalar(base, x_swi.data(), rq.data(), q_rows, cols) != ESMC_OK) return 3;
            if (esmc_gemv_q8_0_scalar(wu, x_swi.data(), ru.data(), q_rows, cols) != ESMC_OK) return 3;
            if (esmc_metal_gemv_fused_swiglu_q8_0(base, wu, x_swi.data(), o_swi.data(), q_rows, cols) != ESMC_OK) return 3;
        }
        for (size_t i = 0; i < q_rows; ++i) {
            r_swi[i] = (rq[i] / (1.0f + std::exp(-rq[i]))) * ru[i];
        }
        const double eswi = max_abs_err(r_swi, o_swi);
        if (eswi > 5e-4) {
            std::fprintf(stderr, "FAIL: fused SwiGLU (%s) err=%.6g\n", use_q4k ? "q4k" : "q8", eswi);
            return 4;
        }
        return 0;
    };

    if (test_one(false) != 0) return 30;
    if (test_one(true) != 0) return 31;
    return 0;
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
    for (size_t i = 0; i < cols; ++i) x[i] = std::cos(static_cast<float>(i) * 0.041f) * 0.25f;
    const uint16_t d = esmc_fp32_to_fp16(0.015625f);
    const uint16_t dmin = esmc_fp32_to_fp16(0.0078125f);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < b32; ++b) {
            const size_t seed = r * 17u + b * 13u;
            uint8_t* p8 = q8.data() + (r * b32 + b) * 34u;
            std::memcpy(p8, &d, 2);
            for (size_t j = 0; j < 32u; ++j) p8[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((seed + j) % 21u) - 10));
            uint8_t* p4 = q4.data() + (r * b32 + b) * 18u;
            std::memcpy(p4, &d, 2);
            for (size_t j = 0; j < 16u; ++j) {
                p4[2 + j] = static_cast<uint8_t>((((seed + j * 5u + 3u) & 0x0Fu) << 4) | ((seed + j) & 0x0Fu));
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

    auto check_gemv = [&](int rc_base, const char* lbl, auto ref_fn, auto gpu_fn, const void* w) -> double {
        if (ref_fn(w, x.data(), y_ref.data(), rows, cols) != ESMC_OK) return -1.0;
        if (gpu_fn(w, x.data(), y_gpu.data(), rows, cols) != ESMC_OK) return -1.0;
        const double err = max_abs_err(y_ref, y_gpu);
        if (err > 5e-4) {
            std::fprintf(stderr, "FAIL: metal %s max_abs_err=%.6g > 5e-4 (code=%d)\n", lbl, err, rc_base);
            return -1.0;
        }
        return err;
    };

    const double err_q8 = check_gemv(2, "Q8_0", esmc_gemv_q8_0_scalar, esmc_metal_gemv_q8_0, q8.data());
    const double err_q4 = check_gemv(5, "Q4_0", esmc_gemv_q4_0_scalar, esmc_metal_gemv_q4_0, q4.data());
    const double err_q4k = check_gemv(8, "Q4_K", esmc_gemv_q4_k_scalar, esmc_metal_gemv_q4_k, q4k.data());
    const double err_q6k = check_gemv(11, "Q6_K", esmc_gemv_q6_k_scalar, esmc_metal_gemv_q6_k, q6k.data());
    if (err_q8 < 0 || err_q4 < 0 || err_q4k < 0 || err_q6k < 0) return 4;

    if (verify_fused_kernels(q8, q4k, x, rows, cols) != 0) return 12;

    esmc_metal_ctx_t* ctx = nullptr;
    if (esmc_metal_ctx_create(ESMC_METAL_Q8_0, rows, cols, &ctx) != ESMC_OK || !ctx) return 14;
    std::memcpy(esmc_metal_ctx_weights_ptr(ctx), q8.data(), q8.size());
    std::memcpy(esmc_metal_ctx_x_ptr(ctx), x.data(), x.size() * sizeof(float));
    if (esmc_metal_ctx_dispatch(ctx, 2u) != ESMC_OK) { esmc_metal_ctx_destroy(ctx); return 16; }
    std::memcpy(y_gpu.data(), esmc_metal_ctx_y_ptr(ctx), rows * sizeof(float));
    esmc_metal_ctx_destroy(ctx);
    if (esmc_gemv_q8_0_scalar(q8.data(), x.data(), y_ref.data(), rows, cols) != ESMC_OK) return 17;
    if (max_abs_err(y_ref, y_gpu) > 5e-4) return 18;

    double g8 = 0.0, g4 = 0.0, g4k = 0.0, g6k = 0.0;
    if (avail) {
        esmc_metal_bench_gemv(ESMC_METAL_Q8_0, q8.data(), x.data(), y_gpu.data(), rows, cols, 6u, 20u, &g8);
        esmc_metal_bench_gemv(ESMC_METAL_Q4_0, q4.data(), x.data(), y_gpu.data(), rows, cols, 6u, 20u, &g4);
        esmc_metal_bench_gemv(ESMC_METAL_Q4_K, q4k.data(), x.data(), y_gpu.data(), rows, cols, 6u, 20u, &g4k);
        for (int attempt = 0; attempt < 2; ++attempt) {
            double cand = 0.0;
            esmc_metal_bench_gemv(ESMC_METAL_Q6_K, q6k.data(), x.data(), y_gpu.data(), rows, cols, 8u, 25u, &cand);
            g6k = std::max(g6k, cand);
        }
        if (std::strstr(name, "M3 Pro") != nullptr && g6k < 80.0) {
            std::fprintf(stderr, "FAIL: metal Q6_K gbs=%.2f < 80.0 M3 Pro floor\n", g6k);
            return 20;
        }
        const auto t0 = std::chrono::steady_clock::now();
        esmc_gemv_q6_k_scalar(q6k.data(), x.data(), y_ref.data(), rows, cols);
        const auto t1 = std::chrono::steady_clock::now();
        const double cpu_gbs = double(q6k.size() * sizeof(esmc_block_q6_K_t)) / std::chrono::duration<double>(t1 - t0).count() / 1e9;
        if (g6k <= cpu_gbs * 2.0) {
            std::fprintf(stderr, "FAIL: metal Q6_K gbs=%.2f <= 2x cpu=%.2f\n", g6k, cpu_gbs);
            return 20;
        }
    }
    std::printf(
        "  Metal avail=%d dev=%s err(q8=%.1e q4=%.1e q4k=%.1e q6k=%.1e) bw(q4=%.1f q8=%.1f q4k=%.1f q6k=%.1f) GB/s\n",
        avail, name, err_q8, err_q4, err_q4k, err_q6k, g4, g8, g4k, g6k);
    return 0;
}
