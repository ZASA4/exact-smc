#include "exact_smc_metal.h"
#include "exact_smc_gguf.h"
#include "exact_smc_kquants.h"

#include <chrono>
#include <cmath>
#include <vector>

namespace {

esmc_status_t run_qkv(
    esmc_metal_quant_t q, const void* wq, const void* wk, const void* wv,
    const float* x, float* oq, float* ok, float* ov, size_t qr, size_t kvr, size_t cols) {
    if (!wq || !wk || !wv || !x || !oq || !ok || !ov || qr == 0 || kvr == 0) return ESMC_ERR_INVALID_ARG;
    auto fn = (q == ESMC_METAL_Q4_K) ? esmc_gemv_q4_k_mt : esmc_gemv_q8_0_mt;
    esmc_status_t rc = fn(wq, x, oq, qr, cols);
    if (rc != ESMC_OK) return rc;
    rc = fn(wk, x, ok, kvr, cols);
    if (rc != ESMC_OK) return rc;
    return fn(wv, x, ov, kvr, cols);
}

esmc_status_t run_swiglu(
    esmc_metal_quant_t q, const void* wg, const void* wu,
    const float* x, float* out_y, size_t rows, size_t cols) {
    if (!wg || !wu || !x || !out_y || rows == 0) return ESMC_ERR_INVALID_ARG;
    auto fn = (q == ESMC_METAL_Q4_K) ? esmc_gemv_q4_k_mt : esmc_gemv_q8_0_mt;
    std::vector<float> g(rows), u(rows);
    esmc_status_t rc = fn(wg, x, g.data(), rows, cols);
    if (rc != ESMC_OK) return rc;
    rc = fn(wu, x, u.data(), rows, cols);
    if (rc != ESMC_OK) return rc;
    for (size_t i = 0; i < rows; ++i) {
        out_y[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
    }
    return ESMC_OK;
}

}

extern "C" esmc_status_t esmc_metal_gemv_fused_qkv_q8_0(
    const void* wq, const void* wk, const void* wv, const float* x,
    float* oq, float* ok, float* ov, size_t qr, size_t kvr, size_t cols) {
    return run_qkv(ESMC_METAL_Q8_0, wq, wk, wv, x, oq, ok, ov, qr, kvr, cols);
}

extern "C" esmc_status_t esmc_metal_gemv_fused_qkv_q4_k(
    const void* wq, const void* wk, const void* wv, const float* x,
    float* oq, float* ok, float* ov, size_t qr, size_t kvr, size_t cols) {
    return run_qkv(ESMC_METAL_Q4_K, wq, wk, wv, x, oq, ok, ov, qr, kvr, cols);
}

extern "C" esmc_status_t esmc_metal_gemv_fused_swiglu_q8_0(
    const void* wg, const void* wu, const float* x, float* out_y, size_t rows, size_t cols) {
    return run_swiglu(ESMC_METAL_Q8_0, wg, wu, x, out_y, rows, cols);
}

extern "C" esmc_status_t esmc_metal_gemv_fused_swiglu_q4_k(
    const void* wg, const void* wu, const float* x, float* out_y, size_t rows, size_t cols) {
    return run_swiglu(ESMC_METAL_Q4_K, wg, wu, x, out_y, rows, cols);
}

extern "C" esmc_status_t esmc_metal_bench_fused_swiglu(
    esmc_metal_quant_t q, const void* wg, const void* wu, const float* x, float* out_y,
    size_t rows, size_t cols, uint32_t warmup_iters, uint32_t bench_iters, double* out_gbs) {
    if (!out_gbs || bench_iters == 0 || (q != ESMC_METAL_Q8_0 && q != ESMC_METAL_Q4_K)) {
        return ESMC_ERR_INVALID_ARG;
    }
    const size_t be = (q == ESMC_METAL_Q4_K) ? 256u : 32u;
    const size_t bb = (q == ESMC_METAL_Q4_K) ? 144u : 34u;
    if (cols == 0 || (cols % be) != 0) return ESMC_ERR_INVALID_ARG;
    const size_t w_bytes = rows * (cols / be) * bb;
    for (uint32_t i = 0; i < warmup_iters; ++i) {
        const esmc_status_t rc = run_swiglu(q, wg, wu, x, out_y, rows, cols);
        if (rc != ESMC_OK) return rc;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < bench_iters; ++i) {
        const esmc_status_t rc = run_swiglu(q, wg, wu, x, out_y, rows, cols);
        if (rc != ESMC_OK) return rc;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    *out_gbs = secs > 0.0 ? (2.0 * static_cast<double>(w_bytes) * bench_iters / secs / 1e9) : 0.0;
    return ESMC_OK;
}
