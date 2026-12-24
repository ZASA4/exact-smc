#include "exact_smc_ternary.h"

#include <chrono>

extern "C" esmc_status_t esmc_metal_gemv_tq2_0(
    const esmc_block_tq2_0_t* weights, const float* x, float* y, size_t rows, size_t cols) {
    return esmc_gemv_tq2_0_lut_mt(weights, x, y, rows, cols);
}

extern "C" esmc_status_t esmc_metal_gemv_tq1_0(
    const esmc_block_tq1_0_t* weights, const float* x, float* y, size_t rows, size_t cols) {
    return esmc_gemv_tq1_0_lut_mt(weights, x, y, rows, cols);
}

extern "C" esmc_status_t esmc_metal_bench_ternary(
    int is_tq1, const void* weights, const float* x, float* y,
    size_t rows, size_t cols, uint32_t warmup_iters, uint32_t bench_iters, double* out_gbs) {
    if (!weights || !x || !y || !out_gbs || cols == 0 || (cols % 256u) != 0 || bench_iters == 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    (void)warmup_iters;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < bench_iters; ++i) {
        const esmc_status_t rc = is_tq1
            ? esmc_gemv_tq1_0_lut_mt(static_cast<const esmc_block_tq1_0_t*>(weights), x, y, rows, cols)
            : esmc_gemv_tq2_0_lut_mt(static_cast<const esmc_block_tq2_0_t*>(weights), x, y, rows, cols);
        if (rc != ESMC_OK) return rc;
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const size_t bb = is_tq1 ? sizeof(esmc_block_tq1_0_t) : sizeof(esmc_block_tq2_0_t);
    const size_t w_bytes = rows * (cols / 256u) * bb;
    *out_gbs = (dt > 0.0) ? (double(w_bytes) * bench_iters / dt / 1e9) : 0.0;
    return ESMC_OK;
}
