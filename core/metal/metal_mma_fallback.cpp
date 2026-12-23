#include "exact_smc_metal.h"
#include "exact_smc_gemm.h"

#include <chrono>

namespace {

bool mma_geom(esmc_metal_quant_t q, size_t cols, size_t* be, size_t* bb) {
    switch (q) {
        case ESMC_METAL_Q8_0: *be = 32u; *bb = 34u; break;
        case ESMC_METAL_Q4_0: *be = 32u; *bb = 18u; break;
        case ESMC_METAL_Q4_K: *be = 256u; *bb = 144u; break;
        case ESMC_METAL_Q6_K: *be = 256u; *bb = 210u; break;
        default: return false;
    }
    return cols > 0 && (cols % *be) == 0;
}

esmc_status_t run_cpu_gemm(
    esmc_metal_quant_t q, const void* w, const float* x, float* y,
    size_t n, size_t r, size_t c) {
    switch (q) {
        case ESMC_METAL_Q8_0: return esmc_gemm_q8_0(w, x, y, n, r, c);
        case ESMC_METAL_Q4_0: return esmc_gemm_q4_0(w, x, y, n, r, c);
        case ESMC_METAL_Q4_K: return esmc_gemm_q4_k(w, x, y, n, r, c);
        case ESMC_METAL_Q6_K: return esmc_gemm_q6_k(w, x, y, n, r, c);
        default: return ESMC_ERR_INVALID_ARG;
    }
}

}

extern "C" esmc_status_t esmc_metal_gemm_mma_q8_0(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return esmc_gemm_q8_0(w, x, y, n, r, c);
}
extern "C" esmc_status_t esmc_metal_gemm_mma_q4_0(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return esmc_gemm_q4_0(w, x, y, n, r, c);
}
extern "C" esmc_status_t esmc_metal_gemm_mma_q4_k(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return esmc_gemm_q4_k(w, x, y, n, r, c);
}
extern "C" esmc_status_t esmc_metal_gemm_mma_q6_k(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return esmc_gemm_q6_k(w, x, y, n, r, c);
}

extern "C" esmc_status_t esmc_metal_bench_gemm_mma(
    esmc_metal_quant_t q, const void* w, const float* x, float* y,
    size_t n, size_t r, size_t c, uint32_t wu, uint32_t bi, double* out_eff_gbs) {
    if (!w || !x || !y || !out_eff_gbs || n == 0 || r == 0 || bi == 0) return ESMC_ERR_INVALID_ARG;
    size_t be = 0, bb = 0;
    if (!mma_geom(q, c, &be, &bb)) return ESMC_ERR_INVALID_ARG;
    const size_t w_bytes = r * (c / be) * bb;
    for (uint32_t i = 0; i < wu; ++i) {
        const esmc_status_t rc = run_cpu_gemm(q, w, x, y, n, r, c);
        if (rc != ESMC_OK) return rc;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < bi; ++i) {
        const esmc_status_t rc = run_cpu_gemm(q, w, x, y, n, r, c);
        if (rc != ESMC_OK) return rc;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    *out_eff_gbs = secs > 0.0 ? (static_cast<double>(w_bytes) * n * bi / secs / 1e9) : 0.0;
    return ESMC_OK;
}
