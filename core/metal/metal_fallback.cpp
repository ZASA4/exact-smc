#include "exact_smc_metal.h"
#include "exact_smc_gemm.h"
#include "exact_smc_gguf.h"
#include "exact_smc_kquants.h"

#include <chrono>
#include <cstring>
#include <vector>

namespace {

bool quant_geometry(
    esmc_metal_quant_t q, size_t cols, size_t* out_block_elems, size_t* out_block_bytes) {
    switch (q) {
        case ESMC_METAL_Q8_0: *out_block_elems = 32u; *out_block_bytes = 34u; break;
        case ESMC_METAL_Q4_0: *out_block_elems = 32u; *out_block_bytes = 18u; break;
        case ESMC_METAL_Q4_K: *out_block_elems = 256u; *out_block_bytes = 144u; break;
        case ESMC_METAL_Q6_K: *out_block_elems = 256u; *out_block_bytes = 210u; break;
        default: return false;
    }
    return cols > 0 && (cols % *out_block_elems) == 0;
}

esmc_status_t run_cpu_gemv(
    esmc_metal_quant_t q, const void* w, const float* x, float* y, size_t rows, size_t cols) {
    switch (q) {
        case ESMC_METAL_Q8_0: return esmc_gemv_q8_0_mt(w, x, y, rows, cols);
        case ESMC_METAL_Q4_0: return esmc_gemv_q4_0_mt(w, x, y, rows, cols);
        case ESMC_METAL_Q4_K: return esmc_gemv_q4_k_mt(w, x, y, rows, cols);
        case ESMC_METAL_Q6_K: return esmc_gemv_q6_k_mt(w, x, y, rows, cols);
        default: return ESMC_ERR_INVALID_ARG;
    }
}

esmc_status_t run_cpu_gemm(
    esmc_metal_quant_t q, const void* w, const float* x, float* y,
    size_t n_particles, size_t rows, size_t cols) {
    switch (q) {
        case ESMC_METAL_Q8_0: return esmc_gemm_q8_0(w, x, y, n_particles, rows, cols);
        case ESMC_METAL_Q4_0: return esmc_gemm_q4_0(w, x, y, n_particles, rows, cols);
        case ESMC_METAL_Q4_K: return esmc_gemm_q4_k(w, x, y, n_particles, rows, cols);
        case ESMC_METAL_Q6_K: return esmc_gemm_q6_k(w, x, y, n_particles, rows, cols);
        default: return ESMC_ERR_INVALID_ARG;
    }
}

}

struct esmc_metal_ctx_t {
    esmc_metal_quant_t quant = ESMC_METAL_Q8_0;
    size_t rows = 0;
    size_t cols = 0;
    size_t w_bytes = 0;
    std::vector<uint8_t> w;
    std::vector<float> x;
    std::vector<float> y;
};

extern "C" int esmc_metal_available(void) { return 0; }

extern "C" esmc_status_t esmc_metal_device_name(char* out_buf, size_t buf_cap) {
    if (!out_buf || buf_cap == 0) return ESMC_ERR_INVALID_ARG;
    static const char kNone[] = "none";
    const size_t n = (buf_cap - 1u < 4u) ? (buf_cap - 1u) : 4u;
    std::memcpy(out_buf, kNone, n);
    out_buf[n] = '\0';
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_metal_gemv_q8_0(
    const void* w, const float* x, float* y, size_t r, size_t c) {
    return esmc_gemv_q8_0_mt(w, x, y, r, c);
}
extern "C" esmc_status_t esmc_metal_gemv_q4_0(
    const void* w, const float* x, float* y, size_t r, size_t c) {
    return esmc_gemv_q4_0_mt(w, x, y, r, c);
}
extern "C" esmc_status_t esmc_metal_gemv_q4_k(
    const void* w, const float* x, float* y, size_t r, size_t c) {
    return esmc_gemv_q4_k_mt(w, x, y, r, c);
}
extern "C" esmc_status_t esmc_metal_gemv_q6_k(
    const void* w, const float* x, float* y, size_t r, size_t c) {
    return esmc_gemv_q6_k_mt(w, x, y, r, c);
}

extern "C" esmc_status_t esmc_metal_gemm_q8_0(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return esmc_gemm_q8_0(w, x, y, n, r, c);
}
extern "C" esmc_status_t esmc_metal_gemm_q4_0(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return esmc_gemm_q4_0(w, x, y, n, r, c);
}
extern "C" esmc_status_t esmc_metal_gemm_q4_k(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return esmc_gemm_q4_k(w, x, y, n, r, c);
}
extern "C" esmc_status_t esmc_metal_gemm_q6_k(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return esmc_gemm_q6_k(w, x, y, n, r, c);
}

extern "C" esmc_status_t esmc_metal_ctx_create(
    esmc_metal_quant_t quant, size_t rows, size_t cols, esmc_metal_ctx_t** out_ctx) {
    if (!out_ctx || rows == 0) return ESMC_ERR_INVALID_ARG;
    size_t block_elems = 0, block_bytes = 0;
    if (!quant_geometry(quant, cols, &block_elems, &block_bytes)) return ESMC_ERR_INVALID_ARG;
    auto* ctx = new esmc_metal_ctx_t();
    ctx->quant = quant;
    ctx->rows = rows;
    ctx->cols = cols;
    ctx->w_bytes = rows * (cols / block_elems) * block_bytes;
    ctx->w.assign(ctx->w_bytes, 0u);
    ctx->x.assign(cols, 0.0f);
    ctx->y.assign(rows, 0.0f);
    *out_ctx = ctx;
    return ESMC_OK;
}

extern "C" void esmc_metal_ctx_destroy(esmc_metal_ctx_t* ctx) { delete ctx; }
extern "C" void* esmc_metal_ctx_weights_ptr(esmc_metal_ctx_t* ctx) { return ctx ? ctx->w.data() : nullptr; }
extern "C" float* esmc_metal_ctx_x_ptr(esmc_metal_ctx_t* ctx) { return ctx ? ctx->x.data() : nullptr; }
extern "C" float* esmc_metal_ctx_y_ptr(esmc_metal_ctx_t* ctx) { return ctx ? ctx->y.data() : nullptr; }

extern "C" esmc_status_t esmc_metal_ctx_dispatch(esmc_metal_ctx_t* ctx, uint32_t repeat_count) {
    if (!ctx || repeat_count == 0) return ESMC_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < repeat_count; ++i) {
        const esmc_status_t rc = run_cpu_gemv(
            ctx->quant, ctx->w.data(), ctx->x.data(), ctx->y.data(), ctx->rows, ctx->cols);
        if (rc != ESMC_OK) return rc;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_metal_bench_gemv(
    esmc_metal_quant_t quant, const void* weights, const float* x, float* y,
    size_t rows, size_t cols, uint32_t warmup_iters, uint32_t bench_iters, double* out_gbs) {
    if (!weights || !x || !y || !out_gbs || bench_iters == 0) return ESMC_ERR_INVALID_ARG;
    esmc_metal_ctx_t* ctx = nullptr;
    esmc_status_t rc = esmc_metal_ctx_create(quant, rows, cols, &ctx);
    if (rc != ESMC_OK) return rc;
    std::memcpy(ctx->w.data(), weights, ctx->w_bytes);
    std::memcpy(ctx->x.data(), x, cols * sizeof(float));
    if (warmup_iters > 0) {
        rc = esmc_metal_ctx_dispatch(ctx, warmup_iters);
        if (rc != ESMC_OK) { esmc_metal_ctx_destroy(ctx); return rc; }
    }
    const auto t0 = std::chrono::steady_clock::now();
    rc = esmc_metal_ctx_dispatch(ctx, bench_iters);
    const auto t1 = std::chrono::steady_clock::now();
    if (rc == ESMC_OK) {
        std::memcpy(y, ctx->y.data(), rows * sizeof(float));
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        *out_gbs = (secs > 0.0) ? (static_cast<double>(ctx->w_bytes) * bench_iters / secs / 1e9) : 0.0;
    }
    esmc_metal_ctx_destroy(ctx);
    return rc;
}

extern "C" esmc_status_t esmc_metal_bench_gemm(
    esmc_metal_quant_t quant, const void* weights, const float* x, float* y,
    size_t n_particles, size_t rows, size_t cols,
    uint32_t warmup_iters, uint32_t bench_iters, double* out_effective_gbs) {
    if (!weights || !x || !y || !out_effective_gbs || n_particles == 0 || rows == 0 || bench_iters == 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    size_t block_elems = 0, block_bytes = 0;
    if (!quant_geometry(quant, cols, &block_elems, &block_bytes)) return ESMC_ERR_INVALID_ARG;
    const size_t w_bytes = rows * (cols / block_elems) * block_bytes;
    for (uint32_t i = 0; i < warmup_iters; ++i) {
        const esmc_status_t rc = run_cpu_gemm(quant, weights, x, y, n_particles, rows, cols);
        if (rc != ESMC_OK) return rc;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < bench_iters; ++i) {
        const esmc_status_t rc = run_cpu_gemm(quant, weights, x, y, n_particles, rows, cols);
        if (rc != ESMC_OK) return rc;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    *out_effective_gbs = (secs > 0.0)
        ? (static_cast<double>(w_bytes) * n_particles * bench_iters / secs / 1e9)
        : 0.0;
    return ESMC_OK;
}
