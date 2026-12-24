#include "metal_internal.hpp"
#include "exact_smc_gguf.h"
#include "exact_smc_kquants.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace {

inline esmc_status_t cpu_fallback_gemv(
    esmc_metal_quant_t q, const void* w, const float* x, float* y, size_t rows, size_t cols) {
    switch (q) {
        case ESMC_METAL_Q8_0: return esmc_gemv_q8_0_mt(w, x, y, rows, cols);
        case ESMC_METAL_Q4_0: return esmc_gemv_q4_0_mt(w, x, y, rows, cols);
        case ESMC_METAL_Q4_K: return esmc_gemv_q4_k_mt(w, x, y, rows, cols);
        case ESMC_METAL_Q6_K: return esmc_gemv_q6_k_mt(w, x, y, rows, cols);
        default: return ESMC_ERR_INVALID_ARG;
    }
}

esmc_status_t dispatch_gemv_timed(
    esmc_metal_ctx_t* ctx, uint32_t repeat_count, double* out_gpu_secs) {
    if (!ctx || repeat_count == 0) return ESMC_ERR_INVALID_ARG;
    if (!ctx->use_gpu) {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < repeat_count; ++i) {
            const esmc_status_t rc = cpu_fallback_gemv(
                ctx->quant, ctx->cpu_w.data(), ctx->cpu_x.data(),
                ctx->cpu_y.data(), ctx->rows, ctx->cols);
            if (rc != ESMC_OK) return rc;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (out_gpu_secs) *out_gpu_secs = std::chrono::duration<double>(t1 - t0).count();
        return ESMC_OK;
    }
    auto& rt = esmc_metal_internal::get_runtime();
    std::lock_guard<std::mutex> lk(rt.mu);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
        if (cmd == nil) return ESMC_ERR_OUT_OF_MEMORY;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) return ESMC_ERR_OUT_OF_MEMORY;
        esmc_metal_internal::GemvParams params{
            static_cast<uint32_t>(ctx->rows), static_cast<uint32_t>(ctx->blocks)};
        [enc setComputePipelineState:rt.gemv_pso[static_cast<int>(ctx->quant)]];
        [enc setBuffer:ctx->buf_w offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_x offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_y offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof(params) atIndex:3];
        const NSUInteger rows_per_tg = (ctx->quant == ESMC_METAL_Q4_K) ? 4u : 8u;
        const NSUInteger num_tgs = static_cast<NSUInteger>((ctx->rows + rows_per_tg - 1u) / rows_per_tg);
        for (uint32_t i = 0; i < repeat_count; ++i) {
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        const auto t0 = std::chrono::steady_clock::now();
        [cmd commit];
        [cmd waitUntilCompleted];
        const auto t1 = std::chrono::steady_clock::now();
        if ([cmd status] != MTLCommandBufferStatusCompleted) return ESMC_ERR_NUMERICAL;
        if (out_gpu_secs) {
            const double gpu_start = [cmd GPUStartTime];
            const double gpu_end = [cmd GPUEndTime];
            const double gpu_dt = gpu_end - gpu_start;
            *out_gpu_secs = (gpu_dt > 0.0)
                ? gpu_dt
                : std::chrono::duration<double>(t1 - t0).count();
        }
        return ESMC_OK;
    }
}

esmc_status_t oneshot_gemv(
    esmc_metal_quant_t q, const void* w, const float* x, float* y, size_t rows, size_t cols) {
    if (!w || !x || !y) return ESMC_ERR_INVALID_ARG;
    size_t be = 0, bb = 0;
    if (!esmc_metal_internal::quant_geometry(q, cols, &be, &bb)) return ESMC_ERR_INVALID_ARG;
    if (rows == 0) return ESMC_OK;
    if (!esmc_metal_internal::get_runtime().available) return cpu_fallback_gemv(q, w, x, y, rows, cols);
    double gbs = 0.0;
    return esmc_metal_bench_gemv(q, w, x, y, rows, cols, 0u, 1u, &gbs);
}

}

extern "C" esmc_status_t esmc_metal_ctx_dispatch(esmc_metal_ctx_t* ctx, uint32_t repeat_count) {
    return dispatch_gemv_timed(ctx, repeat_count, nullptr);
}

extern "C" esmc_status_t esmc_metal_bench_gemv(
    esmc_metal_quant_t quant, const void* weights, const float* x, float* y,
    size_t rows, size_t cols, uint32_t warmup_iters, uint32_t bench_iters, double* out_gbs) {
    if (!weights || !x || !y || !out_gbs || bench_iters == 0) return ESMC_ERR_INVALID_ARG;
    esmc_metal_ctx_t* ctx = nullptr;
    esmc_status_t rc = esmc_metal_ctx_create(quant, rows, cols, &ctx);
    if (rc != ESMC_OK) return rc;
    std::memcpy(esmc_metal_ctx_weights_ptr(ctx), weights, ctx->w_bytes);
    std::memcpy(esmc_metal_ctx_x_ptr(ctx), x, cols * sizeof(float));
    if (warmup_iters > 0 && ctx->use_gpu) {
        const uint32_t warm_n = std::max(warmup_iters, 16u);
        rc = dispatch_gemv_timed(ctx, warm_n, nullptr);
        if (rc == ESMC_OK) rc = dispatch_gemv_timed(ctx, 8u, nullptr);
        if (rc != ESMC_OK) { esmc_metal_ctx_destroy(ctx); return rc; }
    } else if (warmup_iters > 0) {
        rc = dispatch_gemv_timed(ctx, warmup_iters, nullptr);
        if (rc != ESMC_OK) { esmc_metal_ctx_destroy(ctx); return rc; }
    }
    double secs = 0.0;
    rc = dispatch_gemv_timed(ctx, bench_iters, &secs);
    if (rc == ESMC_OK) {
        std::memcpy(y, esmc_metal_ctx_y_ptr(ctx), rows * sizeof(float));
        *out_gbs = (secs > 0.0) ? (static_cast<double>(ctx->w_bytes) * bench_iters / secs / 1e9) : 0.0;
    }
    esmc_metal_ctx_destroy(ctx);
    return rc;
}

extern "C" esmc_status_t esmc_metal_gemv_q8_0(
    const void* w, const float* x, float* y, size_t r, size_t c) {
    return oneshot_gemv(ESMC_METAL_Q8_0, w, x, y, r, c);
}
extern "C" esmc_status_t esmc_metal_gemv_q4_0(
    const void* w, const float* x, float* y, size_t r, size_t c) {
    return oneshot_gemv(ESMC_METAL_Q4_0, w, x, y, r, c);
}
extern "C" esmc_status_t esmc_metal_gemv_q4_k(
    const void* w, const float* x, float* y, size_t r, size_t c) {
    return oneshot_gemv(ESMC_METAL_Q4_K, w, x, y, r, c);
}
extern "C" esmc_status_t esmc_metal_gemv_q6_k(
    const void* w, const float* x, float* y, size_t r, size_t c) {
    return oneshot_gemv(ESMC_METAL_Q6_K, w, x, y, r, c);
}
