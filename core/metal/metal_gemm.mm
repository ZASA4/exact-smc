#include "metal_internal.hpp"
#include "exact_smc_gemm.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace {

inline esmc_status_t cpu_fallback_gemm(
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

esmc_status_t dispatch_metal_gemm(
    esmc_metal_quant_t q, const void* weights, const float* x, float* y,
    size_t n_particles, size_t rows, size_t cols,
    uint32_t warmup_iters, uint32_t bench_iters, double* out_eff_gbs) {
    if (!weights || !x || !y || n_particles == 0 || rows == 0 || bench_iters == 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    size_t block_elems = 0, block_bytes = 0;
    if (!esmc_metal_internal::quant_geometry(q, cols, &block_elems, &block_bytes)) {
        return ESMC_ERR_INVALID_ARG;
    }
    const size_t blocks = cols / block_elems;
    const size_t w_bytes = rows * blocks * block_bytes;
    const size_t x_bytes = n_particles * cols * sizeof(float);
    const size_t y_bytes = n_particles * rows * sizeof(float);

    auto& rt = esmc_metal_internal::get_runtime();
    if (!rt.available) {
        if (warmup_iters > 0) {
            for (uint32_t i = 0; i < warmup_iters; ++i) {
                const esmc_status_t rc = cpu_fallback_gemm(q, weights, x, y, n_particles, rows, cols);
                if (rc != ESMC_OK) return rc;
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < bench_iters; ++i) {
            const esmc_status_t rc = cpu_fallback_gemm(q, weights, x, y, n_particles, rows, cols);
            if (rc != ESMC_OK) return rc;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (out_eff_gbs) {
            const double secs = std::chrono::duration<double>(t1 - t0).count();
            *out_eff_gbs = (secs > 0.0)
                ? (static_cast<double>(w_bytes) * n_particles * bench_iters / secs / 1e9)
                : 0.0;
        }
        return ESMC_OK;
    }

    @autoreleasepool {
        const MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> buf_w = [rt.device newBufferWithLength:std::max(w_bytes, size_t{64}) options:opts];
        id<MTLBuffer> buf_x = [rt.device newBufferWithLength:std::max(x_bytes, size_t{64}) options:opts];
        id<MTLBuffer> buf_y = [rt.device newBufferWithLength:std::max(y_bytes, size_t{64}) options:opts];
        if (buf_w == nil || buf_x == nil || buf_y == nil) return ESMC_ERR_OUT_OF_MEMORY;
        std::memcpy([buf_w contents], weights, w_bytes);
        std::memcpy([buf_x contents], x, x_bytes);

        esmc_metal_internal::GemmParams params{
            static_cast<uint32_t>(rows),
            static_cast<uint32_t>(blocks),
            static_cast<uint32_t>(n_particles),
            static_cast<uint32_t>(cols)
        };
        const NSUInteger gx = static_cast<NSUInteger>((rows + 7u) / 8u);
        const NSUInteger gy = static_cast<NSUInteger>((n_particles + 15u) / 16u);
        id<MTLComputePipelineState> pso = rt.gemm_pso[static_cast<int>(q)];

        auto run_iters = [&](uint32_t iters) -> esmc_status_t {
            std::lock_guard<std::mutex> lk(rt.mu);
            id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
            if (cmd == nil) return ESMC_ERR_OUT_OF_MEMORY;
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (enc == nil) return ESMC_ERR_OUT_OF_MEMORY;
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf_w offset:0 atIndex:0];
            [enc setBuffer:buf_x offset:0 atIndex:1];
            [enc setBuffer:buf_y offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            for (uint32_t i = 0; i < iters; ++i) {
                [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            return ([cmd status] == MTLCommandBufferStatusCompleted) ? ESMC_OK : ESMC_ERR_NUMERICAL;
        };

        if (warmup_iters > 0) {
            const esmc_status_t rc = run_iters(warmup_iters);
            if (rc != ESMC_OK) return rc;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const esmc_status_t rc = run_iters(bench_iters);
        const auto t1 = std::chrono::steady_clock::now();
        if (rc != ESMC_OK) return rc;
        std::memcpy(y, [buf_y contents], y_bytes);
        if (out_eff_gbs) {
            const double secs = std::chrono::duration<double>(t1 - t0).count();
            *out_eff_gbs = (secs > 0.0)
                ? (static_cast<double>(w_bytes) * n_particles * bench_iters / secs / 1e9)
                : 0.0;
        }
        return ESMC_OK;
    }
}

}

extern "C" esmc_status_t esmc_metal_bench_gemm(
    esmc_metal_quant_t quant, const void* weights, const float* x, float* y,
    size_t n_particles, size_t rows, size_t cols,
    uint32_t warmup_iters, uint32_t bench_iters, double* out_effective_gbs) {
    if (!out_effective_gbs) return ESMC_ERR_INVALID_ARG;
    return dispatch_metal_gemm(
        quant, weights, x, y, n_particles, rows, cols, warmup_iters, bench_iters, out_effective_gbs);
}

extern "C" esmc_status_t esmc_metal_gemm_q8_0(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return dispatch_metal_gemm(ESMC_METAL_Q8_0, w, x, y, n, r, c, 0u, 1u, nullptr);
}
extern "C" esmc_status_t esmc_metal_gemm_q4_0(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return dispatch_metal_gemm(ESMC_METAL_Q4_0, w, x, y, n, r, c, 0u, 1u, nullptr);
}
extern "C" esmc_status_t esmc_metal_gemm_q4_k(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return dispatch_metal_gemm(ESMC_METAL_Q4_K, w, x, y, n, r, c, 0u, 1u, nullptr);
}
extern "C" esmc_status_t esmc_metal_gemm_q6_k(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return dispatch_metal_gemm(ESMC_METAL_Q6_K, w, x, y, n, r, c, 0u, 1u, nullptr);
}
