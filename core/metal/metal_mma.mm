#include "metal_internal.hpp"
#include "exact_smc_gemm.h"
#include "metal_mma_shaders.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>

namespace {

struct MmaRuntime {
    bool ready = false;
    id<MTLComputePipelineState> pso[4]{nil, nil, nil, nil};
};

MmaRuntime& get_mma_runtime() {
    static MmaRuntime mr;
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto& rt = esmc_metal_internal::get_runtime();
        if (!rt.available) return;
        @autoreleasepool {
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:esmc_metal_shaders::kMmaMslSource];
            id<MTLLibrary> lib = [rt.device newLibraryWithSource:src options:nil error:&err];
            if (!lib || err) return;
            NSString* names[4] = {@"gemm_mma_q8_0", @"gemm_mma_q4_0", @"gemm_mma_q4_k", @"gemm_mma_q6_k"};
            for (int i = 0; i < 4; ++i) {
                id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
                if (!fn) return;
                mr.pso[i] = [rt.device newComputePipelineStateWithFunction:fn error:&err];
                if (!mr.pso[i] || err) return;
            }
            mr.ready = true;
        }
    });
    return mr;
}

esmc_status_t cpu_fallback_gemm(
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

esmc_status_t dispatch_mma(
    esmc_metal_quant_t q, const void* weights, const float* x, float* y,
    size_t n_particles, size_t rows, size_t cols,
    uint32_t warmup_iters, uint32_t bench_iters, double* out_eff_gbs) {
    if (!weights || !x || !y || n_particles == 0 || rows == 0 || bench_iters == 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    size_t be = 0, bb = 0;
    if (!esmc_metal_internal::quant_geometry(q, cols, &be, &bb)) return ESMC_ERR_INVALID_ARG;
    const size_t blocks = cols / be;
    const size_t w_bytes = rows * blocks * bb;
    auto& rt = esmc_metal_internal::get_runtime();
    auto& mr = get_mma_runtime();
    if (!rt.available || !mr.ready) {
        for (uint32_t i = 0; i < warmup_iters; ++i) {
            const esmc_status_t rc = cpu_fallback_gemm(q, weights, x, y, n_particles, rows, cols);
            if (rc != ESMC_OK) return rc;
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < bench_iters; ++i) {
            const esmc_status_t rc = cpu_fallback_gemm(q, weights, x, y, n_particles, rows, cols);
            if (rc != ESMC_OK) return rc;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (out_eff_gbs) {
            const double secs = std::chrono::duration<double>(t1 - t0).count();
            *out_eff_gbs = secs > 0.0 ? (double(w_bytes) * n_particles * bench_iters / secs / 1e9) : 0.0;
        }
        return ESMC_OK;
    }
    const size_t x_bytes = n_particles * cols * sizeof(float);
    const size_t y_bytes = n_particles * rows * sizeof(float);
    @autoreleasepool {
        const MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> bw = [rt.device newBufferWithLength:std::max<size_t>(64, w_bytes) options:opts];
        id<MTLBuffer> bx = [rt.device newBufferWithLength:std::max<size_t>(64, x_bytes) options:opts];
        id<MTLBuffer> by = [rt.device newBufferWithLength:std::max<size_t>(64, y_bytes) options:opts];
        if (!bw || !bx || !by) return ESMC_ERR_OUT_OF_MEMORY;
        std::memcpy([bw contents], weights, w_bytes);
        std::memcpy([bx contents], x, x_bytes);
        esmc_metal_internal::GemmParams params{
            static_cast<uint32_t>(rows), static_cast<uint32_t>(blocks),
            static_cast<uint32_t>(n_particles), static_cast<uint32_t>(cols)};
        const NSUInteger gx = static_cast<NSUInteger>((rows + 15u) / 16u);
        const NSUInteger gy = static_cast<NSUInteger>((n_particles + 15u) / 16u);
        id<MTLComputePipelineState> pso = mr.pso[static_cast<int>(q)];
        auto run_n = [&](uint32_t n, double* out_secs) -> esmc_status_t {
            std::lock_guard<std::mutex> lk(rt.mu);
            id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bw offset:0 atIndex:0];
            [enc setBuffer:bx offset:0 atIndex:1];
            [enc setBuffer:by offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            for (uint32_t i = 0; i < n; ++i) {
                [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc endEncoding];
            const auto t0 = std::chrono::steady_clock::now();
            [cmd commit];
            [cmd waitUntilCompleted];
            const auto t1 = std::chrono::steady_clock::now();
            if ([cmd status] != MTLCommandBufferStatusCompleted) return ESMC_ERR_NUMERICAL;
            if (out_secs) {
                const double gdt = [cmd GPUEndTime] - [cmd GPUStartTime];
                *out_secs = (gdt > 0.0) ? gdt : std::chrono::duration<double>(t1 - t0).count();
            }
            return ESMC_OK;
        };
        if (warmup_iters > 0 && run_n(std::max(warmup_iters, 16u), nullptr) != ESMC_OK) {
            return ESMC_ERR_NUMERICAL;
        }
        double secs = 0.0;
        const esmc_status_t rc = run_n(bench_iters, &secs);
        if (rc != ESMC_OK) return rc;
        std::memcpy(y, [by contents], y_bytes);
        if (out_eff_gbs) {
            *out_eff_gbs = secs > 0.0 ? (double(w_bytes) * n_particles * bench_iters / secs / 1e9) : 0.0;
        }
        return ESMC_OK;
    }
}

}

extern "C" esmc_status_t esmc_metal_gemm_mma_q8_0(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return dispatch_mma(ESMC_METAL_Q8_0, w, x, y, n, r, c, 0u, 1u, nullptr);
}
extern "C" esmc_status_t esmc_metal_gemm_mma_q4_0(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return dispatch_mma(ESMC_METAL_Q4_0, w, x, y, n, r, c, 0u, 1u, nullptr);
}
extern "C" esmc_status_t esmc_metal_gemm_mma_q4_k(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return dispatch_mma(ESMC_METAL_Q4_K, w, x, y, n, r, c, 0u, 1u, nullptr);
}
extern "C" esmc_status_t esmc_metal_gemm_mma_q6_k(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return dispatch_mma(ESMC_METAL_Q6_K, w, x, y, n, r, c, 0u, 1u, nullptr);
}
extern "C" esmc_status_t esmc_metal_bench_gemm_mma(
    esmc_metal_quant_t q, const void* w, const float* x, float* y,
    size_t n, size_t r, size_t c, uint32_t wu, uint32_t bi, double* out_eff_gbs) {
    if (!out_eff_gbs) return ESMC_ERR_INVALID_ARG;
    return dispatch_mma(q, w, x, y, n, r, c, wu, bi, out_eff_gbs);
}
