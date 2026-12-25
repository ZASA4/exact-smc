#include "exact_smc_ternary.h"
#include "metal_internal.hpp"
#include "metal_ternary_shaders.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>

namespace {

struct TernaryParams { uint32_t rows; uint32_t blocks_per_row; };
struct TernaryPsos { id<MTLComputePipelineState> tq2 = nil; id<MTLComputePipelineState> tq1 = nil; };

TernaryPsos get_ternary_psos() {
    static TernaryPsos psos;
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto& rt = esmc_metal_internal::get_runtime();
        if (!rt.available) return;
        @autoreleasepool {
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:esmc_metal_shaders::kTernaryMslSource];
            id<MTLLibrary> lib = [rt.device newLibraryWithSource:src options:nil error:&err];
            if (!lib || err) return;
            id<MTLFunction> f2 = [lib newFunctionWithName:@"gemv_tq2_0_kernel"];
            id<MTLFunction> f1 = [lib newFunctionWithName:@"gemv_tq1_0_kernel"];
            if (f2) psos.tq2 = [rt.device newComputePipelineStateWithFunction:f2 error:&err];
            if (f1) psos.tq1 = [rt.device newComputePipelineStateWithFunction:f1 error:&err];
        }
    });
    return psos;
}

}

extern "C" esmc_status_t esmc_metal_bench_ternary(
    int is_tq1, const void* weights, const float* x, float* y,
    size_t rows, size_t cols, uint32_t warmup_iters, uint32_t bench_iters, double* out_gbs) {
    if (!weights || !x || !y || !out_gbs || cols == 0 || (cols % 256u) != 0 || bench_iters == 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    auto& rt = esmc_metal_internal::get_runtime();
    const TernaryPsos psos = rt.available ? get_ternary_psos() : TernaryPsos{};
    id<MTLComputePipelineState> pso = is_tq1 ? psos.tq1 : psos.tq2;
    if (!rt.available || !pso) {
        const auto t0 = std::chrono::steady_clock::now();
        esmc_status_t rc = ESMC_OK;
        for (uint32_t i = 0; i < bench_iters; ++i) {
            rc = is_tq1
                ? esmc_gemv_tq1_0_lut_mt(static_cast<const esmc_block_tq1_0_t*>(weights), x, y, rows, cols)
                : esmc_gemv_tq2_0_lut_mt(static_cast<const esmc_block_tq2_0_t*>(weights), x, y, rows, cols);
            if (rc != ESMC_OK) return rc;
        }
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const size_t w_bytes = rows * (cols / 256u) * (is_tq1 ? sizeof(esmc_block_tq1_0_t) : sizeof(esmc_block_tq2_0_t));
        *out_gbs = (dt > 0.0) ? (double(w_bytes) * bench_iters / dt / 1e9) : 0.0;
        return ESMC_OK;
    }
    const size_t blocks = cols / 256u;
    const size_t w_bytes = rows * blocks * (is_tq1 ? 54u : 66u);
    const size_t x_bytes = cols * sizeof(float);
    const size_t y_bytes = rows * sizeof(float);
    std::lock_guard<std::mutex> lk(rt.mu);
    @autoreleasepool {
        const MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> bw = [rt.device newBufferWithLength:std::max<size_t>(w_bytes, 64u) options:opts];
        id<MTLBuffer> bx = [rt.device newBufferWithLength:std::max<size_t>(x_bytes, 64u) options:opts];
        id<MTLBuffer> by = [rt.device newBufferWithLength:std::max<size_t>(y_bytes, 64u) options:opts];
        if (!bw || !bx || !by) return ESMC_ERR_OUT_OF_MEMORY;
        std::memcpy([bw contents], weights, w_bytes);
        std::memcpy([bx contents], x, x_bytes);
        TernaryParams tp{static_cast<uint32_t>(rows), static_cast<uint32_t>(blocks)};
        const MTLSize grid = MTLSizeMake((rows + 3u) / 4u, 1, 1);
        const MTLSize tg = MTLSizeMake(128, 1, 1);
        auto run = [&](uint32_t iters, double* out_dt) -> esmc_status_t {
            id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bw offset:0 atIndex:0];
            [enc setBuffer:bx offset:0 atIndex:1];
            [enc setBuffer:by offset:0 atIndex:2];
            [enc setBytes:&tp length:sizeof(tp) atIndex:3];
            for (uint32_t i = 0; i < iters; ++i) [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
            const auto t0 = std::chrono::steady_clock::now();
            [cmd commit]; [cmd waitUntilCompleted];
            const auto t1 = std::chrono::steady_clock::now();
            if ([cmd status] != MTLCommandBufferStatusCompleted) return ESMC_ERR_NUMERICAL;
            if (out_dt) {
                const double gdt = [cmd GPUEndTime] - [cmd GPUStartTime];
                *out_dt = (gdt > 0.0) ? gdt : std::chrono::duration<double>(t1 - t0).count();
            }
            return ESMC_OK;
        };
        if (warmup_iters > 0 && run(std::max(warmup_iters, 16u), nullptr) != ESMC_OK) return ESMC_ERR_NUMERICAL;
        double dt = 0.0;
        if (run(bench_iters, &dt) != ESMC_OK) return ESMC_ERR_NUMERICAL;
        std::memcpy(y, [by contents], y_bytes);
        *out_gbs = (dt > 0.0) ? (double(w_bytes) * bench_iters / dt / 1e9) : 0.0;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_metal_gemv_tq2_0(
    const esmc_block_tq2_0_t* w, const float* x, float* y, size_t r, size_t c) {
    double gbs = 0.0;
    return esmc_metal_bench_ternary(0, w, x, y, r, c, 0u, 1u, &gbs);
}

extern "C" esmc_status_t esmc_metal_gemv_tq1_0(
    const esmc_block_tq1_0_t* w, const float* x, float* y, size_t r, size_t c) {
    double gbs = 0.0;
    return esmc_metal_bench_ternary(1, w, x, y, r, c, 0u, 1u, &gbs);
}
