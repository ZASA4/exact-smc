#include "metal_internal.hpp"
#include "exact_smc_gguf.h"
#include "exact_smc_kquants.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

inline esmc_status_t cpu_fused_qkv(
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

inline esmc_status_t cpu_fused_swiglu(
    esmc_metal_quant_t q, const void* wg, const void* wu,
    const float* x, float* out_y, size_t rows, size_t cols) {
    if (!wg || !wu || !x || !out_y || rows == 0) return ESMC_ERR_INVALID_ARG;
    auto fn = (q == ESMC_METAL_Q4_K) ? esmc_gemv_q4_k_mt : esmc_gemv_q8_0_mt;
    std::vector<float> g(rows), u(rows);
    esmc_status_t rc = fn(wg, x, g.data(), rows, cols);
    if (rc != ESMC_OK) return rc;
    rc = fn(wu, x, u.data(), rows, cols);
    if (rc != ESMC_OK) return rc;
    for (size_t i = 0; i < rows; ++i) out_y[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
    return ESMC_OK;
}

esmc_status_t dispatch_qkv(
    esmc_metal_quant_t q, const void* wq, const void* wk, const void* wv,
    const float* x, float* oq, float* ok, float* ov, size_t qr, size_t kvr, size_t cols) {
    if (!wq || !wk || !wv || !x || !oq || !ok || !ov || qr == 0 || kvr == 0) return ESMC_ERR_INVALID_ARG;
    size_t be = 0, bb = 0;
    if (!esmc_metal_internal::quant_geometry(q, cols, &be, &bb)) return ESMC_ERR_INVALID_ARG;
    auto& rt = esmc_metal_internal::get_runtime();
    if (!rt.available) return cpu_fused_qkv(q, wq, wk, wv, x, oq, ok, ov, qr, kvr, cols);
    const size_t blocks = cols / be;
    const size_t q_bytes = qr * blocks * bb, kv_bytes = kvr * blocks * bb;
    const size_t x_bytes = cols * sizeof(float);
    const size_t oq_bytes = qr * sizeof(float), okv_bytes = kvr * sizeof(float);
    @autoreleasepool {
        const MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> bq = [rt.device newBufferWithLength:std::max<size_t>(64, q_bytes) options:opts];
        id<MTLBuffer> bk = [rt.device newBufferWithLength:std::max<size_t>(64, kv_bytes) options:opts];
        id<MTLBuffer> bv = [rt.device newBufferWithLength:std::max<size_t>(64, kv_bytes) options:opts];
        id<MTLBuffer> bx = [rt.device newBufferWithLength:std::max<size_t>(64, x_bytes) options:opts];
        id<MTLBuffer> boq = [rt.device newBufferWithLength:std::max<size_t>(64, oq_bytes) options:opts];
        id<MTLBuffer> bok = [rt.device newBufferWithLength:std::max<size_t>(64, okv_bytes) options:opts];
        id<MTLBuffer> bov = [rt.device newBufferWithLength:std::max<size_t>(64, okv_bytes) options:opts];
        if (!bq || !bk || !bv || !bx || !boq || !bok || !bov) return ESMC_ERR_OUT_OF_MEMORY;
        std::memcpy([bq contents], wq, q_bytes);
        std::memcpy([bk contents], wk, kv_bytes);
        std::memcpy([bv contents], wv, kv_bytes);
        std::memcpy([bx contents], x, x_bytes);
        esmc_metal_internal::FusedQkvParams params{
            static_cast<uint32_t>(qr), static_cast<uint32_t>(kvr), static_cast<uint32_t>(blocks)};
        id<MTLComputePipelineState> pso = (q == ESMC_METAL_Q4_K) ? rt.fused_qkv_q4k_pso : rt.fused_qkv_q8_pso;
        std::lock_guard<std::mutex> lk(rt.mu);
        id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk offset:0 atIndex:1];
        [enc setBuffer:bv offset:0 atIndex:2];
        [enc setBuffer:bx offset:0 atIndex:3];
        [enc setBuffer:boq offset:0 atIndex:4];
        [enc setBuffer:bok offset:0 atIndex:5];
        [enc setBuffer:bov offset:0 atIndex:6];
        [enc setBytes:&params length:sizeof(params) atIndex:7];
        const NSUInteger max_r = static_cast<NSUInteger>(std::max(qr, kvr));
        [enc dispatchThreadgroups:MTLSizeMake((max_r + 1u) / 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return ESMC_ERR_NUMERICAL;
        std::memcpy(oq, [boq contents], oq_bytes);
        std::memcpy(ok, [bok contents], okv_bytes);
        std::memcpy(ov, [bov contents], okv_bytes);
        return ESMC_OK;
    }
}

esmc_status_t dispatch_swiglu(
    esmc_metal_quant_t q, const void* wg, const void* wu, const float* x, float* out_y,
    size_t rows, size_t cols, uint32_t warmup_iters, uint32_t bench_iters, double* out_gbs) {
    if (!wg || !wu || !x || !out_y || rows == 0 || bench_iters == 0) return ESMC_ERR_INVALID_ARG;
    size_t be = 0, bb = 0;
    if (!esmc_metal_internal::quant_geometry(q, cols, &be, &bb)) return ESMC_ERR_INVALID_ARG;
    const size_t blocks = cols / be;
    const size_t w_bytes = rows * blocks * bb;
    auto& rt = esmc_metal_internal::get_runtime();
    if (!rt.available) {
        for (uint32_t i = 0; i < warmup_iters; ++i) cpu_fused_swiglu(q, wg, wu, x, out_y, rows, cols);
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < bench_iters; ++i) {
            const esmc_status_t rc = cpu_fused_swiglu(q, wg, wu, x, out_y, rows, cols);
            if (rc != ESMC_OK) return rc;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (out_gbs) {
            const double secs = std::chrono::duration<double>(t1 - t0).count();
            *out_gbs = secs > 0.0 ? (2.0 * double(w_bytes) * bench_iters / secs / 1e9) : 0.0;
        }
        return ESMC_OK;
    }
    const size_t x_bytes = cols * sizeof(float), y_bytes = rows * sizeof(float);
    @autoreleasepool {
        const MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> bg = [rt.device newBufferWithLength:std::max<size_t>(64, w_bytes) options:opts];
        id<MTLBuffer> bu = [rt.device newBufferWithLength:std::max<size_t>(64, w_bytes) options:opts];
        id<MTLBuffer> bx = [rt.device newBufferWithLength:std::max<size_t>(64, x_bytes) options:opts];
        id<MTLBuffer> by = [rt.device newBufferWithLength:std::max<size_t>(64, y_bytes) options:opts];
        if (!bg || !bu || !bx || !by) return ESMC_ERR_OUT_OF_MEMORY;
        std::memcpy([bg contents], wg, w_bytes);
        std::memcpy([bu contents], wu, w_bytes);
        std::memcpy([bx contents], x, x_bytes);
        esmc_metal_internal::GemvParams params{static_cast<uint32_t>(rows), static_cast<uint32_t>(blocks)};
        id<MTLComputePipelineState> pso = (q == ESMC_METAL_Q4_K) ? rt.fused_swiglu_q4k_pso : rt.fused_swiglu_q8_pso;
        auto run_n = [&](uint32_t n, double* out_secs) -> esmc_status_t {
            std::lock_guard<std::mutex> lk(rt.mu);
            id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bg offset:0 atIndex:0];
            [enc setBuffer:bu offset:0 atIndex:1];
            [enc setBuffer:bx offset:0 atIndex:2];
            [enc setBuffer:by offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            const NSUInteger num_tgs = static_cast<NSUInteger>((rows + 3u) / 4u);
            for (uint32_t i = 0; i < n; ++i) {
                [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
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
        std::memcpy(out_y, [by contents], y_bytes);
        if (out_gbs) {
            *out_gbs = secs > 0.0 ? (2.0 * double(w_bytes) * bench_iters / secs / 1e9) : 0.0;
        }
        return ESMC_OK;
    }
}

}

extern "C" esmc_status_t esmc_metal_gemv_fused_qkv_q8_0(
    const void* wq, const void* wk, const void* wv, const float* x,
    float* oq, float* ok, float* ov, size_t qr, size_t kvr, size_t cols) {
    return dispatch_qkv(ESMC_METAL_Q8_0, wq, wk, wv, x, oq, ok, ov, qr, kvr, cols);
}
extern "C" esmc_status_t esmc_metal_gemv_fused_qkv_q4_k(
    const void* wq, const void* wk, const void* wv, const float* x,
    float* oq, float* ok, float* ov, size_t qr, size_t kvr, size_t cols) {
    return dispatch_qkv(ESMC_METAL_Q4_K, wq, wk, wv, x, oq, ok, ov, qr, kvr, cols);
}
extern "C" esmc_status_t esmc_metal_gemv_fused_swiglu_q8_0(
    const void* wg, const void* wu, const float* x, float* out_y, size_t rows, size_t cols) {
    return dispatch_swiglu(ESMC_METAL_Q8_0, wg, wu, x, out_y, rows, cols, 0u, 1u, nullptr);
}
extern "C" esmc_status_t esmc_metal_gemv_fused_swiglu_q4_k(
    const void* wg, const void* wu, const float* x, float* out_y, size_t rows, size_t cols) {
    return dispatch_swiglu(ESMC_METAL_Q4_K, wg, wu, x, out_y, rows, cols, 0u, 1u, nullptr);
}
extern "C" esmc_status_t esmc_metal_bench_fused_swiglu(
    esmc_metal_quant_t q, const void* wg, const void* wu, const float* x, float* out_y,
    size_t rows, size_t cols, uint32_t warmup_iters, uint32_t bench_iters, double* out_gbs) {
    if (!out_gbs || (q != ESMC_METAL_Q8_0 && q != ESMC_METAL_Q4_K)) return ESMC_ERR_INVALID_ARG;
    return dispatch_swiglu(q, wg, wu, x, out_y, rows, cols, warmup_iters, bench_iters, out_gbs);
}
