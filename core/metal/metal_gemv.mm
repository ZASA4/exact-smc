#include "metal_internal.hpp"
#include "exact_smc_gguf.h"
#include "exact_smc_kquants.h"
#include "metal_shaders.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

namespace esmc_metal_internal {

MetalRuntime& get_runtime() {
    static MetalRuntime rt;
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) return;
            NSError* err = nil;
            std::string combined = esmc_metal_shaders::kBasicMslSource;
            combined += "\n";
            combined += esmc_metal_shaders::kKquantMslSource;
            combined += "\n";
            combined += esmc_metal_shaders::kFusedMslSource;
            NSString* src = [NSString stringWithUTF8String:combined.c_str()];
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
            if (lib == nil || err != nil) return;
            NSString* gemv_names[4] = {
                @"gemv_q8_0_kernel",
                @"gemv_q4_0_kernel",
                @"gemv_q4_k_kernel",
                @"gemv_q6_k_kernel"
            };
            NSString* gemm_names[4] = {
                @"gemm_q8_0_batch",
                @"gemm_q4_0_batch",
                @"gemm_q4_k_batch",
                @"gemm_q6_k_batch"
            };
            for (int i = 0; i < 4; ++i) {
                id<MTLFunction> fn_v = [lib newFunctionWithName:gemv_names[i]];
                if (fn_v == nil) return;
                rt.gemv_pso[i] = [dev newComputePipelineStateWithFunction:fn_v error:&err];
                if (rt.gemv_pso[i] == nil || err != nil) return;
                id<MTLFunction> fn_m = [lib newFunctionWithName:gemm_names[i]];
                if (fn_m == nil) return;
                rt.gemm_pso[i] = [dev newComputePipelineStateWithFunction:fn_m error:&err];
                if (rt.gemm_pso[i] == nil || err != nil) return;
            }
            auto load_pso = [&](NSString* fn_name, __strong id<MTLComputePipelineState>& out_pso) -> bool {
                id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
                if (fn == nil) return false;
                out_pso = [dev newComputePipelineStateWithFunction:fn error:&err];
                return out_pso != nil && err == nil;
            };
            if (!load_pso(@"gemv_fused_qkv_q8_0", rt.fused_qkv_q8_pso) ||
                !load_pso(@"gemv_fused_qkv_q4_k", rt.fused_qkv_q4k_pso) ||
                !load_pso(@"gemv_fused_swiglu_q8_0", rt.fused_swiglu_q8_pso) ||
                !load_pso(@"gemv_fused_swiglu_q4_k", rt.fused_swiglu_q4k_pso)) {
                return;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q == nil) return;
            rt.device = dev;
            rt.queue = q;
            NSString* name = [dev name];
            rt.device_name = (name != nil) ? [name UTF8String] : "apple-metal";
            rt.available = true;
        }
    });
    return rt;
}

}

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

}

struct esmc_metal_ctx_t {
    esmc_metal_quant_t quant = ESMC_METAL_Q8_0;
    size_t rows = 0;
    size_t cols = 0;
    size_t blocks = 0;
    size_t w_bytes = 0;
    bool use_gpu = false;
    id<MTLBuffer> buf_w = nil;
    id<MTLBuffer> buf_x = nil;
    id<MTLBuffer> buf_y = nil;
    std::vector<uint8_t> cpu_w;
    std::vector<float> cpu_x;
    std::vector<float> cpu_y;
};

extern "C" int esmc_metal_available(void) {
    return esmc_metal_internal::get_runtime().available ? 1 : 0;
}

extern "C" esmc_status_t esmc_metal_device_name(char* out_buf, size_t buf_cap) {
    if (!out_buf || buf_cap == 0) return ESMC_ERR_INVALID_ARG;
    const std::string& name = esmc_metal_internal::get_runtime().device_name;
    const size_t n = std::min(name.size(), buf_cap - 1u);
    std::memcpy(out_buf, name.data(), n);
    out_buf[n] = '\0';
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_metal_ctx_create(
    esmc_metal_quant_t quant, size_t rows, size_t cols, esmc_metal_ctx_t** out_ctx) {
    if (!out_ctx || rows == 0) return ESMC_ERR_INVALID_ARG;
    size_t block_elems = 0, block_bytes = 0;
    if (!esmc_metal_internal::quant_geometry(quant, cols, &block_elems, &block_bytes)) {
        return ESMC_ERR_INVALID_ARG;
    }
    const size_t blocks = cols / block_elems;
    const size_t w_bytes = rows * blocks * block_bytes;
    const size_t x_bytes = cols * sizeof(float);
    const size_t y_bytes = rows * sizeof(float);

    auto* ctx = new esmc_metal_ctx_t();
    ctx->quant = quant;
    ctx->rows = rows;
    ctx->cols = cols;
    ctx->blocks = blocks;
    ctx->w_bytes = w_bytes;

    auto& rt = esmc_metal_internal::get_runtime();
    if (rt.available) {
        @autoreleasepool {
            const MTLResourceOptions opts = MTLResourceStorageModeShared;
            ctx->buf_w = [rt.device newBufferWithLength:std::max(w_bytes, size_t{64}) options:opts];
            ctx->buf_x = [rt.device newBufferWithLength:std::max(x_bytes, size_t{64}) options:opts];
            ctx->buf_y = [rt.device newBufferWithLength:std::max(y_bytes, size_t{64}) options:opts];
            if (ctx->buf_w == nil || ctx->buf_x == nil || ctx->buf_y == nil) {
                delete ctx;
                return ESMC_ERR_OUT_OF_MEMORY;
            }
            ctx->use_gpu = true;
        }
    } else {
        ctx->cpu_w.assign(w_bytes, 0u);
        ctx->cpu_x.assign(cols, 0.0f);
        ctx->cpu_y.assign(rows, 0.0f);
    }
    *out_ctx = ctx;
    return ESMC_OK;
}

extern "C" void esmc_metal_ctx_destroy(esmc_metal_ctx_t* ctx) { delete ctx; }

extern "C" void* esmc_metal_ctx_weights_ptr(esmc_metal_ctx_t* ctx) {
    if (!ctx) return nullptr;
    return ctx->use_gpu ? [ctx->buf_w contents] : ctx->cpu_w.data();
}

extern "C" float* esmc_metal_ctx_x_ptr(esmc_metal_ctx_t* ctx) {
    if (!ctx) return nullptr;
    return ctx->use_gpu ? static_cast<float*>([ctx->buf_x contents]) : ctx->cpu_x.data();
}

extern "C" float* esmc_metal_ctx_y_ptr(esmc_metal_ctx_t* ctx) {
    if (!ctx) return nullptr;
    return ctx->use_gpu ? static_cast<float*>([ctx->buf_y contents]) : ctx->cpu_y.data();
}

static esmc_status_t dispatch_gemv_timed(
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
        const NSUInteger num_tgs = static_cast<NSUInteger>((ctx->rows + 3u) / 4u);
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

namespace {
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
