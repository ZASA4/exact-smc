#include "exact_smc_metal.h"
#include "exact_smc_gguf.h"
#include "exact_smc_kquants.h"
#include "metal_shaders.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

struct GemvParams {
    uint32_t rows;
    uint32_t blocks_per_row;
};

inline bool quant_geometry(
    esmc_metal_quant_t q, size_t cols, size_t* out_block_elems, size_t* out_block_bytes) {
    switch (q) {
        case ESMC_METAL_Q8_0:
            *out_block_elems = 32u;
            *out_block_bytes = 34u;
            break;
        case ESMC_METAL_Q4_0:
            *out_block_elems = 32u;
            *out_block_bytes = 18u;
            break;
        case ESMC_METAL_Q4_K:
            *out_block_elems = 256u;
            *out_block_bytes = 144u;
            break;
        case ESMC_METAL_Q6_K:
            *out_block_elems = 256u;
            *out_block_bytes = 210u;
            break;
        default:
            return false;
    }
    return cols > 0 && (cols % *out_block_elems) == 0;
}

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

struct MetalRuntime {
    bool available = false;
    std::string device_name = "none";
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso[4]{nil, nil, nil, nil};
    std::mutex mu;

    MetalRuntime() {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) return;
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:esmc_metal_shaders::kGemvMslSource];
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
            if (lib == nil || err != nil) return;
            NSString* names[4] = {
                @"gemv_q8_0_kernel",
                @"gemv_q4_0_kernel",
                @"gemv_q4_k_kernel",
                @"gemv_q6_k_kernel"
            };
            for (int i = 0; i < 4; ++i) {
                id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
                if (fn == nil) return;
                pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
                if (pso[i] == nil || err != nil) return;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q == nil) return;
            device = dev;
            queue = q;
            NSString* name = [dev name];
            device_name = (name != nil) ? [name UTF8String] : "apple-metal";
            available = true;
        }
    }
};

MetalRuntime& runtime() {
    static MetalRuntime rt;
    return rt;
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
    return runtime().available ? 1 : 0;
}

extern "C" esmc_status_t esmc_metal_device_name(char* out_buf, size_t buf_cap) {
    if (!out_buf || buf_cap == 0) return ESMC_ERR_INVALID_ARG;
    const std::string& name = runtime().device_name;
    const size_t n = std::min(name.size(), buf_cap - 1u);
    std::memcpy(out_buf, name.data(), n);
    out_buf[n] = '\0';
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_metal_ctx_create(
    esmc_metal_quant_t quant, size_t rows, size_t cols, esmc_metal_ctx_t** out_ctx) {
    if (!out_ctx || rows == 0) return ESMC_ERR_INVALID_ARG;
    size_t block_elems = 0, block_bytes = 0;
    if (!quant_geometry(quant, cols, &block_elems, &block_bytes)) return ESMC_ERR_INVALID_ARG;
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

    MetalRuntime& rt = runtime();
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

extern "C" void esmc_metal_ctx_destroy(esmc_metal_ctx_t* ctx) {
    delete ctx;
}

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

extern "C" esmc_status_t esmc_metal_ctx_dispatch(esmc_metal_ctx_t* ctx, uint32_t repeat_count) {
    if (!ctx || repeat_count == 0) return ESMC_ERR_INVALID_ARG;
    if (!ctx->use_gpu) {
        for (uint32_t i = 0; i < repeat_count; ++i) {
            const esmc_status_t rc = cpu_fallback_gemv(
                ctx->quant, ctx->cpu_w.data(), ctx->cpu_x.data(),
                ctx->cpu_y.data(), ctx->rows, ctx->cols);
            if (rc != ESMC_OK) return rc;
        }
        return ESMC_OK;
    }
    MetalRuntime& rt = runtime();
    std::lock_guard<std::mutex> lk(rt.mu);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
        if (cmd == nil) return ESMC_ERR_OUT_OF_MEMORY;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (enc == nil) return ESMC_ERR_OUT_OF_MEMORY;
        GemvParams params{static_cast<uint32_t>(ctx->rows), static_cast<uint32_t>(ctx->blocks)};
        [enc setComputePipelineState:rt.pso[static_cast<int>(ctx->quant)]];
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
        [cmd commit];
        [cmd waitUntilCompleted];
        return ([cmd status] == MTLCommandBufferStatusCompleted) ? ESMC_OK : ESMC_ERR_NUMERICAL;
    }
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
    if (warmup_iters > 0) {
        rc = esmc_metal_ctx_dispatch(ctx, warmup_iters);
        if (rc != ESMC_OK) { esmc_metal_ctx_destroy(ctx); return rc; }
    }
    const auto t0 = std::chrono::steady_clock::now();
    rc = esmc_metal_ctx_dispatch(ctx, bench_iters);
    const auto t1 = std::chrono::steady_clock::now();
    if (rc == ESMC_OK) {
        std::memcpy(y, esmc_metal_ctx_y_ptr(ctx), rows * sizeof(float));
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        *out_gbs = (secs > 0.0) ? (static_cast<double>(ctx->w_bytes) * bench_iters / secs / 1e9) : 0.0;
    }
    esmc_metal_ctx_destroy(ctx);
    return rc;
}

namespace {
esmc_status_t oneshot_gemv(
    esmc_metal_quant_t q, const void* w, const float* x, float* y, size_t rows, size_t cols) {
    if (!w || !x || !y) return ESMC_ERR_INVALID_ARG;
    size_t block_elems = 0, block_bytes = 0;
    if (!quant_geometry(q, cols, &block_elems, &block_bytes)) return ESMC_ERR_INVALID_ARG;
    if (rows == 0) return ESMC_OK;
    if (!runtime().available) return cpu_fallback_gemv(q, w, x, y, rows, cols);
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
