#include "metal_internal.hpp"
#include "metal_shaders.h"

#include <algorithm>
#include <cstring>
#include <string>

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
            combined += esmc_metal_shaders::kBasicGemmMslSource;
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
