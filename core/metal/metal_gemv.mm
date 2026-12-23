#include "exact_smc_metal.h"
#include "exact_smc_gguf.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>

namespace {

constexpr const char* kGemvMslSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct GemvParams {
    uint rows;
    uint blocks_per_row;
};

kernel void gemv_q8_0_kernel(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= params.rows) return;
    const uint blocks = params.blocks_per_row;
    const device uchar* row_ptr = weights + (ulong(row) * ulong(blocks) * 34ul);
    float acc = 0.0f;
    for (uint b = lane_id; b < blocks; b += 32u) {
        const device uchar* blk = row_ptr + (ulong(b) * 34ul);
        const ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);
        const float d = float(as_type<half>(d_bits));
        const device char* qs = reinterpret_cast<const device char*>(blk + 2);
        const device float* xb = x + (ulong(b) * 32ul);
        float bsum = 0.0f;
        for (uint j = 0; j < 32u; ++j) {
            bsum = fma(float(qs[j]), xb[j], bsum);
        }
        acc = fma(d, bsum, acc);
    }
    const float sum = simd_sum(acc);
    if (lane_id == 0u) {
        y[row] = sum;
    }
}

kernel void gemv_q4_0_kernel(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]) {
    const uint row = tg_id * 4u + simd_id;
    if (row >= params.rows) return;
    const uint blocks = params.blocks_per_row;
    const device uchar* row_ptr = weights + (ulong(row) * ulong(blocks) * 18ul);
    float acc = 0.0f;
    for (uint b = lane_id; b < blocks; b += 32u) {
        const device uchar* blk = row_ptr + (ulong(b) * 18ul);
        const ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8);
        const float d = float(as_type<half>(d_bits));
        const device uchar* qs = blk + 2;
        const device float* xb = x + (ulong(b) * 32ul);
        float bsum = 0.0f;
        for (uint j = 0; j < 16u; ++j) {
            const uchar q = qs[j];
            const float lo = float(int(q & 0x0Fu) - 8);
            const float hi = float(int(q >> 4) - 8);
            bsum = fma(lo, xb[j], bsum);
            bsum = fma(hi, xb[j + 16u], bsum);
        }
        acc = fma(d, bsum, acc);
    }
    const float sum = simd_sum(acc);
    if (lane_id == 0u) {
        y[row] = sum;
    }
}
)MSL";

struct GemvParams {
    uint32_t rows;
    uint32_t blocks_per_row;
};

struct MetalContext {
    bool available = false;
    std::string device_name = "none";
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_q8 = nil;
    id<MTLComputePipelineState> pso_q4 = nil;
    id<MTLBuffer> buf_w = nil;
    id<MTLBuffer> buf_x = nil;
    id<MTLBuffer> buf_y = nil;
    size_t cap_w = 0;
    size_t cap_x = 0;
    size_t cap_y = 0;
    std::mutex mu;

    MetalContext() {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                return;
            }
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:kGemvMslSource];
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
            if (lib == nil || err != nil) {
                return;
            }
            id<MTLFunction> fn_q8 = [lib newFunctionWithName:@"gemv_q8_0_kernel"];
            id<MTLFunction> fn_q4 = [lib newFunctionWithName:@"gemv_q4_0_kernel"];
            if (fn_q8 == nil || fn_q4 == nil) {
                return;
            }
            id<MTLComputePipelineState> p8 = [dev newComputePipelineStateWithFunction:fn_q8 error:&err];
            if (p8 == nil || err != nil) {
                return;
            }
            id<MTLComputePipelineState> p4 = [dev newComputePipelineStateWithFunction:fn_q4 error:&err];
            if (p4 == nil || err != nil) {
                return;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q == nil) {
                return;
            }
            device = dev;
            queue = q;
            pso_q8 = p8;
            pso_q4 = p4;
            NSString* name = [dev name];
            if (name != nil) {
                device_name = [name UTF8String];
            } else {
                device_name = "apple-metal";
            }
            available = true;
        }
    }

    bool ensure_buffer(id<MTLBuffer> __strong* slot, size_t* cap, size_t needed) {
        if (*slot != nil && *cap >= needed) {
            return true;
        }
        const size_t alloc_sz = std::max(needed, static_cast<size_t>(4096u));
        id<MTLBuffer> b = [device newBufferWithLength:alloc_sz
                                              options:MTLResourceStorageModeShared];
        if (b == nil) {
            return false;
        }
        *slot = b;
        *cap = alloc_sz;
        return true;
    }

    esmc_status_t dispatch_gemv(
        bool is_q8,
        const void* weights,
        const float* x,
        float* y,
        size_t rows,
        size_t cols) {
        if (!weights || !x || !y || cols == 0 || (cols % 32u) != 0) {
            return ESMC_ERR_INVALID_ARG;
        }
        if (rows == 0) return ESMC_OK;
        if (!available) {
            return is_q8 ? esmc_gemv_q8_0_mt(weights, x, y, rows, cols)
                         : esmc_gemv_q4_0_mt(weights, x, y, rows, cols);
        }
        const size_t blocks = cols / 32u;
        const size_t block_bytes = is_q8 ? 34u : 18u;
        const size_t w_bytes = rows * blocks * block_bytes;
        const size_t x_bytes = cols * sizeof(float);
        const size_t y_bytes = rows * sizeof(float);

        std::lock_guard<std::mutex> lk(mu);
        @autoreleasepool {
            if (!ensure_buffer(&buf_w, &cap_w, w_bytes) ||
                !ensure_buffer(&buf_x, &cap_x, x_bytes) ||
                !ensure_buffer(&buf_y, &cap_y, y_bytes)) {
                return ESMC_ERR_OUT_OF_MEMORY;
            }
            std::memcpy([buf_w contents], weights, w_bytes);
            std::memcpy([buf_x contents], x, x_bytes);

            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            if (cmd == nil) return ESMC_ERR_OUT_OF_MEMORY;
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (enc == nil) return ESMC_ERR_OUT_OF_MEMORY;

            GemvParams params{static_cast<uint32_t>(rows), static_cast<uint32_t>(blocks)};
            [enc setComputePipelineState:(is_q8 ? pso_q8 : pso_q4)];
            [enc setBuffer:buf_w offset:0 atIndex:0];
            [enc setBuffer:buf_x offset:0 atIndex:1];
            [enc setBuffer:buf_y offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];

            const NSUInteger num_tgs = static_cast<NSUInteger>((rows + 3u) / 4u);
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if ([cmd status] != MTLCommandBufferStatusCompleted) {
                return ESMC_ERR_NUMERICAL;
            }
            std::memcpy(y, [buf_y contents], y_bytes);
            return ESMC_OK;
        }
    }
};

MetalContext& metal_ctx() {
    static MetalContext ctx;
    return ctx;
}

}

extern "C" int esmc_metal_available(void) {
    return metal_ctx().available ? 1 : 0;
}

extern "C" esmc_status_t esmc_metal_device_name(char* out_buf, size_t buf_cap) {
    if (!out_buf || buf_cap == 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    const std::string& name = metal_ctx().device_name;
    const size_t n = std::min(name.size(), buf_cap - 1u);
    std::memcpy(out_buf, name.data(), n);
    out_buf[n] = '\0';
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_metal_gemv_q8_0(
    const void* weights, const float* x, float* y, size_t rows, size_t cols) {
    return metal_ctx().dispatch_gemv(true, weights, x, y, rows, cols);
}

extern "C" esmc_status_t esmc_metal_gemv_q4_0(
    const void* weights, const float* x, float* y, size_t rows, size_t cols) {
    return metal_ctx().dispatch_gemv(false, weights, x, y, rows, cols);
}
