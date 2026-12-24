#ifndef EXACT_SMC_METAL_INTERNAL_HPP
#define EXACT_SMC_METAL_INTERNAL_HPP

#include "exact_smc_metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <mutex>
#include <string>
#include <vector>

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

namespace esmc_metal_internal {

struct GemvParams {
    uint32_t rows;
    uint32_t blocks_per_row;
};

struct FusedQkvParams {
    uint32_t q_rows;
    uint32_t kv_rows;
    uint32_t blocks_per_row;
};

struct GemmParams {
    uint32_t rows;
    uint32_t blocks_per_row;
    uint32_t n_particles;
    uint32_t cols;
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

struct MetalRuntime {
    bool available = false;
    std::string device_name = "none";
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> gemv_pso[4]{nil, nil, nil, nil};
    id<MTLComputePipelineState> gemm_pso[4]{nil, nil, nil, nil};
    id<MTLComputePipelineState> fused_qkv_q8_pso = nil;
    id<MTLComputePipelineState> fused_qkv_q4k_pso = nil;
    id<MTLComputePipelineState> fused_swiglu_q8_pso = nil;
    id<MTLComputePipelineState> fused_swiglu_q4k_pso = nil;
    std::mutex mu;
};

MetalRuntime& get_runtime();

}

#endif
