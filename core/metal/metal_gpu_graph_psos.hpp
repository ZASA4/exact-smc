#ifndef EXACT_SMC_METAL_GPU_GRAPH_PSOS_HPP
#define EXACT_SMC_METAL_GPU_GRAPH_PSOS_HPP

#include "metal_gpu_graph_shaders.h"
#include "metal_internal.hpp"

#include <mutex>

namespace esmc_gpu_graph_psos {

struct GraphPsos {
    bool ready = false;
    id<MTLComputePipelineState> rms = nil, gemv = nil, rope_kv = nil;
    id<MTLComputePipelineState> attn = nil, add = nil, swiglu = nil, logit_lz = nil;
};

inline GraphPsos& get_graph_psos() {
    static GraphPsos ps;
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto& rt = esmc_metal_internal::get_runtime();
        if (!rt.available) return;
        @autoreleasepool {
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:esmc_metal_shaders::kGpuGraphMslSource];
            id<MTLLibrary> lib = [rt.device newLibraryWithSource:src options:nil error:&err];
            if (!lib || err) return;
            auto load = [&](NSString* n, __strong id<MTLComputePipelineState>& out) {
                id<MTLFunction> fn = [lib newFunctionWithName:n];
                if (!fn) return false;
                out = [rt.device newComputePipelineStateWithFunction:fn error:&err];
                return out != nil && err == nil;
            };
            ps.ready = load(@"graph_rmsnorm", ps.rms) && load(@"graph_q8_gemv", ps.gemv) &&
                       load(@"graph_rope_kv_append", ps.rope_kv) && load(@"graph_gqa_attn", ps.attn) &&
                       load(@"graph_residual_add", ps.add) && load(@"graph_swiglu_mul", ps.swiglu) &&
                       load(@"graph_logit_mask_logz", ps.logit_lz);
        }
    });
    return ps;
}

}

#endif
