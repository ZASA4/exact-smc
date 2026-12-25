#ifndef EXACT_SMC_METAL_FLASH_PSOS_HPP
#define EXACT_SMC_METAL_FLASH_PSOS_HPP

#include "metal_flash_mma_shaders.h"
#include "metal_internal.hpp"
#include "metal_shaders_flash.h"

#include <mutex>

namespace esmc_flash_metal_internal {

struct FlashPsos {
    id<MTLComputePipelineState> part = nil;
    id<MTLComputePipelineState> mma_part = nil;
    id<MTLComputePipelineState> reduce = nil;
};

inline FlashPsos get_flash_psos() {
    static FlashPsos psos;
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto& rt = esmc_metal_internal::get_runtime();
        if (!rt.available) return;
        @autoreleasepool {
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:esmc_metal_shaders::kFlashMslSource];
            id<MTLLibrary> lib = [rt.device newLibraryWithSource:src options:nil error:&err];
            if (lib && !err) {
                id<MTLFunction> fp = [lib newFunctionWithName:@"flash_decode_splitk_part_kernel"];
                id<MTLFunction> fr = [lib newFunctionWithName:@"flash_decode_splitk_reduce_kernel"];
                if (fp && fr) {
                    psos.part = [rt.device newComputePipelineStateWithFunction:fp error:&err];
                    psos.reduce = [rt.device newComputePipelineStateWithFunction:fr error:&err];
                }
            }
            NSError* err2 = nil;
            NSString* msrc = [NSString stringWithUTF8String:esmc_metal_shaders::kFlashMmaMslSource];
            id<MTLLibrary> mlib = [rt.device newLibraryWithSource:msrc options:nil error:&err2];
            if (mlib && !err2) {
                id<MTLFunction> fm = [mlib newFunctionWithName:@"flash_decode_mma_part_kernel"];
                if (fm) psos.mma_part = [rt.device newComputePipelineStateWithFunction:fm error:&err2];
            }
        }
    });
    return psos;
}

}

#endif
