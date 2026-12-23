#ifndef EXACT_SMC_METAL_H
#define EXACT_SMC_METAL_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

int esmc_metal_available(void);

esmc_status_t esmc_metal_device_name(char* out_buf, size_t buf_cap);

esmc_status_t esmc_metal_gemv_q8_0(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_gemv_q4_0(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

#ifdef __cplusplus
}
#endif

#endif
