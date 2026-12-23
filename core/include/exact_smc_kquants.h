#ifndef EXACT_SMC_KQUANTS_H
#define EXACT_SMC_KQUANTS_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_block_q4_K_t {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
} esmc_block_q4_K_t;

typedef struct esmc_block_q6_K_t {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
} esmc_block_q6_K_t;

#ifdef __cplusplus
static_assert(sizeof(esmc_block_q4_K_t) == 144, "block_q4_K must be 144 bytes");
static_assert(sizeof(esmc_block_q6_K_t) == 210, "block_q6_K must be 210 bytes");
#endif

esmc_status_t esmc_gemv_q4_k_scalar(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_gemv_q4_k_mt(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_gemv_q6_k_scalar(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_gemv_q6_k_mt(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

#ifdef __cplusplus
}
#endif

#endif
