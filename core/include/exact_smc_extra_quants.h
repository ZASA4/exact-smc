#ifndef EXACT_SMC_EXTRA_QUANTS_H
#define EXACT_SMC_EXTRA_QUANTS_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_block_q5_0_t {
    uint16_t d;
    uint8_t qh[4];
    uint8_t qs[16];
} esmc_block_q5_0_t;

typedef struct esmc_block_q5_K_t {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
} esmc_block_q5_K_t;

#ifdef __cplusplus
static_assert(sizeof(esmc_block_q5_0_t) == 22, "block_q5_0 must be 22 bytes");
static_assert(sizeof(esmc_block_q5_K_t) == 176, "block_q5_K must be 176 bytes");
#endif

esmc_status_t esmc_gemv_q5_0_scalar(
    const void* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gemv_q5_0_mt(
    const void* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gemm_q5_0(
    const void* weights, const float* x, float* y, size_t n_particles, size_t rows, size_t cols);

esmc_status_t esmc_gemv_q5_k_scalar(
    const void* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gemv_q5_k_mt(
    const void* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gemm_q5_k(
    const void* weights, const float* x, float* y, size_t n_particles, size_t rows, size_t cols);

esmc_status_t esmc_gemv_f16_scalar(
    const uint16_t* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gemv_f16_mt(
    const uint16_t* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gemm_f16(
    const uint16_t* weights, const float* x, float* y, size_t n_particles, size_t rows, size_t cols);

#ifdef __cplusplus
}
#endif

#endif
