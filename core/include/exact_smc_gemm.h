#ifndef EXACT_SMC_GEMM_H
#define EXACT_SMC_GEMM_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

esmc_status_t esmc_gemm_f32(
    const float* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols);

esmc_status_t esmc_gemm_q8_0(
    const void* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols);

esmc_status_t esmc_gemm_q4_0(
    const void* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols);

esmc_status_t esmc_gemm_q4_k(
    const void* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols);

esmc_status_t esmc_gemm_q6_k(
    const void* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols);

#ifdef __cplusplus
}
#endif

#endif
