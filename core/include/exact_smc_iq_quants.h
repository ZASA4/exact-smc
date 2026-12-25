#ifndef EXACT_SMC_IQ_QUANTS_H
#define EXACT_SMC_IQ_QUANTS_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_block_q2_K_t {
    uint8_t scales[16];
    uint8_t qs[64];
    uint16_t d;
    uint16_t dmin;
} esmc_block_q2_K_t;

typedef struct esmc_block_q3_K_t {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d;
} esmc_block_q3_K_t;

typedef struct esmc_block_iq4_XS_t {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
} esmc_block_iq4_XS_t;

#ifdef __cplusplus
static_assert(sizeof(esmc_block_q2_K_t) == 84, "block_q2_K must be 84 bytes");
static_assert(sizeof(esmc_block_q3_K_t) == 110, "block_q3_K must be 110 bytes");
static_assert(sizeof(esmc_block_iq4_XS_t) == 136, "block_iq4_XS must be 136 bytes");
#endif

extern const int8_t esmc_kvalues_iq4nl[16];

esmc_status_t esmc_gemv_q2_k_scalar(const void* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gemv_q2_k_mt(const void* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gemm_q2_k(const void* weights, const float* x, float* y, size_t n_particles, size_t rows, size_t cols);

esmc_status_t esmc_gemv_q3_k_scalar(const void* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gemv_q3_k_mt(const void* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gemm_q3_k(const void* weights, const float* x, float* y, size_t n_particles, size_t rows, size_t cols);

esmc_status_t esmc_gemv_iq4_xs_scalar(const void* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gemv_iq4_xs_mt(const void* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gemm_iq4_xs(const void* weights, const float* x, float* y, size_t n_particles, size_t rows, size_t cols);

void esmc_dequantize_row_iq4_xs(const esmc_block_iq4_XS_t* row, float* out, size_t cols);

#ifdef __cplusplus
}
#endif

#endif
