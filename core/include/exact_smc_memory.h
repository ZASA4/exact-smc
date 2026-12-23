#ifndef EXACT_SMC_MEMORY_H
#define EXACT_SMC_MEMORY_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_mem_state_t esmc_mem_state_t;

esmc_status_t esmc_mem_create(
    uint32_t dim,
    double alpha,
    double beta,
    esmc_mem_state_t** out_mem);

void esmc_mem_destroy(esmc_mem_state_t* mem);

esmc_status_t esmc_mem_put_fact(
    esmc_mem_state_t* mem,
    const char* key,
    const char* value);

esmc_status_t esmc_mem_get_fact(
    const esmc_mem_state_t* mem,
    const char* key,
    char* out_buf,
    size_t buf_cap);

esmc_status_t esmc_mem_delta_update_scalar(
    esmc_mem_state_t* mem,
    const float* key_vec,
    const float* val_vec);

esmc_status_t esmc_mem_delta_update_simd(
    esmc_mem_state_t* mem,
    const float* key_vec,
    const float* val_vec);

esmc_status_t esmc_mem_delta_query_scalar(
    const esmc_mem_state_t* mem,
    const float* query_vec,
    float* out_vec);

esmc_status_t esmc_mem_delta_query_simd(
    const esmc_mem_state_t* mem,
    const float* query_vec,
    float* out_vec);

double esmc_mem_frobenius_norm(const esmc_mem_state_t* mem);
uint64_t esmc_mem_step_count(const esmc_mem_state_t* mem);
uint32_t esmc_mem_dim(const esmc_mem_state_t* mem);

#ifdef __cplusplus
}
#endif

#endif
