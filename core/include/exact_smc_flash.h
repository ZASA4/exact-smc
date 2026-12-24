#ifndef EXACT_SMC_FLASH_H
#define EXACT_SMC_FLASH_H

#include <stdint.h>

#include "exact_smc_abi.h"
#include "exact_smc_kv.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_flash_telemetry_t {
    uint64_t total_page_loads;
    uint64_t unshared_page_loads;
    uint64_t shared_prefix_pages;
    double prefix_page_read_reduction_pct;
} esmc_flash_telemetry_t;

esmc_status_t esmc_flash_decode_batched(
    const esmc_kv_pool_t* pool,
    const uint32_t* seq_ids,
    uint32_t n_particles,
    const float* queries,
    float inv_sqrt_d,
    float* out_attn,
    esmc_flash_telemetry_t* out_telemetry);

esmc_status_t esmc_flash_decode_gqa_batched(
    const esmc_kv_pool_t* pool,
    const uint32_t* seq_ids,
    uint32_t n_particles,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    const float* queries,
    float inv_sqrt_d,
    float* out_attn,
    esmc_flash_telemetry_t* out_telemetry);

esmc_status_t esmc_flash_decode_metal_batched(
    const esmc_kv_pool_t* pool,
    const uint32_t* seq_ids,
    uint32_t n_particles,
    const float* queries,
    float inv_sqrt_d,
    float* out_attn,
    esmc_flash_telemetry_t* out_telemetry);

esmc_status_t esmc_flash_decode_metal_gqa_batched(
    const esmc_kv_pool_t* pool,
    const uint32_t* seq_ids,
    uint32_t n_particles,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    const float* queries,
    float inv_sqrt_d,
    float* out_attn,
    esmc_flash_telemetry_t* out_telemetry);

esmc_status_t esmc_flash_decode_metal_mma_bench(
    const esmc_kv_pool_t* pool,
    const uint32_t* seq_ids,
    uint32_t n_particles,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    const float* queries,
    float inv_sqrt_d,
    uint32_t warmup_iters,
    uint32_t bench_iters,
    float* out_attn,
    double* out_gflops);

esmc_status_t esmc_flash_decode_reference(
    const esmc_kv_pool_t* pool,
    const uint32_t* seq_ids,
    uint32_t n_particles,
    const float* queries,
    float inv_sqrt_d,
    float* out_attn);

#ifdef __cplusplus
}
#endif

#endif
