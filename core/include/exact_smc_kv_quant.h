#ifndef EXACT_SMC_KV_QUANT_H
#define EXACT_SMC_KV_QUANT_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum esmc_kv_quant_mode_t {
    ESMC_KV_Q8_0 = 0,
    ESMC_KV_Q4_0 = 1
} esmc_kv_quant_mode_t;

typedef struct esmc_kv_quant_pool_t esmc_kv_quant_pool_t;

typedef struct esmc_kv_quant_stats_t {
    uint64_t active_sink_pages;
    uint64_t active_quant_pages;
    uint64_t zero_copy_bytes_copied;
    uint64_t cow_bytes_copied;
    uint64_t active_sequences;
    uint64_t fp32_equivalent_bytes;
    uint64_t compressed_bytes;
    double compression_ratio;
} esmc_kv_quant_stats_t;

esmc_status_t esmc_kv_quant_pool_create(
    esmc_kv_quant_mode_t mode,
    uint32_t head_dim,
    uint32_t tokens_per_page,
    uint32_t sink_tokens,
    uint32_t max_pages,
    esmc_kv_quant_pool_t** out_pool);

void esmc_kv_quant_pool_destroy(esmc_kv_quant_pool_t* pool);

esmc_status_t esmc_kv_quant_create_sequence(
    esmc_kv_quant_pool_t* pool,
    uint32_t* out_seq_id);

esmc_status_t esmc_kv_quant_fork_sequence(
    esmc_kv_quant_pool_t* pool,
    uint32_t parent_seq_id,
    uint32_t* out_child_seq_id);

esmc_status_t esmc_kv_quant_release_sequence(
    esmc_kv_quant_pool_t* pool,
    uint32_t seq_id);

esmc_status_t esmc_kv_quant_append_token(
    esmc_kv_quant_pool_t* pool,
    uint32_t seq_id,
    const float* k_vec,
    const float* v_vec);

esmc_status_t esmc_kv_quant_read_token(
    const esmc_kv_quant_pool_t* pool,
    uint32_t seq_id,
    uint32_t token_idx,
    float* out_k,
    float* out_v);

esmc_status_t esmc_kv_quant_apply_resampling(
    esmc_kv_quant_pool_t* pool,
    const uint32_t* seq_ids,
    const uint32_t* ancestors,
    uint32_t n_particles);

esmc_status_t esmc_kv_quant_get_stats(
    const esmc_kv_quant_pool_t* pool,
    esmc_kv_quant_stats_t* out_stats);

esmc_status_t esmc_flash_decode_quant_kv(
    const esmc_kv_quant_pool_t* pool,
    const uint32_t* seq_ids,
    uint32_t n_particles,
    const float* queries,
    float inv_sqrt_d,
    float* out_attn);

#ifdef __cplusplus
}
#endif

#endif
