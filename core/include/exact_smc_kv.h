#ifndef EXACT_SMC_KV_H
#define EXACT_SMC_KV_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_kv_pool_t esmc_kv_pool_t;

typedef struct esmc_kv_stats_t {
    uint64_t active_pages;
    uint64_t total_allocated_pages;
    uint64_t total_reclaimed_pages;
    uint64_t zero_copy_bytes_copied;
    uint64_t cow_bytes_copied;
    uint64_t active_sequences;
} esmc_kv_stats_t;

esmc_status_t esmc_kv_pool_create(
    uint32_t head_dim,
    uint32_t tokens_per_page,
    uint32_t max_pages,
    esmc_kv_pool_t** out_pool);

void esmc_kv_pool_destroy(esmc_kv_pool_t* pool);

esmc_status_t esmc_kv_create_sequence(
    esmc_kv_pool_t* pool,
    uint32_t* out_seq_id);

esmc_status_t esmc_kv_fork_sequence(
    esmc_kv_pool_t* pool,
    uint32_t parent_seq_id,
    uint32_t* out_child_seq_id);

esmc_status_t esmc_kv_release_sequence(
    esmc_kv_pool_t* pool,
    uint32_t seq_id);

esmc_status_t esmc_kv_append_token(
    esmc_kv_pool_t* pool,
    uint32_t seq_id,
    const float* k_vec,
    const float* v_vec);

esmc_status_t esmc_kv_read_token(
    esmc_kv_pool_t* pool,
    uint32_t seq_id,
    uint32_t token_idx,
    float* out_k,
    float* out_v);

esmc_status_t esmc_kv_apply_resampling(
    esmc_kv_pool_t* pool,
    const uint32_t* seq_ids,
    const uint32_t* ancestors,
    uint32_t n_particles);

esmc_status_t esmc_kv_get_stats(
    const esmc_kv_pool_t* pool,
    esmc_kv_stats_t* out_stats);

float esmc_dot_score_scalar(
    const float* q,
    const float* k,
    size_t head_dim);

float esmc_dot_score_simd(
    const float* q,
    const float* k,
    size_t head_dim);

#ifdef __cplusplus
}
#endif

#endif
