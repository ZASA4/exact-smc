#ifndef EXACT_SMC_TRANSFORMER_H
#define EXACT_SMC_TRANSFORMER_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"
#include "exact_smc_gguf.h"
#include "exact_smc_kv.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_model_config_t {
    uint32_t vocab_size;
    uint32_t hidden_dim;
    uint32_t ffn_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    float rms_norm_eps;
    float rope_theta;
} esmc_model_config_t;

typedef struct esmc_transformer_t esmc_transformer_t;

esmc_status_t esmc_transformer_create(
    const esmc_gguf_t* gguf,
    uint32_t tokens_per_page,
    uint32_t max_pages_per_layer,
    esmc_transformer_t** out_model);

void esmc_transformer_destroy(esmc_transformer_t* model);

esmc_status_t esmc_transformer_get_config(
    const esmc_transformer_t* model,
    esmc_model_config_t* out_cfg);

esmc_status_t esmc_transformer_create_seq(
    esmc_transformer_t* model,
    uint32_t* out_seq_id);

esmc_status_t esmc_transformer_fork_seq(
    esmc_transformer_t* model,
    uint32_t parent_seq_id,
    uint32_t* out_child_seq_id);

esmc_status_t esmc_transformer_release_seq(
    esmc_transformer_t* model,
    uint32_t seq_id);

esmc_status_t esmc_transformer_resample_seqs(
    esmc_transformer_t* model,
    const uint32_t* seq_ids,
    const uint32_t* ancestors,
    uint32_t n_particles);

esmc_status_t esmc_transformer_kv_stats(
    const esmc_transformer_t* model,
    esmc_kv_stats_t* out_stats);

esmc_status_t esmc_model_decode_step(
    esmc_transformer_t* model,
    uint32_t seq_id,
    uint32_t token_id,
    uint32_t pos,
    float* out_logits);

esmc_status_t esmc_model_decode_batch(
    esmc_transformer_t* model,
    const uint32_t* seq_ids,
    const uint32_t* token_ids,
    uint32_t pos,
    uint32_t n_particles,
    float* out_logits);

void esmc_rmsnorm_scalar(
    const float* x,
    const float* w,
    float* out,
    size_t dim,
    float eps);

void esmc_rmsnorm_simd(
    const float* x,
    const float* w,
    float* out,
    size_t dim,
    float eps);

void esmc_rope_apply(
    float* vec,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t pos,
    float theta);

void esmc_swiglu_apply(
    const float* gate,
    const float* up,
    float* out,
    size_t dim);

#ifdef __cplusplus
}
#endif

#endif
