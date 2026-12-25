#ifndef EXACT_SMC_GPU_GRAPH_H
#define EXACT_SMC_GPU_GRAPH_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_gpu_graph_cfg_t {
    uint32_t n_layers;
    uint32_t dim;
    uint32_t kv_dim;
    uint32_t ffn_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    float rms_eps;
    float rope_theta;
} esmc_gpu_graph_cfg_t;

typedef struct esmc_gpu_graph_layer_t {
    const float* rms_attn;
    const float* rms_ffn;
    const void* w_q_q8;
    const void* w_k_q8;
    const void* w_v_q8;
    const void* w_o_q8;
    const void* w_gate_q8;
    const void* w_up_q8;
    const void* w_down_q8;
} esmc_gpu_graph_layer_t;

typedef struct esmc_gpu_graph_t esmc_gpu_graph_t;

esmc_status_t esmc_gpu_graph_create(
    const esmc_gpu_graph_cfg_t* cfg,
    const esmc_gpu_graph_layer_t* layers,
    const float* rms_final,
    const void* lm_head_q8,
    esmc_gpu_graph_t** out_graph);

void esmc_gpu_graph_destroy(esmc_gpu_graph_t* graph);

esmc_status_t esmc_gpu_graph_reset_kv(esmc_gpu_graph_t* graph);

esmc_status_t esmc_gpu_graph_step(
    esmc_gpu_graph_t* graph,
    const float* x,
    uint32_t pos,
    const uint64_t* mask_words,
    float* out_logits,
    double* out_log_z);

esmc_status_t esmc_gpu_graph_bench(
    esmc_gpu_graph_t* graph,
    const float* x,
    uint32_t pos,
    const uint64_t* mask_words,
    uint32_t warmup_iters,
    uint32_t bench_iters,
    float* out_logits,
    double* out_log_z,
    double* out_avg_us);

typedef struct esmc_smc_graph_cfg_t {
    uint32_t n_layers;
    uint32_t max_particles;
    uint32_t dim;
    uint32_t kv_dim;
    uint32_t ffn_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t page_size;
    uint32_t max_seq_pages;
    float rms_eps;
    float rope_theta;
} esmc_smc_graph_cfg_t;

typedef struct esmc_smc_graph_t esmc_smc_graph_t;

esmc_status_t esmc_smc_graph_create(
    const esmc_smc_graph_cfg_t* cfg,
    const esmc_gpu_graph_layer_t* layers,
    const float* rms_final,
    const void* lm_head_q8,
    esmc_smc_graph_t** out_graph);

void esmc_smc_graph_destroy(esmc_smc_graph_t* graph);

esmc_status_t esmc_smc_graph_step_batch(
    esmc_smc_graph_t* graph,
    const float* x_batch,
    uint32_t n_particles,
    uint32_t pos,
    const uint64_t* mask_words,
    float* out_logits_batch,
    float* out_logz_batch);

/* O(1) page-table ancestor remap (zero KV payload bytes copied). */
esmc_status_t esmc_smc_graph_resample_ancestors(
    esmc_smc_graph_t* graph,
    const uint32_t* ancestor_ids,
    uint32_t n_particles,
    uint64_t* out_kv_bytes_copied);

#ifdef __cplusplus
}
#endif

#endif
