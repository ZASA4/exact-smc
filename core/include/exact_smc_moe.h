#ifndef EXACT_SMC_MOE_H
#define EXACT_SMC_MOE_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"
#include "exact_smc_gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_moe_expert_t {
    esmc_ggml_type_t quant_type;
    const void* w_gate;
    const void* w_up;
    const void* w_down;
} esmc_moe_expert_t;

typedef struct esmc_moe_layer_t {
    uint32_t dim;
    uint32_t ffn_dim;
    uint32_t num_experts;
    uint32_t top_k;
    const float* gate_weights;        /* [num_experts * dim] */
    const esmc_moe_expert_t* experts; /* [num_experts] */
    const esmc_moe_expert_t* shared;  /* optional always-on DeepSeek-MoE shared expert */
} esmc_moe_layer_t;

typedef struct esmc_moe_stats_t {
    uint32_t active_experts;
    uint32_t total_experts;
    uint64_t active_weight_bytes;
    uint64_t dense_weight_bytes;
} esmc_moe_stats_t;

esmc_status_t esmc_moe_route_topk(
    const float* router_logits,
    uint32_t num_experts,
    uint32_t top_k,
    uint32_t* out_indices,
    float* out_weights);

esmc_status_t esmc_moe_forward(
    const esmc_moe_layer_t* layer,
    const float* x,
    float* out_y,
    esmc_moe_stats_t* out_stats);

/* Dense evaluation over the selected top-k weights (reference parity helper). */
esmc_status_t esmc_moe_forward_dense_ref(
    const esmc_moe_layer_t* layer,
    const float* x,
    float* out_y);

/* Sliding-window causal GQA attention restricting keys/values to [pos - window + 1, pos]. */
esmc_status_t esmc_sliding_window_attention(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    uint32_t pos,
    uint32_t window_size,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float* out_attn);

#ifdef __cplusplus
}
#endif

#endif
