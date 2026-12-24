#ifndef EXACT_SMC_TREE_SPEC_H
#define EXACT_SMC_TREE_SPEC_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ESMC_TREE_MAX_NODES 32u

typedef struct esmc_spec_tree_t {
    uint32_t num_nodes;
    int32_t parent[ESMC_TREE_MAX_NODES];
    uint32_t token_id[ESMC_TREE_MAX_NODES];
    uint64_t ancestor_mask[ESMC_TREE_MAX_NODES];
    uint32_t depth[ESMC_TREE_MAX_NODES];
} esmc_spec_tree_t;

typedef struct esmc_tree_spec_result_t {
    uint32_t accepted_count;
    uint32_t emitted_count;
    uint32_t dead_end;
    uint32_t accepted_path_nodes[ESMC_TREE_MAX_NODES];
    double delta_log_weight;
    double final_log_psi;
} esmc_tree_spec_result_t;

esmc_status_t esmc_tree_build_masks(esmc_spec_tree_t* tree);

esmc_status_t esmc_tree_masked_attention(
    const esmc_spec_tree_t* tree,
    uint32_t prefix_len,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    const float* prefix_k,
    const float* prefix_v,
    const float* tree_q,
    const float* tree_k,
    const float* tree_v,
    float inv_sqrt_d,
    float* out_attn);

// Exact multi-branch speculative SMC step over a draft tree.
// node_logits: [num_nodes, vocab_size], node_masks: [num_nodes, vocab_size]
// node_draft_q: [num_nodes] conditional draft prob q(token_id[c] | parent[c]) for c >= 1.
// optional node_log_psi: [num_nodes] twist potential log psi at each node.
esmc_status_t esmc_tree_spec_smc_step(
    const esmc_spec_tree_t* tree,
    size_t vocab_size,
    const float* node_draft_q,
    const float* node_logits,
    const uint8_t* node_masks,
    const double* node_log_psi,
    double prev_log_psi,
    uint64_t* rng_state,
    uint32_t* out_emitted_tokens,
    esmc_tree_spec_result_t* out_result);

#ifdef __cplusplus
}
#endif

#endif
