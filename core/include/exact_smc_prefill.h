#ifndef EXACT_SMC_PREFILL_H
#define EXACT_SMC_PREFILL_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"
#include "exact_smc_kv.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_prefill_cfg_t {
    uint32_t dim;
    uint32_t kv_dim;
    uint32_t ffn_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    float rms_eps;
    float rope_theta;
    uint32_t default_chunk_size;
} esmc_prefill_cfg_t;

typedef struct esmc_prefill_layer_t {
    const float* rms_attn;
    const float* rms_ffn;
    const void* w_q_q8;
    const void* w_k_q8;
    const void* w_v_q8;
    const void* w_o_q8;
    const void* w_gate_q8;
    const void* w_up_q8;
    const void* w_down_q8;
} esmc_prefill_layer_t;

// Sarathi-style mixed batch step: packs n_prefill prompt chunk tokens and n_decode active
// SMC decode particles into ONE unified Batched Quantized GEMM pass per projection.
esmc_status_t esmc_step_mixed_batch(
    const esmc_prefill_cfg_t* cfg,
    const esmc_prefill_layer_t* layer,
    esmc_kv_pool_t* kv_pool,
    uint32_t prefill_seq_id,
    uint32_t prefill_start_pos,
    uint32_t n_prefill,
    const uint32_t* decode_seq_ids,
    const uint32_t* decode_pos,
    uint32_t n_decode,
    const float* x_in,
    float* x_out);

// Processes an arbitrary prompt length [prompt_len, dim] in chunk_size slices (0 -> default 64).
esmc_status_t esmc_chunked_prefill_layer(
    const esmc_prefill_cfg_t* cfg,
    const esmc_prefill_layer_t* layer,
    esmc_kv_pool_t* kv_pool,
    uint32_t seq_id,
    const float* prompt_x,
    uint32_t prompt_len,
    uint32_t chunk_size,
    float* out_x);

#ifdef __cplusplus
}
#endif

#endif
