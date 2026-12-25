#ifndef EXACT_SMC_ARCH_H
#define EXACT_SMC_ARCH_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"
#include "exact_smc_gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum esmc_model_arch_t {
    ESMC_ARCH_LLAMA = 0,
    ESMC_ARCH_QWEN2 = 1,
    ESMC_ARCH_GEMMA2 = 2,
    ESMC_ARCH_DEEPSEEK2 = 3,
    ESMC_ARCH_MIXTRAL = 4,
    ESMC_ARCH_DEEPSEEK_MOE = 5
} esmc_model_arch_t;

typedef struct esmc_arch_config_t {
    esmc_model_arch_t arch;
    uint32_t dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t ffn_dim;
    uint32_t kv_lora_rank;
    uint32_t sliding_window_size;
    uint32_t num_experts;
    uint32_t num_experts_used;
    float rms_eps;
    float rope_theta;
    float attn_logit_softcap;
    float final_logit_softcap;
    uint8_t has_qkv_bias;
    uint8_t rms_add_one;
    uint8_t use_geglu;
    uint8_t reserved;
} esmc_arch_config_t;

const char* esmc_arch_name(esmc_model_arch_t arch);

esmc_status_t esmc_arch_detect_from_gguf(
    const esmc_gguf_t* gguf,
    esmc_arch_config_t* out_cfg);

void esmc_arch_rmsnorm(
    const esmc_arch_config_t* cfg,
    const float* x,
    const float* w,
    float* out,
    size_t dim);

void esmc_arch_softcap(float* logits, size_t n, float cap);

void esmc_arch_geglu(
    const float* gate,
    const float* up,
    float* out,
    size_t dim);

void esmc_arch_qkv_add_bias(
    float* q,
    float* k,
    float* v,
    const float* bq,
    const float* bk,
    const float* bv,
    size_t q_dim,
    size_t kv_dim);

// DeepSeek-V2/V3 style Multi-Head Latent Attention (MLA):
// Projects x[dim] -> c_kv[kv_lora_rank] = W_dkv * x, stores in latent_cache[pos],
// up-projects K = W_uk * c_kv, V = W_uv * c_kv, and computes causal attention for query q.
esmc_status_t esmc_arch_mla_compress_and_attend(
    const esmc_arch_config_t* cfg,
    const float* x,
    const float* q,
    const float* w_dkv,
    const float* w_uk,
    const float* w_uv,
    float* latent_cache,
    uint32_t pos,
    float* out_attn,
    double* out_compression_ratio);

#ifdef __cplusplus
}
#endif

#endif
