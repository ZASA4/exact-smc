#ifndef EXACT_SMC_GGUF_EXT_H
#define EXACT_SMC_GGUF_EXT_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"
#include "exact_smc_gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum esmc_rope_scaling_type_t {
    ESMC_ROPE_NONE = 0,
    ESMC_ROPE_LINEAR = 1,
    ESMC_ROPE_YARN = 2,
    ESMC_ROPE_LLAMA3 = 3
} esmc_rope_scaling_type_t;

typedef struct esmc_rope_config_t {
    esmc_rope_scaling_type_t type;
    float base_theta;
    float factor;
    float low_freq_factor;
    float high_freq_factor;
    uint32_t original_context_length;
    float attention_factor;
} esmc_rope_config_t;

typedef struct esmc_gguf_sharded_t esmc_gguf_sharded_t;

esmc_status_t esmc_gguf_sharded_open(
    const char* const* paths,
    size_t shard_count,
    int use_nocache,
    esmc_gguf_sharded_t** out_sharded);

void esmc_gguf_sharded_close(esmc_gguf_sharded_t* sharded);
size_t esmc_gguf_sharded_count(const esmc_gguf_sharded_t* sharded);
uint64_t esmc_gguf_sharded_total_tensors(const esmc_gguf_sharded_t* sharded);

esmc_status_t esmc_gguf_sharded_find_tensor(
    const esmc_gguf_sharded_t* sharded,
    const char* name,
    esmc_gguf_tensor_info_t* out_info,
    size_t* out_shard_idx);

esmc_status_t esmc_gguf_extract_chat_template(
    const esmc_gguf_t* gguf,
    char* out_buf,
    size_t buf_cap);

esmc_status_t esmc_rope_config_from_gguf(
    const esmc_gguf_t* gguf,
    esmc_rope_config_t* out_cfg);

void esmc_rope_compute_inv_freq(
    const esmc_rope_config_t* cfg,
    uint32_t head_dim,
    float* out_inv_freq);

esmc_status_t esmc_rope_apply_scaled(
    float* vec,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t pos,
    const esmc_rope_config_t* cfg);

/* GPT-2 / Tiktoken byte-level BPE reversible byte <-> UTF-8 unicode codepoint mapping. */
esmc_status_t esmc_gpt2_bytes_to_unicode(
    const uint8_t* bytes,
    size_t len,
    char* out_utf8,
    size_t cap,
    size_t* out_len);

esmc_status_t esmc_gpt2_unicode_to_bytes(
    const char* utf8,
    size_t len,
    uint8_t* out_bytes,
    size_t cap,
    size_t* out_len);

/* Splits input around special tokens (e.g. <|im_start|>, <|eot_id|>) into tagged spans. */
typedef struct esmc_text_span_t {
    size_t offset;
    size_t length;
    int is_special;
} esmc_text_span_t;

esmc_status_t esmc_gpt2_split_special_tokens(
    const char* text,
    size_t len,
    const char* const* specials,
    size_t n_specials,
    esmc_text_span_t* out_spans,
    size_t max_spans,
    size_t* out_count);

#ifdef __cplusplus
}
#endif

#endif
