#ifndef EXACT_SMC_TOKENIZER_H
#define EXACT_SMC_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"
#include "exact_smc_gguf.h"
#include "exact_smc_semantic.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_tokenizer_t esmc_tokenizer_t;

esmc_status_t esmc_tokenizer_create(
    const esmc_gguf_t* gguf,
    esmc_tokenizer_t** out_tok);

void esmc_tokenizer_destroy(esmc_tokenizer_t* tok);

size_t esmc_tokenizer_vocab_size(const esmc_tokenizer_t* tok);
uint32_t esmc_tokenizer_bos_id(const esmc_tokenizer_t* tok);
uint32_t esmc_tokenizer_eos_id(const esmc_tokenizer_t* tok);

esmc_status_t esmc_tokenizer_encode(
    const esmc_tokenizer_t* tok,
    const char* text,
    size_t text_len,
    uint32_t* out_ids,
    size_t max_ids,
    size_t* out_count);

esmc_status_t esmc_tokenizer_decode(
    const esmc_tokenizer_t* tok,
    const uint32_t* ids,
    size_t count,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len);

esmc_status_t esmc_tokenizer_build_sem_vocab(
    const esmc_tokenizer_t* tok,
    esmc_vocab_token_t* out_vocab,
    size_t max_vocab,
    size_t* out_count);

#ifdef __cplusplus
}
#endif

#endif
