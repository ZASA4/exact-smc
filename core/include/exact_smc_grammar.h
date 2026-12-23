#ifndef EXACT_SMC_GRAMMAR_H
#define EXACT_SMC_GRAMMAR_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"
#include "exact_smc_semantic.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_grammar_t esmc_grammar_t;
typedef struct esmc_grammar_state_t esmc_grammar_state_t;

esmc_status_t esmc_grammar_compile(
    const char* ebnf_src,
    const char* const* vocab,
    size_t vocab_size,
    esmc_grammar_t** out_grammar);

void esmc_grammar_destroy(esmc_grammar_t* grammar);

size_t esmc_grammar_vocab_size(const esmc_grammar_t* grammar);
size_t esmc_grammar_mask_words(const esmc_grammar_t* grammar);
size_t esmc_grammar_rule_count(const esmc_grammar_t* grammar);

esmc_status_t esmc_grammar_state_create(
    const esmc_grammar_t* grammar,
    const esmc_env_t* initial_env,
    esmc_grammar_state_t** out_state);

esmc_status_t esmc_grammar_state_fork(
    const esmc_grammar_state_t* src,
    esmc_grammar_state_t** out_state);

void esmc_grammar_state_destroy(esmc_grammar_state_t* state);

esmc_status_t esmc_grammar_compile_bitmask(
    const esmc_grammar_state_t* state,
    uint64_t* out_mask_bits,
    size_t mask_words);

esmc_status_t esmc_grammar_advance(
    esmc_grammar_state_t* state,
    uint32_t token_id);

int esmc_grammar_is_complete(const esmc_grammar_state_t* state);

esmc_status_t esmc_grammar_mask_logits(
    const esmc_grammar_state_t* state,
    float* logits,
    size_t vocab_size);

#ifdef __cplusplus
}
#endif

#endif
