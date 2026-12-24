#ifndef EXACT_SMC_TRIE_MASK_H
#define EXACT_SMC_TRIE_MASK_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"
#include "exact_smc_grammar.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_utf8_state_t {
    uint8_t expected_cont;
    uint8_t min_cont;
    uint8_t max_cont;
    uint8_t reserved;
} esmc_utf8_state_t;

// Strict RFC 3629 byte-level UTF-8 state transition (rejects overlongs, surrogates, > U+10FFFF).
int esmc_utf8_step_byte(esmc_utf8_state_t* st, uint8_t byte);

uint32_t esmc_utf8_state_sig(const esmc_utf8_state_t* st);

// Returns 1 if byte is accepted from *io_state and updates *io_state; 0 otherwise.
typedef int (*esmc_byte_accept_fn)(const void* user_ctx, uint32_t* io_state, uint8_t byte);

// Optional end-of-token predicate (e.g. allow mid-UTF8 split tokens or require complete char).
typedef int (*esmc_byte_end_fn)(const void* user_ctx, uint32_t state, const esmc_utf8_state_t* utf8);

typedef struct esmc_token_trie_t esmc_token_trie_t;
typedef struct esmc_trie_mask_cache_t esmc_trie_mask_cache_t;

esmc_status_t esmc_token_trie_create(
    const uint8_t* const* token_bytes,
    const size_t* token_lens,
    size_t vocab_size,
    esmc_token_trie_t** out_trie);

void esmc_token_trie_destroy(esmc_token_trie_t* trie);

size_t esmc_token_trie_vocab_size(const esmc_token_trie_t* trie);
size_t esmc_token_trie_node_count(const esmc_token_trie_t* trie);

esmc_status_t esmc_token_trie_compile_mask(
    const esmc_token_trie_t* trie,
    const esmc_utf8_state_t* start_utf8,
    uint32_t start_state,
    esmc_byte_accept_fn accept_fn,
    esmc_byte_end_fn end_fn,
    const void* user_ctx,
    uint64_t* out_mask_words,
    size_t mask_words);

esmc_status_t esmc_token_trie_linear_mask(
    const esmc_token_trie_t* trie,
    const esmc_utf8_state_t* start_utf8,
    uint32_t start_state,
    esmc_byte_accept_fn accept_fn,
    esmc_byte_end_fn end_fn,
    const void* user_ctx,
    uint64_t* out_mask_words,
    size_t mask_words);

uint64_t esmc_fnv1a_64_state(uint64_t grammar_hash, uint32_t gstate, const esmc_utf8_state_t* utf8);

esmc_status_t esmc_trie_mask_cache_create(
    size_t max_entries,
    size_t vocab_size,
    esmc_trie_mask_cache_t** out_cache);

void esmc_trie_mask_cache_destroy(esmc_trie_mask_cache_t* cache);

esmc_status_t esmc_trie_mask_cache_get_or_compile(
    esmc_trie_mask_cache_t* cache,
    const esmc_token_trie_t* trie,
    uint64_t state_sig,
    const esmc_utf8_state_t* start_utf8,
    uint32_t start_state,
    esmc_byte_accept_fn accept_fn,
    esmc_byte_end_fn end_fn,
    const void* user_ctx,
    uint64_t* out_mask_words,
    size_t mask_words,
    int* out_cache_hit);

#ifdef __cplusplus
}
#endif

#endif
