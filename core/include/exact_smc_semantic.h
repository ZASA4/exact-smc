#ifndef EXACT_SMC_SEMANTIC_H
#define EXACT_SMC_SEMANTIC_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum esmc_type_t {
    ESMC_TYPE_VOID = 0,
    ESMC_TYPE_INT = 1,
    ESMC_TYPE_FLOAT = 2,
    ESMC_TYPE_BOOL = 3,
    ESMC_TYPE_STR = 4,
    ESMC_TYPE_FN = 5
} esmc_type_t;

typedef enum esmc_token_kind_t {
    ESMC_TOK_LET = 0,
    ESMC_TOK_IDENT = 1,
    ESMC_TOK_COLON = 2,
    ESMC_TOK_TYPE_INT = 3,
    ESMC_TOK_TYPE_FLOAT = 4,
    ESMC_TOK_TYPE_BOOL = 5,
    ESMC_TOK_TYPE_STR = 6,
    ESMC_TOK_TYPE_FN = 7,
    ESMC_TOK_EQ = 8,
    ESMC_TOK_LIT_INT = 9,
    ESMC_TOK_LIT_FLOAT = 10,
    ESMC_TOK_LIT_BOOL = 11,
    ESMC_TOK_LIT_STR = 12,
    ESMC_TOK_TOOL_CALL = 13,
    ESMC_TOK_SEMI = 14,
    ESMC_TOK_EOF = 15
} esmc_token_kind_t;

typedef struct esmc_vocab_token_t {
    uint32_t token_id;
    esmc_token_kind_t kind;
    esmc_type_t type_tag;
    char name[32];
} esmc_vocab_token_t;

typedef struct esmc_env_t esmc_env_t;
typedef struct esmc_sem_state_t esmc_sem_state_t;

esmc_status_t esmc_env_create(esmc_env_t** out_env);
esmc_status_t esmc_env_fork(const esmc_env_t* src, esmc_env_t** out_env);
void esmc_env_destroy(esmc_env_t* env);

esmc_status_t esmc_env_bind_symbol(
    esmc_env_t* env,
    const char* name,
    esmc_type_t type);

esmc_status_t esmc_env_lookup_symbol(
    const esmc_env_t* env,
    const char* name,
    esmc_type_t* out_type);

esmc_status_t esmc_env_allow_tool(esmc_env_t* env, const char* tool_name);

int esmc_env_lookup_tool(const esmc_env_t* env, const char* tool_name);

uint64_t esmc_env_live_nodes(void);

esmc_status_t esmc_sem_create(
    const esmc_vocab_token_t* vocab,
    size_t vocab_size,
    const esmc_env_t* initial_env,
    esmc_sem_state_t** out_state);

esmc_status_t esmc_sem_fork(
    const esmc_sem_state_t* src,
    esmc_sem_state_t** out_state);

void esmc_sem_destroy(esmc_sem_state_t* state);

esmc_status_t esmc_sem_compile_bitmask(
    const esmc_sem_state_t* state,
    uint64_t* out_mask_bits,
    size_t mask_words);

esmc_status_t esmc_sem_advance(
    esmc_sem_state_t* state,
    uint32_t token_id);

esmc_status_t esmc_apply_bitmask_scalar(
    float* logits,
    const uint64_t* mask_bits,
    size_t vocab_size);

esmc_status_t esmc_apply_bitmask_simd(
    float* logits,
    const uint64_t* mask_bits,
    size_t vocab_size);

#ifdef __cplusplus
}
#endif

#endif
