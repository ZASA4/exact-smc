#ifndef EXACT_SMC_SPECULATIVE_H
#define EXACT_SMC_SPECULATIVE_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_spec_result_t {
    uint32_t accepted_count;
    uint32_t emitted_count;
    uint32_t rewind_steps;
    uint32_t dead_end;
    double delta_log_weight;
    double final_log_psi;
} esmc_spec_result_t;

esmc_status_t esmc_spec_verify_step(
    uint32_t k_draft,
    size_t vocab_size,
    const uint32_t* draft_tokens,
    const float* draft_probs,
    const float* target_logits,
    const uint8_t* valid_masks,
    const double* twist_log_psi,
    double prev_log_psi,
    uint64_t* rng_state,
    uint32_t* out_emitted_tokens,
    esmc_spec_result_t* out_result);

esmc_status_t esmc_spec_verify_batch(
    uint32_t n_particles,
    uint32_t k_draft,
    size_t vocab_size,
    const uint32_t* draft_tokens,
    const float* draft_probs,
    const float* target_logits,
    const uint8_t* valid_masks,
    const double* twist_log_psi,
    const double* prev_log_psi,
    uint64_t* rng_states,
    uint32_t* out_emitted_tokens,
    esmc_spec_result_t* out_results);

#ifdef __cplusplus
}
#endif

#endif
