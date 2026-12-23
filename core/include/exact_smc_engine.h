#ifndef EXACT_SMC_ENGINE_H
#define EXACT_SMC_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_smc_state_t esmc_smc_state_t;

esmc_status_t esmc_smc_create(
    uint32_t n_particles,
    double ess_tau,
    uint64_t seed,
    esmc_smc_state_t** out_state);

void esmc_smc_destroy(esmc_smc_state_t* state);

esmc_status_t esmc_smc_reset(esmc_smc_state_t* state, uint64_t seed);

esmc_status_t esmc_log_softmax_valid_scalar(
    const float* logits,
    const uint8_t* valid_mask,
    size_t vocab_size,
    float* out_probs,
    double* out_log_z);

esmc_status_t esmc_log_softmax_valid(
    const float* logits,
    const uint8_t* valid_mask,
    size_t vocab_size,
    float* out_probs,
    double* out_log_z);

esmc_status_t esmc_smc_update_weights(
    esmc_smc_state_t* state,
    const double* step_log_z,
    uint32_t n_particles,
    double* out_ess);

esmc_status_t esmc_smc_maybe_resample(
    esmc_smc_state_t* state,
    uint8_t* out_did_resample,
    uint32_t* out_ancestors);

double esmc_smc_get_ess(const esmc_smc_state_t* state);

esmc_status_t esmc_smc_get_norm_weights(
    const esmc_smc_state_t* state,
    double* out_weights,
    uint32_t n_particles);

#ifdef __cplusplus
}
#endif

#endif
