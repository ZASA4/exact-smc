#ifndef EXACT_SMC_TWIST_H
#define EXACT_SMC_TWIST_H

#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_twisted_smc_t esmc_twisted_smc_t;

esmc_status_t esmc_twisted_smc_create(
    uint32_t n_particles,
    double tau_min,
    double tau_max,
    uint64_t seed,
    esmc_twisted_smc_t** out_state);

void esmc_twisted_smc_destroy(esmc_twisted_smc_t* state);

esmc_status_t esmc_twisted_smc_reset(esmc_twisted_smc_t* state, uint64_t seed);

esmc_status_t esmc_twisted_smc_step(
    esmc_twisted_smc_t* state,
    const double* step_log_z,
    const double* log_psi,
    uint32_t n_particles,
    double* out_ess,
    double* out_tau_eff);

esmc_status_t esmc_twisted_smc_maybe_resample_stratified(
    esmc_twisted_smc_t* state,
    uint8_t* out_did_resample,
    uint32_t* out_ancestors);

esmc_status_t esmc_twisted_smc_finalize(esmc_twisted_smc_t* state);

double esmc_twisted_smc_get_ess(const esmc_twisted_smc_t* state);

esmc_status_t esmc_twisted_smc_get_norm_weights(
    const esmc_twisted_smc_t* state,
    double* out_weights,
    uint32_t n_particles);

esmc_status_t esmc_twisted_smc_get_log_weights(
    const esmc_twisted_smc_t* state,
    double* out_log_weights,
    uint32_t n_particles);

#ifdef __cplusplus
}
#endif

#endif
