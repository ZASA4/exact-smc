#ifndef EXACT_SMC_ADAPTIVE_H
#define EXACT_SMC_ADAPTIVE_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"
#include "exact_smc_kv.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_adaptive_cfg_t {
    uint32_t n_min;
    uint32_t n_max;
    double tau_expand;
    double z_thresh;
    double tau_contract;
    double z_contract;
} esmc_adaptive_cfg_t;

typedef struct esmc_adaptive_stats_t {
    uint32_t n_active;
    uint32_t step_count;
    double ess;
    double ess_ratio;
    double z_t;
    double log_z_mean;
    double log_z_var;
    double total_log_weight_sum;
    uint64_t total_particle_steps;
    uint64_t expansions;
    uint64_t contractions;
} esmc_adaptive_stats_t;

typedef struct esmc_adaptive_smc_t esmc_adaptive_smc_t;

esmc_status_t esmc_adaptive_create(
    const esmc_adaptive_cfg_t* cfg,
    uint32_t initial_n,
    uint64_t seed,
    esmc_adaptive_smc_t** out_smc);

void esmc_adaptive_destroy(esmc_adaptive_smc_t* smc);

// Records step log_Z and per-particle log_weights (length n_active), updates online Welford
// variance & ESS ratio, and dynamically doubles (CoW fork) or contracts (stratified thinning)
// particle count while conserving total importance weight sum exactly.
// If kv_pool != NULL, seq_ids (capacity n_max) are forked/released in lockstep (0 bytes copied).
esmc_status_t esmc_adaptive_update_and_scale(
    esmc_adaptive_smc_t* smc,
    double step_log_z,
    double* log_weights,
    uint32_t* particle_states,
    esmc_kv_pool_t* kv_pool,
    uint32_t* seq_ids,
    esmc_adaptive_stats_t* out_stats);

esmc_status_t esmc_adaptive_get_stats(
    const esmc_adaptive_smc_t* smc,
    esmc_adaptive_stats_t* out_stats);

// Runs a benchmark rollout on the mixed-difficulty constrained Markov chain (75% easy + 25% traps)
// comparing Anytime Adaptive-N against fixed N_max.
esmc_status_t esmc_adaptive_eval_mixed_chain(
    uint64_t seed,
    uint32_t n_trials,
    double* out_tvd,
    double* out_savings_pct,
    uint32_t* out_violations);

#ifdef __cplusplus
}
#endif

#endif
