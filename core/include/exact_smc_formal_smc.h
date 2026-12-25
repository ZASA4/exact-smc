#ifndef EXACT_SMC_FORMAL_SMC_H
#define EXACT_SMC_FORMAL_SMC_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ESMC_BFS_INF 0xFFFFFFFFu

typedef struct esmc_automaton_edge_t {
    uint32_t from_state;
    uint32_t to_state;
    uint32_t token_id;
} esmc_automaton_edge_t;

typedef struct esmc_formal_smc_result_t {
    double log_z_hat;
    double z_hat;
    double unique_ancestor_ratio;
    double ess_min;
    uint32_t dead_ends_pruned;
} esmc_formal_smc_result_t;

/* Compile-time reverse BFS computing exact shortest path length to any accept state. */
esmc_status_t esmc_bfs_min_steps_to_accept(
    uint32_t num_states,
    const esmc_automaton_edge_t* edges,
    size_t num_edges,
    const uint32_t* accept_states,
    size_t num_accept,
    uint32_t* out_min_steps);

/* Returns 1 if transition to next_state can reach an accept state within remaining_budget steps. */
int esmc_bfs_transition_live(
    const uint32_t* min_steps,
    uint32_t num_states,
    uint32_t next_state,
    uint32_t remaining_budget);

/* Residual-Systematic low-variance resampling updating ancestor indices and genealogy roots. */
esmc_status_t esmc_residual_systematic_resample(
    const double* norm_weights,
    uint32_t n_particles,
    uint64_t* rng_state,
    uint32_t* out_ancestors,
    uint32_t* inout_roots,
    double* out_unique_ancestor_ratio);

/* Exact SMC run over a discrete constrained automaton proving Del Moral unbiasedness of Z_hat. */
esmc_status_t esmc_formal_smc_run_graph(
    uint32_t num_states,
    uint32_t start_state,
    const uint32_t* accept_states,
    size_t num_accept,
    uint32_t vocab_size,
    const float* step_logits,
    const uint32_t* trans_next,
    uint32_t horizon,
    uint32_t n_particles,
    uint64_t seed,
    esmc_formal_smc_result_t* out_res);

#ifdef __cplusplus
}
#endif

#endif
