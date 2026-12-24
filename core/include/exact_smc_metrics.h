#ifndef EXACT_SMC_METRICS_H
#define EXACT_SMC_METRICS_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ESMC_METRICS_RING_CAP 1024u

typedef enum esmc_stage_t {
    ESMC_STAGE_PREFILL = 0,
    ESMC_STAGE_DECODE = 1,
    ESMC_STAGE_MASK = 2,
    ESMC_STAGE_RESAMPLE = 3,
    ESMC_STAGE_PCEC_SIGN = 4,
    ESMC_STAGE_SWAP_IO = 5,
    ESMC_STAGE_COUNT = 6
} esmc_stage_t;

typedef enum esmc_counter_t {
    ESMC_CTR_TOKENS_GENERATED = 0,
    ESMC_CTR_PREFIX_PAGES_REUSED = 1,
    ESMC_CTR_PARTICLES_SPAWNED = 2,
    ESMC_CTR_PARTICLES_PRUNED = 3,
    ESMC_CTR_PCEC_VERIFICATIONS = 4,
    ESMC_CTR_COUNT = 5
} esmc_counter_t;

typedef struct esmc_stage_stats_t {
    uint64_t sample_count;
    double p50_us;
    double p95_us;
    double p99_us;
} esmc_stage_stats_t;

typedef struct esmc_metrics_counters_t {
    uint64_t tokens_generated;
    uint64_t prefix_pages_reused;
    uint64_t particles_spawned;
    uint64_t particles_pruned;
    uint64_t pcec_verifications;
} esmc_metrics_counters_t;

// Lock-free, zero-allocation hot-path recorders (TSan verified under concurrent producers).
void esmc_metrics_record_ns(esmc_stage_t stage, uint64_t latency_ns);
void esmc_metrics_inc_counter(esmc_counter_t counter, uint64_t delta);

esmc_status_t esmc_metrics_stage_percentiles(esmc_stage_t stage, esmc_stage_stats_t* out_stats);
esmc_status_t esmc_metrics_get_counters(esmc_metrics_counters_t* out_counters);
void esmc_metrics_reset(void);

#ifdef __cplusplus
}
#endif

#endif
