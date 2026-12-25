#ifndef EXACT_SMC_SCHEDULER_H
#define EXACT_SMC_SCHEDULER_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"
#include "exact_smc_kv_swap.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_scheduler_cfg_t {
    uint32_t max_kv_pages;
    uint32_t page_size;
    uint32_t max_batch_size;
} esmc_scheduler_cfg_t;

typedef struct esmc_scheduler_metrics_t {
    uint64_t active_pages;
    uint64_t prefix_pages_reused;
    uint64_t prefix_pages_total;
    uint64_t total_pages_allocated;
    uint64_t preemptions;
    uint64_t completed_requests;
    uint64_t waiting_requests;
    uint64_t running_requests;
    uint64_t preempted_requests;
    double prefix_reuse_pct;
} esmc_scheduler_metrics_t;

typedef struct esmc_scheduler_t esmc_scheduler_t;

esmc_status_t esmc_scheduler_create(
    const esmc_scheduler_cfg_t* cfg,
    esmc_scheduler_t** out_sched);

void esmc_scheduler_destroy(esmc_scheduler_t* sched);

esmc_status_t esmc_scheduler_submit(
    esmc_scheduler_t* sched,
    uint64_t req_id,
    const uint32_t* prompt_tokens,
    size_t prompt_len,
    uint32_t max_new_tokens,
    int32_t priority);

esmc_status_t esmc_scheduler_step(
    esmc_scheduler_t* sched,
    uint64_t* out_stepped_ids,
    size_t max_out,
    size_t* out_count);

esmc_status_t esmc_scheduler_metrics(
    const esmc_scheduler_t* sched,
    esmc_scheduler_metrics_t* out_metrics);

typedef struct esmc_scheduler_swap_stats_t {
    uint64_t pages_swapped_out;
    uint64_t pages_swapped_in;
    uint64_t recompute_tokens_avoided;
    uint64_t corrupt_pages_detected;
} esmc_scheduler_swap_stats_t;

esmc_status_t esmc_scheduler_attach_swap(
    esmc_scheduler_t* sched,
    esmc_kv_swap_t* swap,
    size_t page_bytes);

esmc_status_t esmc_scheduler_swap_stats(
    const esmc_scheduler_t* sched,
    esmc_scheduler_swap_stats_t* out_stats);

#ifdef __cplusplus
}
#endif

#endif
