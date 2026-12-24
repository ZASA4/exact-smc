#ifndef EXACT_SMC_KV_SWAP_H
#define EXACT_SMC_KV_SWAP_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_kv_swap_t esmc_kv_swap_t;

typedef struct esmc_kv_swap_stats_t {
    uint64_t pages_evicted;
    uint64_t pages_restored;
    uint64_t prefetch_hits;
    uint64_t corruption_detected;
    uint64_t bytes_written;
    uint64_t bytes_read;
    int nocache_enabled;
} esmc_kv_swap_stats_t;

esmc_status_t esmc_kv_swap_create(
    const char* file_path,
    size_t page_bytes,
    uint32_t max_pages,
    esmc_kv_swap_t** out_swap);

void esmc_kv_swap_destroy(esmc_kv_swap_t* swap);

esmc_status_t esmc_kv_swap_evict(
    esmc_kv_swap_t* swap,
    uint32_t page_id,
    const void* src_data);

esmc_status_t esmc_kv_swap_prefetch_async(
    esmc_kv_swap_t* swap,
    const uint32_t* page_ids,
    size_t count);

// Verifies stored FIPS SHA-256 digest before admitting page back into memory.
// Returns ESMC_ERR_CORRUPT on any 1-bit on-disk tampering.
esmc_status_t esmc_kv_swap_restore(
    esmc_kv_swap_t* swap,
    uint32_t page_id,
    void* dst_data);

esmc_status_t esmc_kv_swap_file_offset(
    const esmc_kv_swap_t* swap,
    uint32_t page_id,
    uint64_t* out_offset);

esmc_status_t esmc_kv_swap_get_stats(
    const esmc_kv_swap_t* swap,
    esmc_kv_swap_stats_t* out_stats);

#ifdef __cplusplus
}
#endif

#endif
