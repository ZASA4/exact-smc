#ifndef EXACT_SMC_ARENA_H
#define EXACT_SMC_ARENA_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ESMC_ARENA_ALIGN 64u

typedef struct esmc_arena_t esmc_arena_t;

typedef struct esmc_arena_stats_t {
    size_t capacity;
    size_t used;
    size_t high_watermark;
    uint64_t alloc_count;
    uint64_t reset_count;
} esmc_arena_stats_t;

esmc_status_t esmc_arena_create(size_t capacity_bytes, esmc_arena_t** out_arena);
void esmc_arena_destroy(esmc_arena_t* arena);

/* 64-byte cache-line-aligned O(1) bump allocation. Returns NULL on overflow/OOM. */
void* esmc_arena_alloc(esmc_arena_t* arena, size_t size_bytes, size_t align);

size_t esmc_arena_mark(const esmc_arena_t* arena);
esmc_status_t esmc_arena_reset_to(esmc_arena_t* arena, size_t mark);
void esmc_arena_reset(esmc_arena_t* arena);
esmc_status_t esmc_arena_get_stats(const esmc_arena_t* arena, esmc_arena_stats_t* out_stats);

#ifdef __cplusplus
}
#endif

#endif
