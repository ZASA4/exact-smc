#ifndef EXACT_SMC_POOL_H
#define EXACT_SMC_POOL_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*esmc_parallel_fn_t)(size_t start, size_t end, void* ctx);

uint32_t esmc_pool_num_threads(void);

esmc_status_t esmc_parallel_for(
    size_t total,
    size_t grain,
    esmc_parallel_fn_t fn,
    void* ctx);

#ifdef __cplusplus
}
#endif

#endif
