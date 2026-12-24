#ifndef EXACT_SMC_ABI_H
#define EXACT_SMC_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ESMC_ABI_VERSION_MAJOR 1u
#define ESMC_ABI_VERSION_MINOR 0u
#define ESMC_ABI_VERSION_PATCH 0u

#define ESMC_MAKE_ABI_VERSION(maj, min, pat) \
    (((uint32_t)(maj) << 16) | ((uint32_t)(min) << 8) | (uint32_t)(pat))

typedef enum esmc_status_t {
    ESMC_OK = 0,
    ESMC_ERR_INVALID_ARG = 1,
    ESMC_ERR_OUT_OF_MEMORY = 2,
    ESMC_ERR_CAPACITY = 3,
    ESMC_ERR_NOT_FOUND = 4,
    ESMC_ERR_NUMERICAL = 5,
    ESMC_ERR_CORRUPT = 6
} esmc_status_t;

typedef struct esmc_hw_caps_t {
    uint32_t abi_version;
    uint8_t has_neon;
    uint8_t has_metal;
    uint8_t is_apple_silicon;
    uint8_t reserved;
    uint64_t unified_mem_bytes;
    uint64_t cache_line_bytes;
    uint32_t logical_cores;
    char arch_name[32];
} esmc_hw_caps_t;

uint32_t esmc_abi_version(void);
esmc_status_t esmc_query_hw_caps(esmc_hw_caps_t* out_caps);

#ifdef __cplusplus
}
#endif

#endif
