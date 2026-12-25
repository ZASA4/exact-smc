#ifndef EXACT_SMC_GGUF_H
#define EXACT_SMC_GGUF_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ESMC_GGUF_MAGIC 0x46554747u
#define ESMC_GGUF_VERSION_3 3u

typedef enum esmc_ggml_type_t {
    ESMC_GGML_F32 = 0,
    ESMC_GGML_F16 = 1,
    ESMC_GGML_Q4_0 = 2,
    ESMC_GGML_Q5_0 = 6,
    ESMC_GGML_Q8_0 = 8,
    ESMC_GGML_Q2_K = 10,
    ESMC_GGML_Q3_K = 11,
    ESMC_GGML_Q4_K = 12,
    ESMC_GGML_Q5_K = 13,
    ESMC_GGML_Q6_K = 14,
    ESMC_GGML_IQ4_XS = 23,
    ESMC_GGML_TQ1_0 = 34,
    ESMC_GGML_TQ2_0 = 35
} esmc_ggml_type_t;

typedef struct esmc_gguf_tensor_info_t {
    char name[128];
    uint32_t n_dims;
    uint64_t dims[4];
    esmc_ggml_type_t type;
    uint64_t offset;
    uint64_t byte_size;
    const void* data;
} esmc_gguf_tensor_info_t;

typedef struct esmc_gguf_t esmc_gguf_t;

esmc_status_t esmc_gguf_open_mmap(
    const char* path,
    int use_nocache,
    esmc_gguf_t** out_gguf);

esmc_status_t esmc_gguf_open_buffer(
    const uint8_t* buffer,
    size_t size,
    esmc_gguf_t** out_gguf);

void esmc_gguf_close(esmc_gguf_t* gguf);

uint32_t esmc_gguf_version(const esmc_gguf_t* gguf);
uint64_t esmc_gguf_tensor_count(const esmc_gguf_t* gguf);
uint64_t esmc_gguf_kv_count(const esmc_gguf_t* gguf);

esmc_status_t esmc_gguf_get_u32(
    const esmc_gguf_t* gguf,
    const char* key,
    uint32_t* out_val);

esmc_status_t esmc_gguf_get_f32(
    const esmc_gguf_t* gguf,
    const char* key,
    float* out_val);

esmc_status_t esmc_gguf_get_str(
    const esmc_gguf_t* gguf,
    const char* key,
    char* out_buf,
    size_t buf_cap);

esmc_status_t esmc_gguf_find_tensor(
    const esmc_gguf_t* gguf,
    const char* name,
    esmc_gguf_tensor_info_t* out_info);

esmc_status_t esmc_gguf_tensor_at(
    const esmc_gguf_t* gguf,
    uint64_t index,
    esmc_gguf_tensor_info_t* out_info);

float esmc_fp16_to_fp32(uint16_t bits);
uint16_t esmc_fp32_to_fp16(float value);

esmc_status_t esmc_gemv_q8_0_scalar(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_gemv_q8_0_simd(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_gemv_q4_0_scalar(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_gemv_q4_0_simd(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_gemv_q8_0_mt(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_gemv_q4_0_mt(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_gemv_f32_simd(
    const float* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

#ifdef __cplusplus
}
#endif

#endif
