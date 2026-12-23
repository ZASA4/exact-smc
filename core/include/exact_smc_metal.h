#ifndef EXACT_SMC_METAL_H
#define EXACT_SMC_METAL_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_metal_ctx_t esmc_metal_ctx_t;

typedef enum esmc_metal_quant_t {
    ESMC_METAL_Q8_0 = 0,
    ESMC_METAL_Q4_0 = 1,
    ESMC_METAL_Q4_K = 2,
    ESMC_METAL_Q6_K = 3
} esmc_metal_quant_t;

int esmc_metal_available(void);

esmc_status_t esmc_metal_device_name(char* out_buf, size_t buf_cap);

esmc_status_t esmc_metal_gemv_q8_0(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_gemv_q4_0(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_gemv_q4_k(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_gemv_q6_k(
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_gemm_q8_0(
    const void* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_gemm_q4_0(
    const void* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_gemm_q4_k(
    const void* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_gemm_q6_k(
    const void* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_ctx_create(
    esmc_metal_quant_t quant,
    size_t rows,
    size_t cols,
    esmc_metal_ctx_t** out_ctx);

void esmc_metal_ctx_destroy(esmc_metal_ctx_t* ctx);

void* esmc_metal_ctx_weights_ptr(esmc_metal_ctx_t* ctx);

float* esmc_metal_ctx_x_ptr(esmc_metal_ctx_t* ctx);

float* esmc_metal_ctx_y_ptr(esmc_metal_ctx_t* ctx);

esmc_status_t esmc_metal_ctx_dispatch(
    esmc_metal_ctx_t* ctx,
    uint32_t repeat_count);

esmc_status_t esmc_metal_bench_gemv(
    esmc_metal_quant_t quant,
    const void* weights,
    const float* x,
    float* y,
    size_t rows,
    size_t cols,
    uint32_t warmup_iters,
    uint32_t bench_iters,
    double* out_gbs);

esmc_status_t esmc_metal_bench_gemm(
    esmc_metal_quant_t quant,
    const void* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols,
    uint32_t warmup_iters,
    uint32_t bench_iters,
    double* out_effective_gbs);

esmc_status_t esmc_metal_gemv_fused_qkv_q8_0(
    const void* w_q,
    const void* w_k,
    const void* w_v,
    const float* x,
    float* out_q,
    float* out_k,
    float* out_v,
    size_t q_rows,
    size_t kv_rows,
    size_t cols);

esmc_status_t esmc_metal_gemv_fused_qkv_q4_k(
    const void* w_q,
    const void* w_k,
    const void* w_v,
    const float* x,
    float* out_q,
    float* out_k,
    float* out_v,
    size_t q_rows,
    size_t kv_rows,
    size_t cols);

esmc_status_t esmc_metal_gemv_fused_swiglu_q8_0(
    const void* w_gate,
    const void* w_up,
    const float* x,
    float* out_y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_gemv_fused_swiglu_q4_k(
    const void* w_gate,
    const void* w_up,
    const float* x,
    float* out_y,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_bench_fused_swiglu(
    esmc_metal_quant_t quant,
    const void* w_gate,
    const void* w_up,
    const float* x,
    float* out_y,
    size_t rows,
    size_t cols,
    uint32_t warmup_iters,
    uint32_t bench_iters,
    double* out_gbs);

esmc_status_t esmc_metal_gemm_mma_q8_0(
    const void* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_gemm_mma_q4_0(
    const void* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_gemm_mma_q4_k(
    const void* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_gemm_mma_q6_k(
    const void* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols);

esmc_status_t esmc_metal_bench_gemm_mma(
    esmc_metal_quant_t quant,
    const void* weights,
    const float* x,
    float* y,
    size_t n_particles,
    size_t rows,
    size_t cols,
    uint32_t warmup_iters,
    uint32_t bench_iters,
    double* out_effective_gbs);

typedef struct esmc_metal_resident_layer_t esmc_metal_resident_layer_t;

esmc_status_t esmc_metal_resident_layer_create(
    size_t dim,
    size_t kv_dim,
    size_t ffn_dim,
    float rms_eps,
    const float* rms1_w,
    const float* rms2_w,
    const void* w_q_q8,
    const void* w_k_q8,
    const void* w_v_q8,
    const void* w_gate_q8,
    const void* w_up_q8,
    const void* w_down_q8,
    esmc_metal_resident_layer_t** out_layer);

void esmc_metal_resident_layer_destroy(esmc_metal_resident_layer_t* layer);

esmc_status_t esmc_metal_resident_layer_step(
    esmc_metal_resident_layer_t* layer,
    const float* x,
    float* out_y,
    float* out_k,
    float* out_v);

esmc_status_t esmc_metal_resident_layer_bench(
    esmc_metal_resident_layer_t* layer,
    const float* x,
    float* out_y,
    uint32_t warmup_iters,
    uint32_t bench_iters,
    double* out_avg_us);

#ifdef __cplusplus
}
#endif

#endif
