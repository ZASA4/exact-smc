#ifndef EXACT_SMC_TERNARY_H
#define EXACT_SMC_TERNARY_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

// Exact ggml-spec TQ2_0: 256 trits, 4 trits/byte (2-bit code: 0->-1, 1->0, 2->+1), fp16 scale.
// 66 bytes / 256 trits = 2.0625 bits/weight (15.52x compression vs FP32).
typedef struct esmc_block_tq2_0_t {
    uint8_t qs[64];
    uint16_t d;
} esmc_block_tq2_0_t;

// Exact ggml-spec TQ1_0: 256 trits, qs[48] base-3 (5 trits/byte = 240) + qh[4] 2-bit (16), fp16 scale.
// 54 bytes / 256 trits = 1.6875 bits/weight (18.96x compression vs FP32).
typedef struct esmc_block_tq1_0_t {
    uint8_t qs[48];
    uint8_t qh[4];
    uint16_t d;
} esmc_block_tq1_0_t;

#ifdef __cplusplus
static_assert(sizeof(esmc_block_tq2_0_t) == 66, "block_tq2_0 must be 66 bytes");
static_assert(sizeof(esmc_block_tq1_0_t) == 54, "block_tq1_0 must be 54 bytes");
#endif

esmc_status_t esmc_pack_tq2_0(const int8_t trits[256], uint16_t d_f16, esmc_block_tq2_0_t* out);
void esmc_unpack_tq2_0(const esmc_block_tq2_0_t* blk, int8_t out_trits[256]);

esmc_status_t esmc_pack_tq1_0(const int8_t trits[256], uint16_t d_f16, esmc_block_tq1_0_t* out);
void esmc_unpack_tq1_0(const esmc_block_tq1_0_t* blk, int8_t out_trits[256]);

esmc_status_t esmc_gemv_tq2_0_scalar(
    const esmc_block_tq2_0_t* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gemv_tq1_0_scalar(
    const esmc_block_tq1_0_t* weights, const float* x, float* y, size_t rows, size_t cols);

// T-MAC style multiplication-free NEON vqtbl1q LUT GEMV (portable fallback on non-ARM64).
esmc_status_t esmc_gemv_tq2_0_lut_mt(
    const esmc_block_tq2_0_t* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gemv_tq1_0_lut_mt(
    const esmc_block_tq1_0_t* weights, const float* x, float* y, size_t rows, size_t cols);

// Metal GPU ternary GEMV (falls back to CPU LUT on Linux/sanitizers/nil device).
esmc_status_t esmc_metal_gemv_tq2_0(
    const esmc_block_tq2_0_t* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_metal_gemv_tq1_0(
    const esmc_block_tq1_0_t* weights, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_metal_bench_ternary(
    int is_tq1, const void* weights, const float* x, float* y,
    size_t rows, size_t cols, uint32_t warmup_iters, uint32_t bench_iters, double* out_gbs);

#ifdef __cplusplus
}
#endif

#endif
