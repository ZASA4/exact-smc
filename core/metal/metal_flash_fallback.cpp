#include "exact_smc_flash.h"

extern "C" esmc_status_t esmc_flash_decode_metal_batched(
    const esmc_kv_pool_t* pool,
    const uint32_t* seq_ids,
    uint32_t n_particles,
    const float* queries,
    float inv_sqrt_d,
    float* out_attn,
    esmc_flash_telemetry_t* out_telemetry) {
    return esmc_flash_decode_batched(
        pool, seq_ids, n_particles, queries, inv_sqrt_d, out_attn, out_telemetry);
}

extern "C" esmc_status_t esmc_flash_decode_metal_gqa_batched(
    const esmc_kv_pool_t* pool,
    const uint32_t* seq_ids,
    uint32_t n_particles,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    const float* queries,
    float inv_sqrt_d,
    float* out_attn,
    esmc_flash_telemetry_t* out_telemetry) {
    return esmc_flash_decode_gqa_batched(
        pool, seq_ids, n_particles, n_heads, n_kv_heads, head_dim,
        queries, inv_sqrt_d, out_attn, out_telemetry);
}

extern "C" esmc_status_t esmc_flash_decode_metal_mma_bench(
    const esmc_kv_pool_t* pool,
    const uint32_t* seq_ids,
    uint32_t n_particles,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    const float* queries,
    float inv_sqrt_d,
    uint32_t warmup_iters,
    uint32_t bench_iters,
    float* out_attn,
    double* out_gflops) {
    (void)warmup_iters;
    (void)bench_iters;
    if (out_gflops) *out_gflops = 0.0;
    return esmc_flash_decode_gqa_batched(
        pool, seq_ids, n_particles, n_heads, n_kv_heads, head_dim,
        queries, inv_sqrt_d, out_attn, nullptr);
}
