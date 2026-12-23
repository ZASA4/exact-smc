#include "exact_smc_gemm.h"
#include "exact_smc_gguf.h"
#include "exact_smc_kquants.h"
#include "exact_smc_pool.h"

#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

inline uint16_t read_u16_le(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = static_cast<uint8_t>(q[j] & 63u);
        *m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline void accum_block_4p(
    const float* w_blk, const float* x_base, size_t n_particles,
    size_t rows, size_t cols, size_t row, size_t k_off, size_t len, float* y) {
    size_t p = 0;
#if defined(__aarch64__)
    for (; p + 4u <= n_particles; p += 4u) {
        const float* x0 = x_base + (p + 0u) * cols + k_off;
        const float* x1 = x_base + (p + 1u) * cols + k_off;
        const float* x2 = x_base + (p + 2u) * cols + k_off;
        const float* x3 = x_base + (p + 3u) * cols + k_off;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        size_t i = 0;
        for (; i + 4u <= len; i += 4u) {
            const float32x4_t wv = vld1q_f32(w_blk + i);
            a0 = vfmaq_f32(a0, wv, vld1q_f32(x0 + i));
            a1 = vfmaq_f32(a1, wv, vld1q_f32(x1 + i));
            a2 = vfmaq_f32(a2, wv, vld1q_f32(x2 + i));
            a3 = vfmaq_f32(a3, wv, vld1q_f32(x3 + i));
        }
        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
        for (; i < len; ++i) {
            const float w = w_blk[i];
            s0 += w * x0[i]; s1 += w * x1[i]; s2 += w * x2[i]; s3 += w * x3[i];
        }
        y[(p + 0u) * rows + row] += s0;
        y[(p + 1u) * rows + row] += s1;
        y[(p + 2u) * rows + row] += s2;
        y[(p + 3u) * rows + row] += s3;
    }
#endif
    for (; p < n_particles; ++p) {
        const float* xp = x_base + p * cols + k_off;
#if defined(__aarch64__)
        float32x4_t a = vdupq_n_f32(0.0f);
        size_t i = 0;
        for (; i + 4u <= len; i += 4u) a = vfmaq_f32(a, vld1q_f32(w_blk + i), vld1q_f32(xp + i));
        float s = vaddvq_f32(a);
        for (; i < len; ++i) s += w_blk[i] * xp[i];
#else
        float s = 0.0f;
        for (size_t i = 0; i < len; ++i) s += w_blk[i] * xp[i];
#endif
        y[p * rows + row] += s;
    }
}

struct GemmTask {
    const uint8_t* weights;
    const float* x;
    float* y;
    size_t n_particles;
    size_t rows;
    size_t cols;
    size_t blocks;
};

void gemm_f32_worker(size_t start, size_t end, void* raw) {
    auto* t = static_cast<GemmTask*>(raw);
    const auto* w = reinterpret_cast<const float*>(t->weights);
    for (size_t r = start; r < end; ++r) {
        for (size_t p = 0; p < t->n_particles; ++p) t->y[p * t->rows + r] = 0.0f;
        accum_block_4p(w + r * t->cols, t->x, t->n_particles, t->rows, t->cols, r, 0u, t->cols, t->y);
    }
}

void gemm_q8_worker(size_t start, size_t end, void* raw) {
    auto* t = static_cast<GemmTask*>(raw);
    float w_blk[32];
    for (size_t r = start; r < end; ++r) {
        for (size_t p = 0; p < t->n_particles; ++p) t->y[p * t->rows + r] = 0.0f;
        const uint8_t* row_ptr = t->weights + r * t->blocks * 34u;
        for (size_t b = 0; b < t->blocks; ++b) {
            const uint8_t* blk = row_ptr + b * 34u;
            const float d = esmc_fp16_to_fp32(read_u16_le(blk));
            const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
            for (size_t i = 0; i < 32u; ++i) w_blk[i] = d * static_cast<float>(qs[i]);
            accum_block_4p(w_blk, t->x, t->n_particles, t->rows, t->cols, r, b * 32u, 32u, t->y);
        }
    }
}

void gemm_q4_worker(size_t start, size_t end, void* raw) {
    auto* t = static_cast<GemmTask*>(raw);
    float w_blk[32];
    for (size_t r = start; r < end; ++r) {
        for (size_t p = 0; p < t->n_particles; ++p) t->y[p * t->rows + r] = 0.0f;
        const uint8_t* row_ptr = t->weights + r * t->blocks * 18u;
        for (size_t b = 0; b < t->blocks; ++b) {
            const uint8_t* blk = row_ptr + b * 18u;
            const float d = esmc_fp16_to_fp32(read_u16_le(blk));
            const uint8_t* qs = blk + 2;
            for (size_t i = 0; i < 16u; ++i) {
                w_blk[i] = d * static_cast<float>(static_cast<int>(qs[i] & 0x0Fu) - 8);
                w_blk[i + 16u] = d * static_cast<float>(static_cast<int>(qs[i] >> 4) - 8);
            }
            accum_block_4p(w_blk, t->x, t->n_particles, t->rows, t->cols, r, b * 32u, 32u, t->y);
        }
    }
}

void gemm_q4_k_worker(size_t start, size_t end, void* raw) {
    auto* t = static_cast<GemmTask*>(raw);
    const auto* w_rows = reinterpret_cast<const esmc_block_q4_K_t*>(t->weights);
    float w_blk[256];
    for (size_t r = start; r < end; ++r) {
        for (size_t p = 0; p < t->n_particles; ++p) t->y[p * t->rows + r] = 0.0f;
        const esmc_block_q4_K_t* row = w_rows + r * t->blocks;
        for (size_t b = 0; b < t->blocks; ++b) {
            const esmc_block_q4_K_t& blk = row[b];
            const float d = esmc_fp16_to_fp32(blk.d);
            const float dmin = esmc_fp16_to_fp32(blk.dmin);
            const uint8_t* q = blk.qs;
            int is = 0;
            for (size_t j = 0; j < 256u; j += 64u) {
                uint8_t sc = 0, m = 0;
                get_scale_min_k4(is, blk.scales, &sc, &m);
                const float d1 = d * static_cast<float>(sc);
                const float m1 = -dmin * static_cast<float>(m);
                get_scale_min_k4(is + 1, blk.scales, &sc, &m);
                const float d2 = d * static_cast<float>(sc);
                const float m2 = -dmin * static_cast<float>(m);
                for (size_t l = 0; l < 32u; ++l) {
                    w_blk[j + l] = d1 * static_cast<float>(q[l] & 0x0Fu) + m1;
                    w_blk[j + 32u + l] = d2 * static_cast<float>(q[l] >> 4) + m2;
                }
                q += 32;
                is += 2;
            }
            accum_block_4p(w_blk, t->x, t->n_particles, t->rows, t->cols, r, b * 256u, 256u, t->y);
        }
    }
}

void gemm_q6_k_worker(size_t start, size_t end, void* raw) {
    auto* t = static_cast<GemmTask*>(raw);
    const auto* w_rows = reinterpret_cast<const esmc_block_q6_K_t*>(t->weights);
    float w_blk[256];
    for (size_t r = start; r < end; ++r) {
        for (size_t p = 0; p < t->n_particles; ++p) t->y[p * t->rows + r] = 0.0f;
        const esmc_block_q6_K_t* row = w_rows + r * t->blocks;
        for (size_t b = 0; b < t->blocks; ++b) {
            const esmc_block_q6_K_t& blk = row[b];
            const float d = esmc_fp16_to_fp32(blk.d);
            const uint8_t* ql = blk.ql;
            const uint8_t* qh = blk.qh;
            const int8_t* sc = blk.scales;
            for (size_t n = 0; n < 256u; n += 128u) {
                for (size_t l = 0; l < 32u; ++l) {
                    const size_t is = l / 16u;
                    const int q1 = static_cast<int>((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    const int q2 = static_cast<int>((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    const int q4 = static_cast<int>((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    w_blk[n + l] = d * static_cast<float>(sc[is + 0u]) * static_cast<float>(q1);
                    w_blk[n + l + 32u] = d * static_cast<float>(sc[is + 2u]) * static_cast<float>(q2);
                    w_blk[n + l + 64u] = d * static_cast<float>(sc[is + 4u]) * static_cast<float>(q3);
                    w_blk[n + l + 96u] = d * static_cast<float>(sc[is + 6u]) * static_cast<float>(q4);
                }
                ql += 64;
                qh += 32;
                sc += 8;
            }
            accum_block_4p(w_blk, t->x, t->n_particles, t->rows, t->cols, r, b * 256u, 256u, t->y);
        }
    }
}

esmc_status_t dispatch_cpu_gemm(
    const void* weights, const float* x, float* y,
    size_t n_particles, size_t rows, size_t cols, size_t block_elems, esmc_parallel_fn_t fn) {
    if (!weights || !x || !y || n_particles == 0 || cols == 0) return ESMC_ERR_INVALID_ARG;
    if (block_elems > 0 && (cols % block_elems) != 0) return ESMC_ERR_INVALID_ARG;
    if (rows == 0) return ESMC_OK;
    GemmTask task{
        static_cast<const uint8_t*>(weights), x, y, n_particles, rows, cols,
        block_elems > 0 ? (cols / block_elems) : 0u};
    const size_t grain = (rows >= 64u) ? 8u : 1u;
    return esmc_parallel_for(rows, grain, fn, &task);
}

}

extern "C" esmc_status_t esmc_gemm_f32(
    const float* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return dispatch_cpu_gemm(w, x, y, n, r, c, 0u, gemm_f32_worker);
}
extern "C" esmc_status_t esmc_gemm_q8_0(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return dispatch_cpu_gemm(w, x, y, n, r, c, 32u, gemm_q8_worker);
}
extern "C" esmc_status_t esmc_gemm_q4_0(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return dispatch_cpu_gemm(w, x, y, n, r, c, 32u, gemm_q4_worker);
}
extern "C" esmc_status_t esmc_gemm_q4_k(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return dispatch_cpu_gemm(w, x, y, n, r, c, 256u, gemm_q4_k_worker);
}
extern "C" esmc_status_t esmc_gemm_q6_k(
    const void* w, const float* x, float* y, size_t n, size_t r, size_t c) {
    return dispatch_cpu_gemm(w, x, y, n, r, c, 256u, gemm_q6_k_worker);
}
