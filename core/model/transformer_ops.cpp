#include "exact_smc_extra_quants.h"
#include "exact_smc_gemm.h"
#include "exact_smc_iq_quants.h"
#include "exact_smc_kquants.h"
#include "exact_smc_ternary.h"
#include "exact_smc_transformer.h"

#include <cmath>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

extern "C" void esmc_rmsnorm_scalar(
    const float* x, const float* w, float* out, size_t dim, float eps) {
    if (!x || !w || !out || dim == 0) return;
    float ss = 0.0f;
    for (size_t i = 0; i < dim; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
    for (size_t i = 0; i < dim; ++i) out[i] = x[i] * inv * w[i];
}

extern "C" void esmc_rmsnorm_simd(
    const float* x, const float* w, float* out, size_t dim, float eps) {
    if (!x || !w || !out || dim == 0) return;
#if defined(__aarch64__)
    size_t i = 0;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4u <= dim; i += 4u) {
        const float32x4_t vx = vld1q_f32(x + i);
        acc = vfmaq_f32(acc, vx, vx);
    }
    float ss = vaddvq_f32(acc);
    for (; i < dim; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
    const float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4u <= dim; i += 4u) {
        const float32x4_t r = vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i));
        vst1q_f32(out + i, r);
    }
    for (; i < dim; ++i) out[i] = x[i] * inv * w[i];
#else
    esmc_rmsnorm_scalar(x, w, out, dim, eps);
#endif
}

extern "C" void esmc_rope_apply(
    float* vec, uint32_t n_heads, uint32_t head_dim, uint32_t pos, float theta) {
    if (!vec || head_dim < 2) return;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float* hv = vec + static_cast<size_t>(h) * head_dim;
        for (uint32_t i = 0; i + 1u < head_dim; i += 2u) {
            const float freq = 1.0f / std::pow(theta, static_cast<float>(i) / static_cast<float>(head_dim));
            const float angle = static_cast<float>(pos) * freq;
            const float cs = std::cos(angle);
            const float sn = std::sin(angle);
            const float x0 = hv[i];
            const float x1 = hv[i + 1u];
            hv[i] = x0 * cs - x1 * sn;
            hv[i + 1u] = x0 * sn + x1 * cs;
        }
    }
}

extern "C" void esmc_swiglu_apply(
    const float* gate, const float* up, float* out, size_t dim) {
    if (!gate || !up || !out) return;
    for (size_t i = 0; i < dim; ++i) {
        const float g = gate[i];
        const float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

esmc_status_t esmc_matvec_dispatch(
    const esmc_gguf_tensor_info_t& t, const float* x, float* y, size_t rows, size_t cols) {
    switch (t.type) {
        case ESMC_GGML_F32:
            return esmc_gemv_f32_simd(static_cast<const float*>(t.data), x, y, rows, cols);
        case ESMC_GGML_F16:
            return esmc_gemv_f16_mt(static_cast<const uint16_t*>(t.data), x, y, rows, cols);
        case ESMC_GGML_Q4_0:
            return esmc_gemv_q4_0_simd(t.data, x, y, rows, cols);
        case ESMC_GGML_Q5_0:
            return esmc_gemv_q5_0_mt(t.data, x, y, rows, cols);
        case ESMC_GGML_Q8_0:
            return esmc_gemv_q8_0_simd(t.data, x, y, rows, cols);
        case ESMC_GGML_Q2_K:
            return esmc_gemv_q2_k_mt(t.data, x, y, rows, cols);
        case ESMC_GGML_Q3_K:
            return esmc_gemv_q3_k_mt(t.data, x, y, rows, cols);
        case ESMC_GGML_Q4_K:
            return esmc_gemv_q4_k_mt(t.data, x, y, rows, cols);
        case ESMC_GGML_Q5_K:
            return esmc_gemv_q5_k_mt(t.data, x, y, rows, cols);
        case ESMC_GGML_Q6_K:
            return esmc_gemv_q6_k_mt(t.data, x, y, rows, cols);
        case ESMC_GGML_IQ4_XS:
            return esmc_gemv_iq4_xs_mt(t.data, x, y, rows, cols);
        case ESMC_GGML_TQ1_0:
            return esmc_gemv_tq1_0_lut_mt(static_cast<const esmc_block_tq1_0_t*>(t.data), x, y, rows, cols);
        case ESMC_GGML_TQ2_0:
            return esmc_gemv_tq2_0_lut_mt(static_cast<const esmc_block_tq2_0_t*>(t.data), x, y, rows, cols);
        default:
            return ESMC_ERR_INVALID_ARG;
    }
}

esmc_status_t esmc_gemm_dispatch(
    const esmc_gguf_tensor_info_t& t, const float* x, float* y,
    size_t n_particles, size_t rows, size_t cols) {
    switch (t.type) {
        case ESMC_GGML_F32:
            return esmc_gemm_f32(static_cast<const float*>(t.data), x, y, n_particles, rows, cols);
        case ESMC_GGML_F16:
            return esmc_gemm_f16(static_cast<const uint16_t*>(t.data), x, y, n_particles, rows, cols);
        case ESMC_GGML_Q4_0:
            return esmc_gemm_q4_0(t.data, x, y, n_particles, rows, cols);
        case ESMC_GGML_Q5_0:
            return esmc_gemm_q5_0(t.data, x, y, n_particles, rows, cols);
        case ESMC_GGML_Q8_0:
            return esmc_gemm_q8_0(t.data, x, y, n_particles, rows, cols);
        case ESMC_GGML_Q2_K:
            return esmc_gemm_q2_k(t.data, x, y, n_particles, rows, cols);
        case ESMC_GGML_Q3_K:
            return esmc_gemm_q3_k(t.data, x, y, n_particles, rows, cols);
        case ESMC_GGML_Q4_K:
            return esmc_gemm_q4_k(t.data, x, y, n_particles, rows, cols);
        case ESMC_GGML_Q5_K:
            return esmc_gemm_q5_k(t.data, x, y, n_particles, rows, cols);
        case ESMC_GGML_Q6_K:
            return esmc_gemm_q6_k(t.data, x, y, n_particles, rows, cols);
        case ESMC_GGML_IQ4_XS:
            return esmc_gemm_iq4_xs(t.data, x, y, n_particles, rows, cols);
        default:
            return ESMC_ERR_INVALID_ARG;
    }
}

esmc_status_t esmc_gqa_attention_step(
    esmc_kv_pool_t* kv_pool, uint32_t seq_id, uint32_t pos,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    const float* q, float* out_attn) {
    const uint32_t group = n_heads / n_kv_heads;
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> k_buf(kv_dim, 0.0f);
    std::vector<float> v_buf(kv_dim, 0.0f);
    std::vector<float> scores(static_cast<size_t>(pos) + 1u, 0.0f);

    const uint32_t total_steps = pos + 1u;
    for (uint32_t h = 0; h < n_heads; ++h) {
        const uint32_t kvh = h / group;
        const size_t kv_off = static_cast<size_t>(kvh) * head_dim;
        const float* qh = q + static_cast<size_t>(h) * head_dim;
        float max_s = -INFINITY;
        for (uint32_t t = 0; t < total_steps; ++t) {
            const esmc_status_t rc = esmc_kv_read_token(kv_pool, seq_id, t, k_buf.data(), v_buf.data());
            if (rc != ESMC_OK) return rc;
            const float s = esmc_dot_score_simd(qh, k_buf.data() + kv_off, head_dim) * scale;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }
        float sum_e = 0.0f;
        for (uint32_t t = 0; t < total_steps; ++t) {
            scores[t] = std::exp(scores[t] - max_s);
            sum_e += scores[t];
        }
        const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        float* oh = out_attn + static_cast<size_t>(h) * head_dim;
        for (uint32_t d = 0; d < head_dim; ++d) oh[d] = 0.0f;
        for (uint32_t t = 0; t < total_steps; ++t) {
            const esmc_status_t rc = esmc_kv_read_token(kv_pool, seq_id, t, k_buf.data(), v_buf.data());
            if (rc != ESMC_OK) return rc;
            const float w = scores[t] * inv;
            const float* vh = v_buf.data() + kv_off;
            for (uint32_t d = 0; d < head_dim; ++d) oh[d] += w * vh[d];
        }
    }
    return ESMC_OK;
}
