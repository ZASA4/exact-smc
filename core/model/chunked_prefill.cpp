#include "exact_smc_prefill.h"
#include "exact_smc_gemm.h"
#include "exact_smc_transformer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

bool validate_cfg(const esmc_prefill_cfg_t* cfg) {
    if (!cfg || cfg->dim == 0 || cfg->ffn_dim == 0 || cfg->n_heads == 0 ||
        cfg->n_kv_heads == 0 || cfg->head_dim == 0) return false;
    if ((cfg->n_heads % cfg->n_kv_heads) != 0) return false;
    if (cfg->dim != cfg->n_heads * cfg->head_dim) return false;
    if (cfg->kv_dim != cfg->n_kv_heads * cfg->head_dim) return false;
    if ((cfg->dim % 32u) != 0 || (cfg->ffn_dim % 32u) != 0) return false;
    return true;
}

esmc_status_t attend_seq(
    const esmc_prefill_cfg_t* cfg,
    esmc_kv_pool_t* pool,
    uint32_t seq_id,
    uint32_t query_pos,
    const float* q_vec,
    float* out_vec) {
    const uint32_t hd = cfg->head_dim;
    const uint32_t kv_dim = cfg->kv_dim;
    const uint32_t group = cfg->n_heads / cfg->n_kv_heads;
    const uint32_t seq_len = query_pos + 1u;
    const float inv_sqrt_d = 1.0f / std::sqrt(float(hd));

    std::vector<float> k_buf(kv_dim), v_buf(kv_dim), scores(seq_len);
    std::fill(out_vec, out_vec + cfg->dim, 0.0f);

    // Load keys/values once via kv_read_token and compute exact causal GQA attention.
    std::vector<float> k_hist(size_t(seq_len) * kv_dim);
    std::vector<float> v_hist(size_t(seq_len) * kv_dim);
    for (uint32_t t = 0; t < seq_len; ++t) {
        const esmc_status_t rc = esmc_kv_read_token(pool, seq_id, t, k_buf.data(), v_buf.data());
        if (rc != ESMC_OK) return rc;
        std::copy(k_buf.begin(), k_buf.end(), k_hist.begin() + size_t(t) * kv_dim);
        std::copy(v_buf.begin(), v_buf.end(), v_hist.begin() + size_t(t) * kv_dim);
    }

    for (uint32_t h = 0; h < cfg->n_heads; ++h) {
        const uint32_t kvh = h / group;
        const size_t kv_off = size_t(kvh) * hd;
        const float* qh = q_vec + size_t(h) * hd;
        float max_s = -std::numeric_limits<float>::infinity();
        for (uint32_t t = 0; t < seq_len; ++t) {
            const float* kt = k_hist.data() + size_t(t) * kv_dim + kv_off;
            float dot = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) dot += qh[d] * kt[d];
            scores[t] = dot * inv_sqrt_d;
            max_s = std::max(max_s, scores[t]);
        }
        double denom = 0.0;
        for (uint32_t t = 0; t < seq_len; ++t) {
            scores[t] = float(std::exp(double(scores[t] - max_s)));
            denom += scores[t];
        }
        const double inv_d = (denom > 0.0) ? (1.0 / denom) : 0.0;
        float* oh = out_vec + size_t(h) * hd;
        for (uint32_t t = 0; t < seq_len; ++t) {
            const float w = float(double(scores[t]) * inv_d);
            const float* vt = v_hist.data() + size_t(t) * kv_dim + kv_off;
            for (uint32_t d = 0; d < hd; ++d) oh[d] += w * vt[d];
        }
    }
    return ESMC_OK;
}

}

extern "C" esmc_status_t esmc_step_mixed_batch(
    const esmc_prefill_cfg_t* cfg,
    const esmc_prefill_layer_t* layer,
    esmc_kv_pool_t* kv_pool,
    uint32_t prefill_seq_id,
    uint32_t prefill_start_pos,
    uint32_t n_prefill,
    const uint32_t* decode_seq_ids,
    const uint32_t* decode_pos,
    uint32_t n_decode,
    const float* x_in,
    float* x_out) {
    if (!validate_cfg(cfg) || !layer || !kv_pool || !x_in || !x_out) return ESMC_ERR_INVALID_ARG;
    if (!layer->rms_attn || !layer->rms_ffn || !layer->w_q_q8 || !layer->w_k_q8 ||
        !layer->w_v_q8 || !layer->w_o_q8 || !layer->w_gate_q8 || !layer->w_up_q8 || !layer->w_down_q8) {
        return ESMC_ERR_INVALID_ARG;
    }
    if (n_decode > 0 && (!decode_seq_ids || !decode_pos)) return ESMC_ERR_INVALID_ARG;
    const size_t B = size_t(n_prefill) + size_t(n_decode);
    if (B == 0) return ESMC_OK;

    const size_t dim = cfg->dim;
    const size_t kv_dim = cfg->kv_dim;
    const size_t ffn = cfg->ffn_dim;

    std::vector<float> xn(B * dim);
    for (size_t i = 0; i < B; ++i) {
        esmc_rmsnorm_simd(x_in + i * dim, layer->rms_attn, xn.data() + i * dim, dim, cfg->rms_eps);
    }

    // Unified Q, K, V batched GEMMs across prefill chunk + decode particles.
    std::vector<float> q(B * dim), k(B * kv_dim), v(B * kv_dim);
    esmc_status_t rc = esmc_gemm_q8_0(layer->w_q_q8, xn.data(), q.data(), B, dim, dim);
    if (rc == ESMC_OK) rc = esmc_gemm_q8_0(layer->w_k_q8, xn.data(), k.data(), B, kv_dim, dim);
    if (rc == ESMC_OK) rc = esmc_gemm_q8_0(layer->w_v_q8, xn.data(), v.data(), B, kv_dim, dim);
    if (rc != ESMC_OK) return rc;

    for (uint32_t i = 0; i < n_prefill; ++i) {
        const uint32_t pos = prefill_start_pos + i;
        esmc_rope_apply(q.data() + size_t(i) * dim, cfg->n_heads, cfg->head_dim, pos, cfg->rope_theta);
        esmc_rope_apply(k.data() + size_t(i) * kv_dim, cfg->n_kv_heads, cfg->head_dim, pos, cfg->rope_theta);
        rc = esmc_kv_append_token(kv_pool, prefill_seq_id, k.data() + size_t(i) * kv_dim, v.data() + size_t(i) * kv_dim);
        if (rc != ESMC_OK) return rc;
    }
    for (uint32_t j = 0; j < n_decode; ++j) {
        const size_t row = size_t(n_prefill) + j;
        const uint32_t pos = decode_pos[j];
        esmc_rope_apply(q.data() + row * dim, cfg->n_heads, cfg->head_dim, pos, cfg->rope_theta);
        esmc_rope_apply(k.data() + row * kv_dim, cfg->n_kv_heads, cfg->head_dim, pos, cfg->rope_theta);
        rc = esmc_kv_append_token(kv_pool, decode_seq_ids[j], k.data() + row * kv_dim, v.data() + row * kv_dim);
        if (rc != ESMC_OK) return rc;
    }

    std::vector<float> attn_out(B * dim);
    for (uint32_t i = 0; i < n_prefill; ++i) {
        rc = attend_seq(cfg, kv_pool, prefill_seq_id, prefill_start_pos + i,
                        q.data() + size_t(i) * dim, attn_out.data() + size_t(i) * dim);
        if (rc != ESMC_OK) return rc;
    }
    for (uint32_t j = 0; j < n_decode; ++j) {
        const size_t row = size_t(n_prefill) + j;
        rc = attend_seq(cfg, kv_pool, decode_seq_ids[j], decode_pos[j],
                        q.data() + row * dim, attn_out.data() + row * dim);
        if (rc != ESMC_OK) return rc;
    }

    // Unified O-projection + residual.
    std::vector<float> o_proj(B * dim), h(B * dim);
    rc = esmc_gemm_q8_0(layer->w_o_q8, attn_out.data(), o_proj.data(), B, dim, dim);
    if (rc != ESMC_OK) return rc;
    for (size_t i = 0; i < B * dim; ++i) h[i] = x_in[i] + o_proj[i];

    // Unified FFN RMSNorm + Gate/Up + SwiGLU + Down + residual.
    for (size_t i = 0; i < B; ++i) {
        esmc_rmsnorm_simd(h.data() + i * dim, layer->rms_ffn, xn.data() + i * dim, dim, cfg->rms_eps);
    }
    std::vector<float> gate(B * ffn), up(B * ffn), swi(B * ffn), down(B * dim);
    rc = esmc_gemm_q8_0(layer->w_gate_q8, xn.data(), gate.data(), B, ffn, dim);
    if (rc == ESMC_OK) rc = esmc_gemm_q8_0(layer->w_up_q8, xn.data(), up.data(), B, ffn, dim);
    if (rc != ESMC_OK) return rc;
    for (size_t i = 0; i < B; ++i) {
        esmc_swiglu_apply(gate.data() + i * ffn, up.data() + i * ffn, swi.data() + i * ffn, ffn);
    }
    rc = esmc_gemm_q8_0(layer->w_down_q8, swi.data(), down.data(), B, dim, ffn);
    if (rc != ESMC_OK) return rc;
    for (size_t i = 0; i < B * dim; ++i) x_out[i] = h[i] + down[i];
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_chunked_prefill_layer(
    const esmc_prefill_cfg_t* cfg,
    const esmc_prefill_layer_t* layer,
    esmc_kv_pool_t* kv_pool,
    uint32_t seq_id,
    const float* prompt_x,
    uint32_t prompt_len,
    uint32_t chunk_size,
    float* out_x) {
    if (!cfg || !prompt_x || !out_x || prompt_len == 0) return ESMC_ERR_INVALID_ARG;
    const uint32_t cs = (chunk_size > 0) ? chunk_size : (cfg->default_chunk_size > 0 ? cfg->default_chunk_size : 64u);
    for (uint32_t pos = 0; pos < prompt_len; pos += cs) {
        const uint32_t cur = std::min(cs, prompt_len - pos);
        const esmc_status_t rc = esmc_step_mixed_batch(
            cfg, layer, kv_pool, seq_id, pos, cur, nullptr, nullptr, 0u,
            prompt_x + size_t(pos) * cfg->dim, out_x + size_t(pos) * cfg->dim);
        if (rc != ESMC_OK) return rc;
    }
    return ESMC_OK;
}
