#include "exact_smc_flash.h"
#include "model_internal.hpp"

#include <cmath>
#include <cstring>
#include <vector>

extern "C" esmc_status_t esmc_model_decode_batch(
    esmc_transformer_t* m,
    const uint32_t* seq_ids,
    const uint32_t* token_ids,
    uint32_t pos,
    uint32_t n_particles,
    float* out_logits) {
    if (!m || !seq_ids || !token_ids || !out_logits || n_particles == 0 ||
        pos >= m->cfg.max_seq_len) {
        return ESMC_ERR_INVALID_ARG;
    }

    const esmc_model_config_t& c = m->cfg;
    const size_t hd = c.hidden_dim;
    const size_t fd = c.ffn_dim;
    const size_t kv_dim = static_cast<size_t>(c.n_kv_heads) * c.head_dim;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(c.head_dim));

    std::vector<std::vector<uint32_t>> layer_sids(c.n_layers, std::vector<uint32_t>(n_particles));
    for (uint32_t p = 0; p < n_particles; ++p) {
        if (token_ids[p] >= c.vocab_size) return ESMC_ERR_INVALID_ARG;
        auto it = m->seq_map.find(seq_ids[p]);
        if (it == m->seq_map.end()) return ESMC_ERR_NOT_FOUND;
        for (uint32_t l = 0; l < c.n_layers; ++l) {
            layer_sids[l][p] = it->second[l];
        }
    }

    std::vector<float> x(static_cast<size_t>(n_particles) * hd);
    std::vector<float> xb(static_cast<size_t>(n_particles) * hd);
    std::vector<float> q(static_cast<size_t>(n_particles) * hd);
    std::vector<float> k(static_cast<size_t>(n_particles) * kv_dim);
    std::vector<float> v(static_cast<size_t>(n_particles) * kv_dim);
    std::vector<float> attn(static_cast<size_t>(n_particles) * hd);
    std::vector<float> proj(static_cast<size_t>(n_particles) * hd);
    std::vector<float> gate(static_cast<size_t>(n_particles) * fd);
    std::vector<float> up(static_cast<size_t>(n_particles) * fd);
    std::vector<float> act(static_cast<size_t>(n_particles) * fd);

    const float* emb_table = static_cast<const float*>(m->tok_embd.data);
    for (uint32_t p = 0; p < n_particles; ++p) {
        std::memcpy(x.data() + p * hd, emb_table + static_cast<size_t>(token_ids[p]) * hd, hd * sizeof(float));
    }

    for (uint32_t l = 0; l < c.n_layers; ++l) {
        const esmc_layer_weights_t& lw = m->layers[l];
        const auto* an = static_cast<const float*>(lw.attn_norm.data);
        for (uint32_t p = 0; p < n_particles; ++p) {
            esmc_rmsnorm_simd(x.data() + p * hd, an, xb.data() + p * hd, hd, c.rms_norm_eps);
        }
        if (esmc_gemm_dispatch(lw.wq, xb.data(), q.data(), n_particles, hd, hd) != ESMC_OK ||
            esmc_gemm_dispatch(lw.wk, xb.data(), k.data(), n_particles, kv_dim, hd) != ESMC_OK ||
            esmc_gemm_dispatch(lw.wv, xb.data(), v.data(), n_particles, kv_dim, hd) != ESMC_OK) {
            return ESMC_ERR_INVALID_ARG;
        }
        for (uint32_t p = 0; p < n_particles; ++p) {
            esmc_rope_apply(q.data() + p * hd, c.n_heads, c.head_dim, pos, c.rope_theta);
            esmc_rope_apply(k.data() + p * kv_dim, c.n_kv_heads, c.head_dim, pos, c.rope_theta);
            if (esmc_kv_append_token(m->kv_pools[l], layer_sids[l][p],
                                     k.data() + p * kv_dim, v.data() + p * kv_dim) != ESMC_OK) {
                return ESMC_ERR_INVALID_ARG;
            }
        }
        if (esmc_flash_decode_gqa_batched(
                m->kv_pools[l], layer_sids[l].data(), n_particles,
                c.n_heads, c.n_kv_heads, c.head_dim, q.data(), inv_sqrt_d, attn.data(), nullptr) != ESMC_OK) {
            return ESMC_ERR_INVALID_ARG;
        }
        if (esmc_gemm_dispatch(lw.wo, attn.data(), proj.data(), n_particles, hd, hd) != ESMC_OK) {
            return ESMC_ERR_INVALID_ARG;
        }
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

        const auto* fn = static_cast<const float*>(lw.ffn_norm.data);
        for (uint32_t p = 0; p < n_particles; ++p) {
            esmc_rmsnorm_simd(x.data() + p * hd, fn, xb.data() + p * hd, hd, c.rms_norm_eps);
        }
        if (esmc_gemm_dispatch(lw.w_gate, xb.data(), gate.data(), n_particles, fd, hd) != ESMC_OK ||
            esmc_gemm_dispatch(lw.w_up, xb.data(), up.data(), n_particles, fd, hd) != ESMC_OK) {
            return ESMC_ERR_INVALID_ARG;
        }
        esmc_swiglu_apply(gate.data(), up.data(), act.data(), act.size());
        if (esmc_gemm_dispatch(lw.w_down, act.data(), proj.data(), n_particles, hd, fd) != ESMC_OK) {
            return ESMC_ERR_INVALID_ARG;
        }
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
    }

    const auto* on = static_cast<const float*>(m->out_norm.data);
    for (uint32_t p = 0; p < n_particles; ++p) {
        esmc_rmsnorm_simd(x.data() + p * hd, on, xb.data() + p * hd, hd, c.rms_norm_eps);
    }
    return esmc_gemm_dispatch(m->out_proj, xb.data(), out_logits, n_particles, c.vocab_size, hd);
}
