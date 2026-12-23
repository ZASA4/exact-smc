#include "exact_smc_transformer.h"

#include <cstdio>
#include <cstring>
#include <new>
#include <unordered_map>
#include <vector>

esmc_status_t esmc_matvec_dispatch(
    const esmc_gguf_tensor_info_t& t, const float* x, float* y, size_t rows, size_t cols);
esmc_status_t esmc_gqa_attention_step(
    esmc_kv_pool_t* kv_pool,
    uint32_t seq_id,
    uint32_t pos,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    const float* q,
    float* out_attn);

namespace {

struct LayerWeights {
    esmc_gguf_tensor_info_t attn_norm;
    esmc_gguf_tensor_info_t wq;
    esmc_gguf_tensor_info_t wk;
    esmc_gguf_tensor_info_t wv;
    esmc_gguf_tensor_info_t wo;
    esmc_gguf_tensor_info_t ffn_norm;
    esmc_gguf_tensor_info_t w_gate;
    esmc_gguf_tensor_info_t w_up;
    esmc_gguf_tensor_info_t w_down;
};

bool load_tensor(const esmc_gguf_t* g, const char* name, esmc_gguf_tensor_info_t* out) {
    return esmc_gguf_find_tensor(g, name, out) == ESMC_OK;
}

bool load_layer_tensor(const esmc_gguf_t* g, uint32_t layer, const char* suffix, esmc_gguf_tensor_info_t* out) {
    char name[128];
    std::snprintf(name, sizeof(name), "blk.%u.%s", layer, suffix);
    return load_tensor(g, name, out);
}

}

struct esmc_transformer_t {
    esmc_model_config_t cfg{};
    esmc_gguf_tensor_info_t tok_embd{};
    esmc_gguf_tensor_info_t out_norm{};
    esmc_gguf_tensor_info_t out_proj{};
    std::vector<LayerWeights> layers;
    std::vector<esmc_kv_pool_t*> kv_pools;
    std::unordered_map<uint32_t, std::vector<uint32_t>> seq_map;
    uint32_t next_seq_id = 1;

    ~esmc_transformer_t() {
        for (auto* p : kv_pools) {
            if (p != nullptr) esmc_kv_pool_destroy(p);
        }
    }
};

extern "C" esmc_status_t esmc_transformer_create(
    const esmc_gguf_t* gguf,
    uint32_t tokens_per_page,
    uint32_t max_pages_per_layer,
    esmc_transformer_t** out_model) {
    if (!gguf || !out_model || tokens_per_page == 0 || max_pages_per_layer == 0) {
        return ESMC_ERR_INVALID_ARG;
    }

    auto* m = new (std::nothrow) esmc_transformer_t();
    if (!m) return ESMC_ERR_OUT_OF_MEMORY;

    esmc_model_config_t& c = m->cfg;
    if (esmc_gguf_get_u32(gguf, "llama.embedding_length", &c.hidden_dim) != ESMC_OK ||
        esmc_gguf_get_u32(gguf, "llama.feed_forward_length", &c.ffn_dim) != ESMC_OK ||
        esmc_gguf_get_u32(gguf, "llama.block_count", &c.n_layers) != ESMC_OK ||
        esmc_gguf_get_u32(gguf, "llama.attention.head_count", &c.n_heads) != ESMC_OK ||
        esmc_gguf_get_u32(gguf, "llama.vocab_size", &c.vocab_size) != ESMC_OK) {
        delete m;
        return ESMC_ERR_NOT_FOUND;
    }
    if (esmc_gguf_get_u32(gguf, "llama.attention.head_count_kv", &c.n_kv_heads) != ESMC_OK) {
        c.n_kv_heads = c.n_heads;
    }
    if (esmc_gguf_get_u32(gguf, "llama.context_length", &c.max_seq_len) != ESMC_OK) {
        c.max_seq_len = 2048;
    }
    if (esmc_gguf_get_f32(gguf, "llama.attention.layer_norm_rms_epsilon", &c.rms_norm_eps) != ESMC_OK) {
        c.rms_norm_eps = 1e-5f;
    }
    if (esmc_gguf_get_f32(gguf, "llama.rope.freq_base", &c.rope_theta) != ESMC_OK) {
        c.rope_theta = 10000.0f;
    }
    if (c.n_heads == 0 || c.n_kv_heads == 0 || (c.hidden_dim % c.n_heads) != 0 ||
        (c.n_heads % c.n_kv_heads) != 0) {
        delete m;
        return ESMC_ERR_INVALID_ARG;
    }
    c.head_dim = c.hidden_dim / c.n_heads;

    if (!load_tensor(gguf, "token_embd.weight", &m->tok_embd) ||
        !load_tensor(gguf, "output_norm.weight", &m->out_norm) ||
        !load_tensor(gguf, "output.weight", &m->out_proj)) {
        delete m;
        return ESMC_ERR_NOT_FOUND;
    }
    if (m->tok_embd.type != ESMC_GGML_F32 || m->out_norm.type != ESMC_GGML_F32) {
        delete m;
        return ESMC_ERR_INVALID_ARG;
    }

    m->layers.resize(c.n_layers);
    m->kv_pools.assign(c.n_layers, nullptr);
    const uint32_t kv_dim = c.n_kv_heads * c.head_dim;
    for (uint32_t l = 0; l < c.n_layers; ++l) {
        LayerWeights& lw = m->layers[l];
        if (!load_layer_tensor(gguf, l, "attn_norm.weight", &lw.attn_norm) ||
            !load_layer_tensor(gguf, l, "attn_q.weight", &lw.wq) ||
            !load_layer_tensor(gguf, l, "attn_k.weight", &lw.wk) ||
            !load_layer_tensor(gguf, l, "attn_v.weight", &lw.wv) ||
            !load_layer_tensor(gguf, l, "attn_output.weight", &lw.wo) ||
            !load_layer_tensor(gguf, l, "ffn_norm.weight", &lw.ffn_norm) ||
            !load_layer_tensor(gguf, l, "ffn_gate.weight", &lw.w_gate) ||
            !load_layer_tensor(gguf, l, "ffn_up.weight", &lw.w_up) ||
            !load_layer_tensor(gguf, l, "ffn_down.weight", &lw.w_down)) {
            delete m;
            return ESMC_ERR_NOT_FOUND;
        }
        if (esmc_kv_pool_create(kv_dim, tokens_per_page, max_pages_per_layer, &m->kv_pools[l]) != ESMC_OK) {
            delete m;
            return ESMC_ERR_OUT_OF_MEMORY;
        }
    }
    *out_model = m;
    return ESMC_OK;
}

extern "C" void esmc_transformer_destroy(esmc_transformer_t* model) { delete model; }

extern "C" esmc_status_t esmc_transformer_get_config(
    const esmc_transformer_t* m, esmc_model_config_t* out_cfg) {
    if (!m || !out_cfg) return ESMC_ERR_INVALID_ARG;
    *out_cfg = m->cfg;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_transformer_create_seq(esmc_transformer_t* m, uint32_t* out_id) {
    if (!m || !out_id) return ESMC_ERR_INVALID_ARG;
    std::vector<uint32_t> layer_ids(m->cfg.n_layers, 0);
    for (uint32_t l = 0; l < m->cfg.n_layers; ++l) {
        const esmc_status_t rc = esmc_kv_create_sequence(m->kv_pools[l], &layer_ids[l]);
        if (rc != ESMC_OK) return rc;
    }
    const uint32_t id = m->next_seq_id++;
    m->seq_map.emplace(id, std::move(layer_ids));
    *out_id = id;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_transformer_fork_seq(
    esmc_transformer_t* m, uint32_t parent_id, uint32_t* out_child_id) {
    if (!m || !out_child_id) return ESMC_ERR_INVALID_ARG;
    auto it = m->seq_map.find(parent_id);
    if (it == m->seq_map.end()) return ESMC_ERR_NOT_FOUND;
    std::vector<uint32_t> child_ids(m->cfg.n_layers, 0);
    for (uint32_t l = 0; l < m->cfg.n_layers; ++l) {
        const esmc_status_t rc = esmc_kv_fork_sequence(m->kv_pools[l], it->second[l], &child_ids[l]);
        if (rc != ESMC_OK) return rc;
    }
    const uint32_t cid = m->next_seq_id++;
    m->seq_map.emplace(cid, std::move(child_ids));
    *out_child_id = cid;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_transformer_release_seq(esmc_transformer_t* m, uint32_t seq_id) {
    if (!m) return ESMC_ERR_INVALID_ARG;
    auto it = m->seq_map.find(seq_id);
    if (it == m->seq_map.end()) return ESMC_ERR_NOT_FOUND;
    for (uint32_t l = 0; l < m->cfg.n_layers; ++l) {
        esmc_kv_release_sequence(m->kv_pools[l], it->second[l]);
    }
    m->seq_map.erase(it);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_transformer_resample_seqs(
    esmc_transformer_t* m, const uint32_t* seq_ids, const uint32_t* ancestors, uint32_t n) {
    if (!m || !seq_ids || !ancestors || n == 0) return ESMC_ERR_INVALID_ARG;
    std::vector<uint32_t> layer_seq_ids(n, 0);
    for (uint32_t l = 0; l < m->cfg.n_layers; ++l) {
        for (uint32_t i = 0; i < n; ++i) {
            auto it = m->seq_map.find(seq_ids[i]);
            if (it == m->seq_map.end()) return ESMC_ERR_NOT_FOUND;
            layer_seq_ids[i] = it->second[l];
        }
        const esmc_status_t rc = esmc_kv_apply_resampling(m->kv_pools[l], layer_seq_ids.data(), ancestors, n);
        if (rc != ESMC_OK) return rc;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_transformer_kv_stats(
    const esmc_transformer_t* m, esmc_kv_stats_t* out_stats) {
    if (!m || !out_stats || m->kv_pools.empty()) return ESMC_ERR_INVALID_ARG;
    std::memset(out_stats, 0, sizeof(*out_stats));
    for (const auto* pool : m->kv_pools) {
        esmc_kv_stats_t s{};
        if (esmc_kv_get_stats(pool, &s) != ESMC_OK) return ESMC_ERR_INVALID_ARG;
        out_stats->active_pages += s.active_pages;
        out_stats->total_allocated_pages += s.total_allocated_pages;
        out_stats->total_reclaimed_pages += s.total_reclaimed_pages;
        out_stats->zero_copy_bytes_copied += s.zero_copy_bytes_copied;
        out_stats->cow_bytes_copied += s.cow_bytes_copied;
        out_stats->active_sequences += s.active_sequences;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_model_decode_step(
    esmc_transformer_t* m, uint32_t seq_id, uint32_t token_id, uint32_t pos, float* out_logits) {
    if (!m || !out_logits || token_id >= m->cfg.vocab_size || pos >= m->cfg.max_seq_len) {
        return ESMC_ERR_INVALID_ARG;
    }
    auto it = m->seq_map.find(seq_id);
    if (it == m->seq_map.end()) return ESMC_ERR_NOT_FOUND;

    const esmc_model_config_t& c = m->cfg;
    const uint32_t kv_dim = c.n_kv_heads * c.head_dim;
    std::vector<float> x(c.hidden_dim), xb(c.hidden_dim), q(c.hidden_dim), k(kv_dim), v(kv_dim);
    std::vector<float> attn(c.hidden_dim), proj(c.hidden_dim);
    std::vector<float> gate(c.ffn_dim), up(c.ffn_dim), act(c.ffn_dim);

    const float* emb_table = static_cast<const float*>(m->tok_embd.data);
    std::memcpy(x.data(), emb_table + static_cast<size_t>(token_id) * c.hidden_dim, c.hidden_dim * sizeof(float));

    for (uint32_t l = 0; l < c.n_layers; ++l) {
        const LayerWeights& lw = m->layers[l];
        esmc_rmsnorm_simd(x.data(), static_cast<const float*>(lw.attn_norm.data), xb.data(), c.hidden_dim, c.rms_norm_eps);
        if (esmc_matvec_dispatch(lw.wq, xb.data(), q.data(), c.hidden_dim, c.hidden_dim) != ESMC_OK ||
            esmc_matvec_dispatch(lw.wk, xb.data(), k.data(), kv_dim, c.hidden_dim) != ESMC_OK ||
            esmc_matvec_dispatch(lw.wv, xb.data(), v.data(), kv_dim, c.hidden_dim) != ESMC_OK) {
            return ESMC_ERR_INVALID_ARG;
        }
        esmc_rope_apply(q.data(), c.n_heads, c.head_dim, pos, c.rope_theta);
        esmc_rope_apply(k.data(), c.n_kv_heads, c.head_dim, pos, c.rope_theta);
        if (esmc_kv_append_token(m->kv_pools[l], it->second[l], k.data(), v.data()) != ESMC_OK ||
            esmc_gqa_attention_step(m->kv_pools[l], it->second[l], pos, c.n_heads, c.n_kv_heads, c.head_dim, q.data(), attn.data()) != ESMC_OK ||
            esmc_matvec_dispatch(lw.wo, attn.data(), proj.data(), c.hidden_dim, c.hidden_dim) != ESMC_OK) {
            return ESMC_ERR_INVALID_ARG;
        }
        for (uint32_t i = 0; i < c.hidden_dim; ++i) x[i] += proj[i];

        esmc_rmsnorm_simd(x.data(), static_cast<const float*>(lw.ffn_norm.data), xb.data(), c.hidden_dim, c.rms_norm_eps);
        if (esmc_matvec_dispatch(lw.w_gate, xb.data(), gate.data(), c.ffn_dim, c.hidden_dim) != ESMC_OK ||
            esmc_matvec_dispatch(lw.w_up, xb.data(), up.data(), c.ffn_dim, c.hidden_dim) != ESMC_OK) {
            return ESMC_ERR_INVALID_ARG;
        }
        esmc_swiglu_apply(gate.data(), up.data(), act.data(), c.ffn_dim);
        if (esmc_matvec_dispatch(lw.w_down, act.data(), proj.data(), c.hidden_dim, c.ffn_dim) != ESMC_OK) {
            return ESMC_ERR_INVALID_ARG;
        }
        for (uint32_t i = 0; i < c.hidden_dim; ++i) x[i] += proj[i];
    }

    esmc_rmsnorm_simd(x.data(), static_cast<const float*>(m->out_norm.data), xb.data(), c.hidden_dim, c.rms_norm_eps);
    return esmc_matvec_dispatch(m->out_proj, xb.data(), out_logits, c.vocab_size, c.hidden_dim);
}
