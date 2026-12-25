#include "exact_smc_arch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

float read_u32_or(const esmc_gguf_t* g, const char* key, uint32_t def, uint32_t* out) {
    uint32_t v = def;
    if (esmc_gguf_get_u32(g, key, &v) == ESMC_OK) { *out = v; return 1.0f; }
    *out = def;
    return 0.0f;
}

float read_f32_or(const esmc_gguf_t* g, const char* key, float def) {
    float v = def;
    return (esmc_gguf_get_f32(g, key, &v) == ESMC_OK) ? v : def;
}

}

extern "C" const char* esmc_arch_name(esmc_model_arch_t arch) {
    switch (arch) {
        case ESMC_ARCH_LLAMA: return "llama";
        case ESMC_ARCH_QWEN2: return "qwen2";
        case ESMC_ARCH_GEMMA2: return "gemma2";
        case ESMC_ARCH_DEEPSEEK2: return "deepseek2";
        case ESMC_ARCH_MIXTRAL: return "mixtral";
        case ESMC_ARCH_DEEPSEEK_MOE: return "deepseek_moe";
        default: return "unknown";
    }
}

extern "C" esmc_status_t esmc_arch_detect_from_gguf(
    const esmc_gguf_t* gguf, esmc_arch_config_t* out_cfg) {
    if (!gguf || !out_cfg) return ESMC_ERR_INVALID_ARG;
    char arch_str[64]{};
    if (esmc_gguf_get_str(gguf, "general.architecture", arch_str, sizeof(arch_str)) != ESMC_OK) {
        std::strcpy(arch_str, "llama");
    }
    esmc_arch_config_t c{};
    std::string prefix = arch_str;
    if (prefix == "qwen2") {
        c.arch = ESMC_ARCH_QWEN2;
        c.has_qkv_bias = 1u;
    } else if (prefix == "gemma2") {
        c.arch = ESMC_ARCH_GEMMA2;
        c.rms_add_one = 1u;
        c.use_geglu = 1u;
        c.attn_logit_softcap = 50.0f;
        c.final_logit_softcap = 30.0f;
    } else if (prefix == "deepseek2") {
        c.arch = ESMC_ARCH_DEEPSEEK2;
    } else if (prefix == "mixtral") {
        c.arch = ESMC_ARCH_MIXTRAL;
    } else if (prefix == "deepseek_moe") {
        c.arch = ESMC_ARCH_DEEPSEEK_MOE;
    } else {
        c.arch = ESMC_ARCH_LLAMA;
        prefix = "llama";
    }

    auto k = [&](const char* suffix) { return prefix + "." + suffix; };
    read_u32_or(gguf, k("embedding_length").c_str(), 128u, &c.dim);
    read_u32_or(gguf, k("attention.head_count").c_str(), 4u, &c.n_heads);
    read_u32_or(gguf, k("attention.head_count_kv").c_str(), c.n_heads, &c.n_kv_heads);
    read_u32_or(gguf, k("feed_forward_length").c_str(), c.dim * 4u, &c.ffn_dim);
    c.head_dim = (c.n_heads > 0u) ? (c.dim / c.n_heads) : 0u;
    read_u32_or(gguf, k("attention.key_length").c_str(), c.head_dim, &c.head_dim);
    read_u32_or(gguf, k("attention.kv_lora_rank").c_str(), 0u, &c.kv_lora_rank);
    read_u32_or(gguf, k("attention.sliding_window").c_str(), 0u, &c.sliding_window_size);
    read_u32_or(gguf, k("expert_count").c_str(), 0u, &c.num_experts);
    read_u32_or(gguf, k("expert_used_count").c_str(), 0u, &c.num_experts_used);
    c.rms_eps = read_f32_or(gguf, k("attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    c.rope_theta = read_f32_or(gguf, k("rope.freq_base").c_str(),
                              c.arch == ESMC_ARCH_QWEN2 ? 1000000.0f : 500000.0f);
    c.attn_logit_softcap = read_f32_or(gguf, k("attn_logit_softcapping").c_str(), c.attn_logit_softcap);
    c.final_logit_softcap = read_f32_or(gguf, k("final_logit_softcapping").c_str(), c.final_logit_softcap);
    *out_cfg = c;
    return ESMC_OK;
}

extern "C" void esmc_arch_rmsnorm(
    const esmc_arch_config_t* cfg, const float* x, const float* w, float* out, size_t dim) {
    if (!cfg || !x || !w || !out || dim == 0) return;
    double ss = 0.0;
    for (size_t i = 0; i < dim; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = float(1.0 / std::sqrt(ss / double(dim) + double(cfg->rms_eps)));
    const float offset = cfg->rms_add_one ? 1.0f : 0.0f;
    for (size_t i = 0; i < dim; ++i) out[i] = x[i] * inv * (offset + w[i]);
}

extern "C" void esmc_arch_softcap(float* logits, size_t n, float cap) {
    if (!logits || n == 0 || cap <= 0.0f) return;
    const float inv_cap = 1.0f / cap;
    for (size_t i = 0; i < n; ++i) logits[i] = cap * std::tanh(logits[i] * inv_cap);
}

extern "C" void esmc_arch_geglu(const float* gate, const float* up, float* out, size_t dim) {
    if (!gate || !up || !out) return;
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kCoeff = 0.044715f;
    for (size_t i = 0; i < dim; ++i) {
        const float g = gate[i];
        const float gelu = 0.5f * g * (1.0f + std::tanh(kSqrt2OverPi * (g + kCoeff * g * g * g)));
        out[i] = gelu * up[i];
    }
}

extern "C" void esmc_arch_qkv_add_bias(
    float* q, float* k, float* v,
    const float* bq, const float* bk, const float* bv,
    size_t q_dim, size_t kv_dim) {
    if (q && bq) for (size_t i = 0; i < q_dim; ++i) q[i] += bq[i];
    if (k && bk) for (size_t i = 0; i < kv_dim; ++i) k[i] += bk[i];
    if (v && bv) for (size_t i = 0; i < kv_dim; ++i) v[i] += bv[i];
}

extern "C" esmc_status_t esmc_arch_mla_compress_and_attend(
    const esmc_arch_config_t* cfg, const float* x, const float* q,
    const float* w_dkv, const float* w_uk, const float* w_uv,
    float* latent_cache, uint32_t pos, float* out_attn, double* out_compression_ratio) {
    if (!cfg || !x || !q || !w_dkv || !w_uk || !w_uv || !latent_cache || !out_attn) {
        return ESMC_ERR_INVALID_ARG;
    }
    const uint32_t rank = cfg->kv_lora_rank;
    const uint32_t kv_dim = cfg->n_kv_heads * cfg->head_dim;
    if (rank == 0 || cfg->dim == 0 || cfg->n_heads == 0 || cfg->n_kv_heads == 0 ||
        (cfg->n_heads % cfg->n_kv_heads) != 0 || cfg->head_dim == 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    // 1. Compress x[dim] -> c_kv[rank] = W_dkv * x into latent KV cache at pos.
    float* c_cur = latent_cache + size_t(pos) * rank;
    for (uint32_t r = 0; r < rank; ++r) {
        float acc = 0.0f;
        const float* wr = w_dkv + size_t(r) * cfg->dim;
        for (uint32_t d = 0; d < cfg->dim; ++d) acc += wr[d] * x[d];
        c_cur[r] = acc;
    }

    // 2. Up-project cached latents c_kv[t] -> K_t, V_t and attend causally over [0..pos].
    const uint32_t seq_len = pos + 1u;
    const uint32_t group = cfg->n_heads / cfg->n_kv_heads;
    const float inv_sd = 1.0f / std::sqrt(float(cfg->head_dim));
    std::vector<float> kt(size_t(seq_len) * kv_dim), vt(size_t(seq_len) * kv_dim);
    for (uint32_t t = 0; t < seq_len; ++t) {
        const float* ct = latent_cache + size_t(t) * rank;
        for (uint32_t j = 0; j < kv_dim; ++j) {
            float sk = 0.0f, sv = 0.0f;
            const float* wk = w_uk + size_t(j) * rank;
            const float* wv = w_uv + size_t(j) * rank;
            for (uint32_t r = 0; r < rank; ++r) { sk += wk[r] * ct[r]; sv += wv[r] * ct[r]; }
            kt[size_t(t) * kv_dim + j] = sk;
            vt[size_t(t) * kv_dim + j] = sv;
        }
    }
    std::vector<float> scores(seq_len);
    for (uint32_t h = 0; h < cfg->n_heads; ++h) {
        const uint32_t kvh = h / group;
        const float* qh = q + size_t(h) * cfg->head_dim;
        float mx = -std::numeric_limits<float>::infinity();
        for (uint32_t t = 0; t < seq_len; ++t) {
            const float* kh = kt.data() + size_t(t) * kv_dim + size_t(kvh) * cfg->head_dim;
            float s = 0.0f;
            for (uint32_t d = 0; d < cfg->head_dim; ++d) s += qh[d] * kh[d];
            scores[t] = s * inv_sd;
            mx = std::max(mx, scores[t]);
        }
        double den = 0.0;
        for (uint32_t t = 0; t < seq_len; ++t) { scores[t] = float(std::exp(double(scores[t] - mx))); den += scores[t]; }
        float* oa = out_attn + size_t(h) * cfg->head_dim;
        std::fill(oa, oa + cfg->head_dim, 0.0f);
        for (uint32_t t = 0; t < seq_len; ++t) {
            const float w = float(double(scores[t]) / den);
            const float* vh = vt.data() + size_t(t) * kv_dim + size_t(kvh) * cfg->head_dim;
            for (uint32_t d = 0; d < cfg->head_dim; ++d) oa[d] += w * vh[d];
        }
    }
    if (out_compression_ratio) {
        *out_compression_ratio = double(2u * kv_dim) / double(rank);
    }
    return ESMC_OK;
}
