#include "exact_smc_gguf_ext.h"

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

struct esmc_gguf_sharded_t {
    std::vector<esmc_gguf_t*> shards;
    uint64_t total_tensors = 0;
};

extern "C" esmc_status_t esmc_gguf_sharded_open(
    const char* const* paths, size_t shard_count, int use_nocache, esmc_gguf_sharded_t** out_sharded) {
    if (!paths || shard_count == 0 || !out_sharded) return ESMC_ERR_INVALID_ARG;
    auto* sh = new esmc_gguf_sharded_t();
    sh->shards.reserve(shard_count);
    for (size_t i = 0; i < shard_count; ++i) {
        if (!paths[i] || paths[i][0] == '\0') { esmc_gguf_sharded_close(sh); return ESMC_ERR_INVALID_ARG; }
        esmc_gguf_t* g = nullptr;
        const esmc_status_t rc = esmc_gguf_open_mmap(paths[i], use_nocache, &g);
        if (rc != ESMC_OK) { esmc_gguf_sharded_close(sh); return rc; }
        sh->shards.push_back(g);
        sh->total_tensors += esmc_gguf_tensor_count(g);
    }
    *out_sharded = sh;
    return ESMC_OK;
}

extern "C" void esmc_gguf_sharded_close(esmc_gguf_sharded_t* sh) {
    if (!sh) return;
    for (esmc_gguf_t* g : sh->shards) esmc_gguf_close(g);
    delete sh;
}

extern "C" size_t esmc_gguf_sharded_count(const esmc_gguf_sharded_t* sh) {
    return sh ? sh->shards.size() : 0u;
}

extern "C" uint64_t esmc_gguf_sharded_total_tensors(const esmc_gguf_sharded_t* sh) {
    return sh ? sh->total_tensors : 0u;
}

extern "C" esmc_status_t esmc_gguf_sharded_find_tensor(
    const esmc_gguf_sharded_t* sh, const char* name,
    esmc_gguf_tensor_info_t* out_info, size_t* out_shard_idx) {
    if (!sh || !name || !out_info) return ESMC_ERR_INVALID_ARG;
    for (size_t i = 0; i < sh->shards.size(); ++i) {
        if (esmc_gguf_find_tensor(sh->shards[i], name, out_info) == ESMC_OK) {
            if (out_shard_idx) *out_shard_idx = i;
            return ESMC_OK;
        }
    }
    return ESMC_ERR_NOT_FOUND;
}

extern "C" esmc_status_t esmc_gguf_extract_chat_template(
    const esmc_gguf_t* gguf, char* out_buf, size_t buf_cap) {
    if (!gguf || !out_buf || buf_cap == 0) return ESMC_ERR_INVALID_ARG;
    return esmc_gguf_get_str(gguf, "tokenizer.chat_template", out_buf, buf_cap);
}

extern "C" esmc_status_t esmc_rope_config_from_gguf(
    const esmc_gguf_t* gguf, esmc_rope_config_t* out_cfg) {
    if (!gguf || !out_cfg) return ESMC_ERR_INVALID_ARG;
    out_cfg->type = ESMC_ROPE_NONE;
    out_cfg->base_theta = 10000.0f;
    out_cfg->factor = 1.0f;
    out_cfg->low_freq_factor = 1.0f;
    out_cfg->high_freq_factor = 4.0f;
    out_cfg->original_context_length = 8192u;
    out_cfg->attention_factor = 1.0f;
    esmc_gguf_get_f32(gguf, "llama.rope.freq_base", &out_cfg->base_theta);
    char type_buf[32]{};
    if (esmc_gguf_get_str(gguf, "rope.scaling.type", type_buf, sizeof(type_buf)) == ESMC_OK) {
        if (std::strcmp(type_buf, "linear") == 0) out_cfg->type = ESMC_ROPE_LINEAR;
        else if (std::strcmp(type_buf, "yarn") == 0) out_cfg->type = ESMC_ROPE_YARN;
        else if (std::strcmp(type_buf, "llama3") == 0) out_cfg->type = ESMC_ROPE_LLAMA3;
    }
    esmc_gguf_get_f32(gguf, "rope.scaling.factor", &out_cfg->factor);
    esmc_gguf_get_f32(gguf, "rope.scaling.low_freq_factor", &out_cfg->low_freq_factor);
    esmc_gguf_get_f32(gguf, "rope.scaling.high_freq_factor", &out_cfg->high_freq_factor);
    esmc_gguf_get_u32(gguf, "rope.scaling.original_context_length", &out_cfg->original_context_length);
    if (out_cfg->type == ESMC_ROPE_YARN && out_cfg->factor > 1.0f) {
        out_cfg->attention_factor = 0.1f * std::log(out_cfg->factor) + 1.0f;
    }
    return ESMC_OK;
}

extern "C" void esmc_rope_compute_inv_freq(
    const esmc_rope_config_t* cfg, uint32_t head_dim, float* out_inv_freq) {
    if (!cfg || !out_inv_freq || head_dim < 2) return;
    constexpr float kTwoPi = 6.28318530717958647692f;
    const uint32_t pairs = head_dim / 2u;
    const float theta = cfg->base_theta > 0.0f ? cfg->base_theta : 10000.0f;
    const float factor = cfg->factor > 0.0f ? cfg->factor : 1.0f;
    const float orig_ctx = float(cfg->original_context_length > 0 ? cfg->original_context_length : 8192u);
    for (uint32_t p = 0; p < pairs; ++p) {
        const float exponent = float(2u * p) / float(head_dim);
        const float base_inv = 1.0f / std::pow(theta, exponent);
        if (cfg->type == ESMC_ROPE_LINEAR && factor > 1.0f) {
            out_inv_freq[p] = base_inv / factor;
        } else if (cfg->type == ESMC_ROPE_LLAMA3 && factor > 1.0f) {
            const float low_wl = orig_ctx / cfg->low_freq_factor;
            const float high_wl = orig_ctx / cfg->high_freq_factor;
            const float wl = kTwoPi / base_inv;
            if (wl < high_wl) out_inv_freq[p] = base_inv;
            else if (wl > low_wl) out_inv_freq[p] = base_inv / factor;
            else {
                const float smooth = (orig_ctx / wl - cfg->low_freq_factor) /
                                     (cfg->high_freq_factor - cfg->low_freq_factor);
                out_inv_freq[p] = (1.0f - smooth) * (base_inv / factor) + smooth * base_inv;
            }
        } else if (cfg->type == ESMC_ROPE_YARN && factor > 1.0f) {
            const float beta_fast = 32.0f, beta_slow = 1.0f;
            const float r = orig_ctx / (kTwoPi / base_inv);
            const float gamma = std::fmax(0.0f, std::fmin(1.0f, (r - beta_slow) / (beta_fast - beta_slow)));
            out_inv_freq[p] = base_inv * (gamma + (1.0f - gamma) / factor);
        } else {
            out_inv_freq[p] = base_inv;
        }
    }
}

extern "C" esmc_status_t esmc_rope_apply_scaled(
    float* vec, uint32_t n_heads, uint32_t head_dim, uint32_t pos, const esmc_rope_config_t* cfg) {
    if (!vec || !cfg || head_dim < 2 || (head_dim & 1u) != 0) return ESMC_ERR_INVALID_ARG;
    const uint32_t pairs = head_dim / 2u;
    std::vector<float> inv_freq(pairs);
    esmc_rope_compute_inv_freq(cfg, head_dim, inv_freq.data());
    const float mscale = (cfg->type == ESMC_ROPE_YARN && cfg->factor > 1.0f)
        ? (0.1f * std::log(cfg->factor) + 1.0f) : 1.0f;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float* hv = vec + size_t(h) * head_dim;
        for (uint32_t p = 0; p < pairs; ++p) {
            const float ang = float(pos) * inv_freq[p];
            const float cs = std::cos(ang) * mscale, sn = std::sin(ang) * mscale;
            const float x0 = hv[2u * p], x1 = hv[2u * p + 1u];
            hv[2u * p] = x0 * cs - x1 * sn;
            hv[2u * p + 1u] = x0 * sn + x1 * cs;
        }
    }
    return ESMC_OK;
}

namespace {
void init_gpt2_tables(uint32_t b2u[256], int16_t u2b[512]) {
    static bool ready = false;
    static uint32_t sb[256];
    static int16_t su[512];
    if (!ready) {
        for (int i = 0; i < 512; ++i) su[i] = -1;
        bool direct[256]{};
        for (int c = 33; c <= 126; ++c) direct[c] = true;
        for (int c = 161; c <= 172; ++c) direct[c] = true;
        for (int c = 174; c <= 255; ++c) direct[c] = true;
        uint32_t extra = 0;
        for (int b = 0; b < 256; ++b) {
            sb[b] = direct[b] ? uint32_t(b) : (256u + extra++);
            su[sb[b]] = int16_t(b);
        }
        ready = true;
    }
    std::memcpy(b2u, sb, sizeof(sb));
    std::memcpy(u2b, su, sizeof(su));
}
}

extern "C" esmc_status_t esmc_gpt2_bytes_to_unicode(
    const uint8_t* bytes, size_t len, char* out_utf8, size_t cap, size_t* out_len) {
    if ((!bytes && len > 0) || !out_utf8 || !out_len) return ESMC_ERR_INVALID_ARG;
    uint32_t b2u[256]; int16_t u2b[512];
    init_gpt2_tables(b2u, u2b);
    size_t pos = 0;
    for (size_t i = 0; i < len; ++i) {
        const uint32_t cp = b2u[bytes[i]];
        if (cp < 0x80u) {
            if (pos + 1u >= cap) return ESMC_ERR_CAPACITY;
            out_utf8[pos++] = char(cp);
        } else {
            if (pos + 2u >= cap) return ESMC_ERR_CAPACITY;
            out_utf8[pos++] = char(0xC0u | (cp >> 6));
            out_utf8[pos++] = char(0x80u | (cp & 0x3Fu));
        }
    }
    out_utf8[pos] = '\0';
    *out_len = pos;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gpt2_unicode_to_bytes(
    const char* utf8, size_t len, uint8_t* out_bytes, size_t cap, size_t* out_len) {
    if ((!utf8 && len > 0) || !out_bytes || !out_len) return ESMC_ERR_INVALID_ARG;
    uint32_t b2u[256]; int16_t u2b[512];
    init_gpt2_tables(b2u, u2b);
    size_t i = 0, pos = 0;
    while (i < len) {
        const uint8_t c0 = uint8_t(utf8[i]);
        uint32_t cp = 0;
        if (c0 < 0x80u) { cp = c0; i += 1u; }
        else if ((c0 & 0xE0u) == 0xC0u && i + 1u < len) {
            cp = ((uint32_t(c0 & 0x1Fu) << 6) | uint32_t(uint8_t(utf8[i + 1u]) & 0x3Fu));
            i += 2u;
        } else return ESMC_ERR_INVALID_ARG;
        if (cp >= 512u || u2b[cp] < 0) return ESMC_ERR_INVALID_ARG;
        if (pos >= cap) return ESMC_ERR_CAPACITY;
        out_bytes[pos++] = uint8_t(u2b[cp]);
    }
    *out_len = pos;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gpt2_split_special_tokens(
    const char* text, size_t len, const char* const* specials, size_t n_specials,
    esmc_text_span_t* out_spans, size_t max_spans, size_t* out_count) {
    if ((!text && len > 0) || !out_spans || !out_count) return ESMC_ERR_INVALID_ARG;
    size_t n = 0, pos = 0, plain_start = 0;
    while (pos < len) {
        size_t match_len = 0;
        for (size_t s = 0; s < n_specials; ++s) {
            if (!specials[s]) continue;
            const size_t sl = std::strlen(specials[s]);
            if (sl > 0 && pos + sl <= len && std::memcmp(text + pos, specials[s], sl) == 0) {
                if (sl > match_len) match_len = sl;
            }
        }
        if (match_len > 0) {
            if (pos > plain_start) {
                if (n >= max_spans) return ESMC_ERR_CAPACITY;
                out_spans[n++] = {plain_start, pos - plain_start, 0};
            }
            if (n >= max_spans) return ESMC_ERR_CAPACITY;
            out_spans[n++] = {pos, match_len, 1};
            pos += match_len;
            plain_start = pos;
        } else ++pos;
    }
    if (pos > plain_start) {
        if (n >= max_spans) return ESMC_ERR_CAPACITY;
        out_spans[n++] = {plain_start, pos - plain_start, 0};
    }
    *out_count = n;
    return ESMC_OK;
}
