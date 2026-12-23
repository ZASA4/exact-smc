#include "exact_smc_transformer.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

struct TensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    esmc_ggml_type_t type;
    std::vector<uint8_t> data;
};

void push_bytes(std::vector<uint8_t>& out, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    out.insert(out.end(), b, b + n);
}

template <typename T>
void push_le(std::vector<uint8_t>& out, T v) { push_bytes(out, &v, sizeof(v)); }

void push_str(std::vector<uint8_t>& out, const char* s) {
    const uint64_t len = std::strlen(s);
    push_le(out, len);
    push_bytes(out, s, static_cast<size_t>(len));
}

TensorSpec make_f32(const char* name, std::vector<uint64_t> dims, float scale, uint32_t seed) {
    uint64_t elems = 1;
    for (uint64_t d : dims) elems *= d;
    TensorSpec ts{name, std::move(dims), ESMC_GGML_F32, {}};
    ts.data.resize(static_cast<size_t>(elems) * 4u);
    for (uint64_t i = 0; i < elems; ++i) {
        const float v = scale * std::sin(static_cast<float>(i + seed) * 0.31f);
        std::memcpy(ts.data.data() + i * 4u, &v, 4u);
    }
    return ts;
}

TensorSpec make_q8(const char* name, uint64_t cols, uint64_t rows, uint32_t seed) {
    const uint64_t blocks = (cols / 32u) * rows;
    TensorSpec ts{name, {cols, rows}, ESMC_GGML_Q8_0, {}};
    ts.data.resize(static_cast<size_t>(blocks) * 34u);
    const uint16_t d = esmc_fp32_to_fp16(0.02f);
    for (uint64_t b = 0; b < blocks; ++b) {
        uint8_t* p = ts.data.data() + b * 34u;
        std::memcpy(p, &d, 2);
        for (int j = 0; j < 32; ++j) {
            p[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((b * 7 + j + seed) % 15) - 7));
        }
    }
    return ts;
}

TensorSpec make_q4(const char* name, uint64_t cols, uint64_t rows, uint32_t seed) {
    const uint64_t blocks = (cols / 32u) * rows;
    TensorSpec ts{name, {cols, rows}, ESMC_GGML_Q4_0, {}};
    ts.data.resize(static_cast<size_t>(blocks) * 18u);
    const uint16_t d = esmc_fp32_to_fp16(0.03f);
    for (uint64_t b = 0; b < blocks; ++b) {
        uint8_t* p = ts.data.data() + b * 18u;
        std::memcpy(p, &d, 2);
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = static_cast<uint8_t>((b + j + seed) & 0x0Fu);
            const uint8_t hi = static_cast<uint8_t>((b * 3 + j + seed) & 0x0Fu);
            p[2 + j] = static_cast<uint8_t>((hi << 4) | lo);
        }
    }
    return ts;
}

std::vector<uint8_t> build_tiny_llama_gguf() {
    constexpr uint32_t kVocab = 16, kHidden = 32, kFfn = 32, kLayers = 2, kHeads = 2, kKvHeads = 2;
    std::vector<TensorSpec> ts;
    ts.push_back(make_f32("token_embd.weight", {kHidden, kVocab}, 0.25f, 1));
    ts.push_back(make_f32("output_norm.weight", {kHidden}, 1.0f, 3));
    ts.push_back(make_q8("output.weight", kHidden, kVocab, 5));
    for (uint32_t l = 0; l < kLayers; ++l) {
        char nm[128];
        const uint32_t s = (l + 1) * 17;
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", l);
        ts.push_back(make_f32(nm, {kHidden}, 1.0f, s));
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", l);
        ts.push_back(make_q8(nm, kHidden, kHidden, s + 1));
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", l);
        ts.push_back(make_q8(nm, kHidden, kHidden, s + 2));
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", l);
        ts.push_back(make_q4(nm, kHidden, kHidden, s + 3));
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", l);
        ts.push_back(make_q4(nm, kHidden, kHidden, s + 4));
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_norm.weight", l);
        ts.push_back(make_f32(nm, {kHidden}, 1.0f, s + 5));
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_gate.weight", l);
        ts.push_back(make_q8(nm, kHidden, kFfn, s + 6));
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_up.weight", l);
        ts.push_back(make_q4(nm, kHidden, kFfn, s + 7));
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_down.weight", l);
        ts.push_back(make_f32(nm, {kFfn, kHidden}, 0.05f, s + 8));
    }

    std::vector<uint8_t> buf;
    push_le<uint32_t>(buf, ESMC_GGUF_MAGIC);
    push_le<uint32_t>(buf, ESMC_GGUF_VERSION_3);
    push_le<uint64_t>(buf, ts.size());
    push_le<uint64_t>(buf, 7);

    push_str(buf, "llama.embedding_length"); push_le<uint32_t>(buf, 4); push_le<uint32_t>(buf, kHidden);
    push_str(buf, "llama.feed_forward_length"); push_le<uint32_t>(buf, 4); push_le<uint32_t>(buf, kFfn);
    push_str(buf, "llama.block_count"); push_le<uint32_t>(buf, 4); push_le<uint32_t>(buf, kLayers);
    push_str(buf, "llama.attention.head_count"); push_le<uint32_t>(buf, 4); push_le<uint32_t>(buf, kHeads);
    push_str(buf, "llama.attention.head_count_kv"); push_le<uint32_t>(buf, 4); push_le<uint32_t>(buf, kKvHeads);
    push_str(buf, "llama.vocab_size"); push_le<uint32_t>(buf, 4); push_le<uint32_t>(buf, kVocab);
    push_str(buf, "llama.attention.layer_norm_rms_epsilon"); push_le<uint32_t>(buf, 6); push_le<float>(buf, 1e-5f);

    uint64_t offset = 0;
    for (const auto& t : ts) {
        push_str(buf, t.name.c_str());
        push_le<uint32_t>(buf, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) push_le<uint64_t>(buf, d);
        push_le<uint32_t>(buf, t.type);
        push_le<uint64_t>(buf, offset);
        offset += t.data.size();
    }
    while ((buf.size() % 32u) != 0) buf.push_back(0);
    for (const auto& t : ts) push_bytes(buf, t.data.data(), t.data.size());
    return buf;
}

}

int test_transformer() {
    auto bytes = build_tiny_llama_gguf();
    esmc_gguf_t* g = nullptr;
    esmc_transformer_t* model = nullptr;
    if (esmc_gguf_open_buffer(bytes.data(), bytes.size(), &g) != ESMC_OK ||
        esmc_transformer_create(g, 4, 64, &model) != ESMC_OK) {
        if (g) esmc_gguf_close(g);
        return 1;
    }

    esmc_model_config_t cfg{};
    esmc_transformer_get_config(model, &cfg);
    std::vector<float> logits_a(cfg.vocab_size), logits_b(cfg.vocab_size);

    uint32_t seqs[8] = {0};
    esmc_transformer_create_seq(model, &seqs[0]);
    const uint32_t prefix[3] = {1, 4, 7};
    for (uint32_t p = 0; p < 3; ++p) {
        if (esmc_model_decode_step(model, seqs[0], prefix[p], p, logits_a.data()) != ESMC_OK) {
            esmc_transformer_destroy(model); esmc_gguf_close(g); return 1;
        }
    }
    for (uint32_t i = 1; i < 8; ++i) {
        if (esmc_transformer_fork_seq(model, seqs[0], &seqs[i]) != ESMC_OK) {
            esmc_transformer_destroy(model); esmc_gguf_close(g); return 1;
        }
    }
    const uint32_t tok_div[8] = {2, 3, 5, 6, 8, 9, 10, 11};
    for (uint32_t i = 0; i < 8; ++i) {
        esmc_model_decode_step(model, seqs[i], tok_div[i], 3, logits_a.data());
    }
    const uint32_t ancestors[8] = {5, 5, 5, 5, 2, 2, 2, 2};
    esmc_transformer_resample_seqs(model, seqs, ancestors, 8);
    if (esmc_model_decode_step(model, seqs[0], 12, 4, logits_a.data()) != ESMC_OK) {
        esmc_transformer_destroy(model); esmc_gguf_close(g); return 1;
    }

    // Fresh uncached replay for exact branch [1, 4, 7, tok_div[5], 12]
    uint32_t ref_seq = 0;
    esmc_transformer_create_seq(model, &ref_seq);
    const uint32_t full_seq[5] = {1, 4, 7, tok_div[5], 12};
    for (uint32_t p = 0; p < 5; ++p) {
        esmc_model_decode_step(model, ref_seq, full_seq[p], p, logits_b.data());
    }

    double max_err = 0.0;
    for (uint32_t v = 0; v < cfg.vocab_size; ++v) {
        const double err = std::fabs(static_cast<double>(logits_a[v]) - static_cast<double>(logits_b[v]));
        if (err > max_err) max_err = err;
    }

    esmc_kv_stats_t st{};
    esmc_transformer_kv_stats(model, &st);
    for (uint32_t id : seqs) esmc_transformer_release_seq(model, id);
    esmc_transformer_release_seq(model, ref_seq);
    esmc_kv_stats_t end_st{};
    esmc_transformer_kv_stats(model, &end_st);

    esmc_transformer_destroy(model);
    esmc_gguf_close(g);

    if (max_err > 1e-4 || st.zero_copy_bytes_copied != 0 || end_st.active_pages != 0) {
        std::fprintf(stderr, "FAIL: transformer err=%g zc=%llu active=%llu\n",
                     max_err,
                     static_cast<unsigned long long>(st.zero_copy_bytes_copied),
                     static_cast<unsigned long long>(end_st.active_pages));
        return 1;
    }
    return 0;
}
