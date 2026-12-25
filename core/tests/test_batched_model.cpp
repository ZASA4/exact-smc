#include "exact_smc_gguf.h"
#include "exact_smc_kquants.h"
#include "exact_smc_transformer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace {

void append_u32(std::vector<uint8_t>& b, uint32_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
}
void append_u64(std::vector<uint8_t>& b, uint64_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 8);
}
void append_f32(std::vector<uint8_t>& b, float v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
}
void append_str(std::vector<uint8_t>& b, const char* s) {
    const uint64_t len = std::strlen(s);
    append_u64(b, len);
    b.insert(b.end(), reinterpret_cast<const uint8_t*>(s), reinterpret_cast<const uint8_t*>(s) + len);
}
void append_kv_u32(std::vector<uint8_t>& b, const char* k, uint32_t v) {
    append_str(b, k); append_u32(b, 4u); append_u32(b, v);
}
void append_kv_f32(std::vector<uint8_t>& b, const char* k, float v) {
    append_str(b, k); append_u32(b, 6u); append_f32(b, v);
}

struct TensorSpec {
    std::string name;
    uint32_t n_dims;
    uint64_t d0, d1;
    uint32_t type;
    std::vector<uint8_t> bytes;
};

std::vector<uint8_t> make_f32_vec(size_t n, float scale, uint32_t seed) {
    std::vector<uint8_t> out(n * 4u);
    auto* f = reinterpret_cast<float*>(out.data());
    for (size_t i = 0; i < n; ++i) {
        f[i] = scale * std::sin(static_cast<float>(i * 7u + seed * 13u) * 0.031f);
    }
    return out;
}

std::vector<uint8_t> make_ones_f32(size_t n) {
    std::vector<uint8_t> out(n * 4u);
    auto* f = reinterpret_cast<float*>(out.data());
    for (size_t i = 0; i < n; ++i) f[i] = 1.0f;
    return out;
}

std::vector<uint8_t> make_q4k_mat(size_t rows, size_t cols, uint32_t seed) {
    const size_t bpr = cols / 256u;
    std::vector<uint8_t> out(rows * bpr * sizeof(esmc_block_q4_K_t));
    auto* blks = reinterpret_cast<esmc_block_q4_K_t*>(out.data());
    const uint16_t d = esmc_fp32_to_fp16(0.004f);
    const uint16_t dm = esmc_fp32_to_fp16(0.002f);
    for (size_t i = 0; i < rows * bpr; ++i) {
        blks[i].d = d;
        blks[i].dmin = dm;
        for (size_t k = 0; k < 12u; ++k) blks[i].scales[k] = static_cast<uint8_t>((i + seed + k * 3u) & 0x0Fu);
        for (size_t k = 0; k < 128u; ++k) blks[i].qs[k] = static_cast<uint8_t>((i * 5u + seed + k * 7u) & 0xFFu);
    }
    return out;
}

std::vector<uint8_t> make_q6k_mat(size_t rows, size_t cols, uint32_t seed) {
    const size_t bpr = cols / 256u;
    std::vector<uint8_t> out(rows * bpr * sizeof(esmc_block_q6_K_t));
    auto* blks = reinterpret_cast<esmc_block_q6_K_t*>(out.data());
    const uint16_t d = esmc_fp32_to_fp16(0.004f);
    for (size_t i = 0; i < rows * bpr; ++i) {
        blks[i].d = d;
        for (size_t k = 0; k < 128u; ++k) blks[i].ql[k] = static_cast<uint8_t>((i * 3u + seed + k * 5u) & 0xFFu);
        for (size_t k = 0; k < 64u; ++k) blks[i].qh[k] = static_cast<uint8_t>((i + seed + k * 9u) & 0xFFu);
        for (size_t k = 0; k < 16u; ++k) blks[i].scales[k] = static_cast<int8_t>(static_cast<int>((i + seed + k) % 11u) - 5);
    }
    return out;
}

std::vector<uint8_t> build_q4_k_m_gguf() {
    constexpr uint32_t kHidden = 256, kFfn = 512, kLayers = 2, kHeads = 8, kKvHeads = 2, kVocab = 256;
    constexpr uint32_t kKvDim = (kHidden / kHeads) * kKvHeads;
    std::vector<TensorSpec> ts;
    ts.push_back({"token_embd.weight", 2u, kHidden, kVocab, ESMC_GGML_F32, make_f32_vec(kVocab * kHidden, 0.2f, 1u)});
    ts.push_back({"output_norm.weight", 1u, kHidden, 0u, ESMC_GGML_F32, make_ones_f32(kHidden)});
    ts.push_back({"output.weight", 2u, kHidden, kVocab, ESMC_GGML_Q6_K, make_q6k_mat(kVocab, kHidden, 2u)});
    for (uint32_t l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        ts.push_back({p + "attn_norm.weight", 1u, kHidden, 0u, ESMC_GGML_F32, make_ones_f32(kHidden)});
        ts.push_back({p + "attn_q.weight", 2u, kHidden, kHidden, ESMC_GGML_Q4_K, make_q4k_mat(kHidden, kHidden, 10u + l)});
        ts.push_back({p + "attn_k.weight", 2u, kHidden, kKvDim, ESMC_GGML_Q4_K, make_q4k_mat(kKvDim, kHidden, 20u + l)});
        ts.push_back({p + "attn_v.weight", 2u, kHidden, kKvDim, ESMC_GGML_Q6_K, make_q6k_mat(kKvDim, kHidden, 30u + l)});
        ts.push_back({p + "attn_output.weight", 2u, kHidden, kHidden, ESMC_GGML_Q6_K, make_q6k_mat(kHidden, kHidden, 40u + l)});
        ts.push_back({p + "ffn_norm.weight", 1u, kHidden, 0u, ESMC_GGML_F32, make_ones_f32(kHidden)});
        ts.push_back({p + "ffn_gate.weight", 2u, kHidden, kFfn, ESMC_GGML_Q4_K, make_q4k_mat(kFfn, kHidden, 50u + l)});
        ts.push_back({p + "ffn_up.weight", 2u, kHidden, kFfn, ESMC_GGML_Q4_K, make_q4k_mat(kFfn, kHidden, 60u + l)});
        ts.push_back({p + "ffn_down.weight", 2u, kFfn, kHidden, ESMC_GGML_Q6_K, make_q6k_mat(kHidden, kFfn, 70u + l)});
    }

    std::vector<uint8_t> buf;
    append_u32(buf, ESMC_GGUF_MAGIC);
    append_u32(buf, ESMC_GGUF_VERSION_3);
    append_u64(buf, ts.size());
    append_u64(buf, 8u);
    append_kv_u32(buf, "llama.embedding_length", kHidden);
    append_kv_u32(buf, "llama.feed_forward_length", kFfn);
    append_kv_u32(buf, "llama.block_count", kLayers);
    append_kv_u32(buf, "llama.attention.head_count", kHeads);
    append_kv_u32(buf, "llama.attention.head_count_kv", kKvHeads);
    append_kv_u32(buf, "llama.vocab_size", kVocab);
    append_kv_u32(buf, "llama.context_length", 128u);
    append_kv_f32(buf, "llama.rope.freq_base", 500000.0f);

    uint64_t off = 0;
    for (const auto& t : ts) {
        append_str(buf, t.name.c_str());
        append_u32(buf, t.n_dims);
        append_u64(buf, t.d0);
        if (t.n_dims == 2u) append_u64(buf, t.d1);
        append_u32(buf, t.type);
        append_u64(buf, off);
        off += (t.bytes.size() + 31u) & ~uint64_t{31u};
    }
    while ((buf.size() & 31u) != 0u) buf.push_back(0u);
    for (const auto& t : ts) {
        buf.insert(buf.end(), t.bytes.begin(), t.bytes.end());
        while ((buf.size() & 31u) != 0u) buf.push_back(0u);
    }
    return buf;
}

}

int test_batched_model() {
    const std::vector<uint8_t> gguf_bytes = build_q4_k_m_gguf();
    char path[] = "/tmp/esmc_q4km_XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) return 1;
    FILE* f = fdopen(fd, "wb");
    if (!f) { close(fd); std::remove(path); return 2; }
    const size_t written = std::fwrite(gguf_bytes.data(), 1, gguf_bytes.size(), f);
    std::fclose(f);
    if (written != gguf_bytes.size()) { std::remove(path); return 3; }

    esmc_gguf_t* g = nullptr;
    if (esmc_gguf_open_mmap(path, 0, &g) != ESMC_OK) { std::remove(path); return 4; }
    esmc_transformer_t* m_seq = nullptr;
    esmc_transformer_t* m_bat = nullptr;
    if (esmc_transformer_create(g, 16u, 128u, &m_seq) != ESMC_OK ||
        esmc_transformer_create(g, 16u, 128u, &m_bat) != ESMC_OK) {
        esmc_gguf_close(g); std::remove(path); return 5;
    }

    constexpr uint32_t kN = 16, kPrefix = 8, kVocab = 256;
    uint32_t root_s = 0, root_b = 0;
    esmc_transformer_create_seq(m_seq, &root_s);
    esmc_transformer_create_seq(m_bat, &root_b);
    std::vector<float> tmp(kVocab);
    for (uint32_t pos = 0; pos < kPrefix; ++pos) {
        esmc_model_decode_step(m_seq, root_s, (pos * 3u + 1u) % kVocab, pos, tmp.data());
        esmc_model_decode_step(m_bat, root_b, (pos * 3u + 1u) % kVocab, pos, tmp.data());
    }

    std::vector<uint32_t> s_ids(kN), b_ids(kN), toks(kN);
    s_ids[0] = root_s; b_ids[0] = root_b;
    for (uint32_t i = 1; i < kN; ++i) {
        esmc_transformer_fork_seq(m_seq, root_s, &s_ids[i]);
        esmc_transformer_fork_seq(m_bat, root_b, &b_ids[i]);
    }
    for (uint32_t i = 0; i < kN; ++i) toks[i] = (i * 11u + 5u) % kVocab;

    std::vector<float> log_seq(size_t(kN) * kVocab), log_bat(size_t(kN) * kVocab);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < kN; ++i) {
        if (esmc_model_decode_step(m_seq, s_ids[i], toks[i], kPrefix, log_seq.data() + i * kVocab) != ESMC_OK) {
            return 6;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (esmc_model_decode_batch(m_bat, b_ids.data(), toks.data(), kPrefix, kN, log_bat.data()) != ESMC_OK) {
        return 7;
    }
    const auto t2 = std::chrono::steady_clock::now();

    double max_err = 0.0;
    for (size_t i = 0; i < log_seq.size(); ++i) {
        max_err = std::max(max_err, std::fabs(double(log_seq[i] - log_bat[i])));
    }
    const double seq_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double bat_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double speedup = bat_ms > 0.0 ? (seq_ms / bat_ms) : 0.0;

    for (uint32_t i = 0; i < kN; ++i) {
        esmc_transformer_release_seq(m_seq, s_ids[i]);
        esmc_transformer_release_seq(m_bat, b_ids[i]);
    }
    esmc_transformer_destroy(m_seq);
    esmc_transformer_destroy(m_bat);
    esmc_gguf_close(g);
    std::remove(path);

    if (max_err > 2e-4) {
        std::fprintf(stderr, "FAIL: batched Q4_K_M parity err=%.3e\n", max_err);
        return 8;
    }
    std::printf("  BatchedModel Q4_K_M (N=16, GQA 4:1, rope=500k): err=%.2e speedup=%.2fx\n", max_err, speedup);
    return 0;
}
