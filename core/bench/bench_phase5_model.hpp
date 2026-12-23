#ifndef EXACT_SMC_BENCH_PHASE5_MODEL_HPP
#define EXACT_SMC_BENCH_PHASE5_MODEL_HPP

#include <string>

namespace bench {
namespace detail {

inline void b5_u32(std::vector<uint8_t>& b, uint32_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
}
inline void b5_u64(std::vector<uint8_t>& b, uint64_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 8);
}
inline void b5_f32(std::vector<uint8_t>& b, float v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
}
inline void b5_str(std::vector<uint8_t>& b, const char* s) {
    const uint64_t n = std::strlen(s);
    b5_u64(b, n);
    b.insert(b.end(), reinterpret_cast<const uint8_t*>(s), reinterpret_cast<const uint8_t*>(s) + n);
}
inline void b5_kv_u32(std::vector<uint8_t>& b, const char* k, uint32_t v) {
    b5_str(b, k); b5_u32(b, 4u); b5_u32(b, v);
}
inline void b5_kv_f32(std::vector<uint8_t>& b, const char* k, float v) {
    b5_str(b, k); b5_u32(b, 6u); b5_f32(b, v);
}

inline std::vector<uint8_t> b5_q4k(size_t rows, size_t cols, uint32_t seed) {
    const size_t bpr = cols / 256u;
    std::vector<uint8_t> out(rows * bpr * sizeof(esmc_block_q4_K_t));
    auto* blks = reinterpret_cast<esmc_block_q4_K_t*>(out.data());
    const uint16_t d = esmc_fp32_to_fp16(0.004f), dm = esmc_fp32_to_fp16(0.002f);
    for (size_t i = 0; i < rows * bpr; ++i) {
        blks[i].d = d; blks[i].dmin = dm;
        for (size_t k = 0; k < 12u; ++k) blks[i].scales[k] = uint8_t((i + seed + k * 3u) & 0x0Fu);
        for (size_t k = 0; k < 128u; ++k) blks[i].qs[k] = uint8_t((i * 5u + seed + k * 7u) & 0xFFu);
    }
    return out;
}

inline std::vector<uint8_t> b5_q6k(size_t rows, size_t cols, uint32_t seed) {
    const size_t bpr = cols / 256u;
    std::vector<uint8_t> out(rows * bpr * sizeof(esmc_block_q6_K_t));
    auto* blks = reinterpret_cast<esmc_block_q6_K_t*>(out.data());
    const uint16_t d = esmc_fp32_to_fp16(0.004f);
    for (size_t i = 0; i < rows * bpr; ++i) {
        blks[i].d = d;
        for (size_t k = 0; k < 128u; ++k) blks[i].ql[k] = uint8_t((i * 3u + seed + k * 5u) & 0xFFu);
        for (size_t k = 0; k < 64u; ++k) blks[i].qh[k] = uint8_t((i + seed + k * 9u) & 0xFFu);
        for (size_t k = 0; k < 16u; ++k) blks[i].scales[k] = int8_t(int((i + seed + k) % 11u) - 5);
    }
    return out;
}

inline void measure_batched_model(Phase5Metrics& out) {
    constexpr uint32_t kH = 256, kF = 512, kL = 2, kNH = 8, kKVH = 2, kV = 256, kN = 16, kPref = 8;
    constexpr uint32_t kKVDim = (kH / kNH) * kKVH;
    struct T { std::string n; uint32_t nd; uint64_t d0, d1; uint32_t ty; std::vector<uint8_t> b; };
    std::vector<uint8_t> emb(kV * kH * 4u), ones(kH * 4u);
    for (size_t i = 0; i < kV * kH; ++i) reinterpret_cast<float*>(emb.data())[i] = 0.2f * std::sin(float(i) * 0.031f);
    for (size_t i = 0; i < kH; ++i) reinterpret_cast<float*>(ones.data())[i] = 1.0f;

    std::vector<T> ts;
    ts.push_back({"token_embd.weight", 2u, kH, kV, ESMC_GGML_F32, emb});
    ts.push_back({"output_norm.weight", 1u, kH, 0u, ESMC_GGML_F32, ones});
    ts.push_back({"output.weight", 2u, kH, kV, ESMC_GGML_Q6_K, b5_q6k(kV, kH, 2u)});
    for (uint32_t l = 0; l < kL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        ts.push_back({p + "attn_norm.weight", 1u, kH, 0u, ESMC_GGML_F32, ones});
        ts.push_back({p + "attn_q.weight", 2u, kH, kH, ESMC_GGML_Q4_K, b5_q4k(kH, kH, 10u + l)});
        ts.push_back({p + "attn_k.weight", 2u, kH, kKVDim, ESMC_GGML_Q4_K, b5_q4k(kKVDim, kH, 20u + l)});
        ts.push_back({p + "attn_v.weight", 2u, kH, kKVDim, ESMC_GGML_Q6_K, b5_q6k(kKVDim, kH, 30u + l)});
        ts.push_back({p + "attn_output.weight", 2u, kH, kH, ESMC_GGML_Q6_K, b5_q6k(kH, kH, 40u + l)});
        ts.push_back({p + "ffn_norm.weight", 1u, kH, 0u, ESMC_GGML_F32, ones});
        ts.push_back({p + "ffn_gate.weight", 2u, kH, kF, ESMC_GGML_Q4_K, b5_q4k(kF, kH, 50u + l)});
        ts.push_back({p + "ffn_up.weight", 2u, kH, kF, ESMC_GGML_Q4_K, b5_q4k(kF, kH, 60u + l)});
        ts.push_back({p + "ffn_down.weight", 2u, kF, kH, ESMC_GGML_Q6_K, b5_q6k(kH, kF, 70u + l)});
    }
    std::vector<uint8_t> buf;
    b5_u32(buf, ESMC_GGUF_MAGIC); b5_u32(buf, ESMC_GGUF_VERSION_3);
    b5_u64(buf, ts.size()); b5_u64(buf, 8u);
    b5_kv_u32(buf, "llama.embedding_length", kH);
    b5_kv_u32(buf, "llama.feed_forward_length", kF);
    b5_kv_u32(buf, "llama.block_count", kL);
    b5_kv_u32(buf, "llama.attention.head_count", kNH);
    b5_kv_u32(buf, "llama.attention.head_count_kv", kKVH);
    b5_kv_u32(buf, "llama.vocab_size", kV);
    b5_kv_u32(buf, "llama.context_length", 128u);
    b5_kv_f32(buf, "llama.rope.freq_base", 500000.0f);
    uint64_t off = 0;
    for (const auto& t : ts) {
        b5_str(buf, t.n.c_str()); b5_u32(buf, t.nd); b5_u64(buf, t.d0);
        if (t.nd == 2u) b5_u64(buf, t.d1);
        b5_u32(buf, t.ty); b5_u64(buf, off);
        off += (t.b.size() + 31u) & ~uint64_t{31u};
    }
    while ((buf.size() & 31u) != 0u) buf.push_back(0u);
    for (const auto& t : ts) {
        buf.insert(buf.end(), t.b.begin(), t.b.end());
        while ((buf.size() & 31u) != 0u) buf.push_back(0u);
    }

    esmc_gguf_t* g = nullptr;
    if (esmc_gguf_open_buffer(buf.data(), buf.size(), &g) != ESMC_OK) return;
    esmc_transformer_t* ms = nullptr;
    esmc_transformer_t* mb = nullptr;
    esmc_transformer_create(g, 16u, 128u, &ms);
    esmc_transformer_create(g, 16u, 128u, &mb);
    uint32_t rs = 0, rb = 0;
    esmc_transformer_create_seq(ms, &rs);
    esmc_transformer_create_seq(mb, &rb);
    std::vector<float> tmp(kV);
    for (uint32_t pos = 0; pos < kPref; ++pos) {
        esmc_model_decode_step(ms, rs, (pos * 3u + 1u) % kV, pos, tmp.data());
        esmc_model_decode_step(mb, rb, (pos * 3u + 1u) % kV, pos, tmp.data());
    }
    std::vector<uint32_t> sids(kN, rs), bids(kN, rb), toks(kN);
    for (uint32_t i = 1; i < kN; ++i) {
        esmc_transformer_fork_seq(ms, rs, &sids[i]);
        esmc_transformer_fork_seq(mb, rb, &bids[i]);
    }
    for (uint32_t i = 0; i < kN; ++i) toks[i] = (i * 11u + 5u) % kV;
    std::vector<float> ls(size_t(kN) * kV), lb(size_t(kN) * kV);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < kN; ++i) esmc_model_decode_step(ms, sids[i], toks[i], kPref, ls.data() + i * kV);
    const auto t1 = std::chrono::steady_clock::now();
    esmc_model_decode_batch(mb, bids.data(), toks.data(), kPref, kN, lb.data());
    const auto t2 = std::chrono::steady_clock::now();
    double merr = 0.0;
    for (size_t i = 0; i < ls.size(); ++i) merr = std::max(merr, std::fabs(double(ls[i] - lb[i])));
    const double s_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double b_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    out.batched_model_max_abs_err = merr;
    out.batched_model_16p_speedup_vs_seq = b_ms > 0.0 ? (s_ms / b_ms) : 0.0;

    for (uint32_t i = 0; i < kN; ++i) {
        esmc_transformer_release_seq(ms, sids[i]);
        esmc_transformer_release_seq(mb, bids[i]);
    }
    esmc_transformer_destroy(ms);
    esmc_transformer_destroy(mb);
    esmc_gguf_close(g);
}

}
}

#endif
