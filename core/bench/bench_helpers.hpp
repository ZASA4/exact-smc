#ifndef EXACT_SMC_BENCH_HELPERS_HPP
#define EXACT_SMC_BENCH_HELPERS_HPP

#include "exact_smc_gguf.h"
#include "exact_smc_kv.h"
#include "exact_smc_memory.h"
#include "exact_smc_semantic.h"
#include "exact_smc_transformer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace bench {

inline uint64_t splitmix64(uint64_t& s) {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline double splitmix_u01(uint64_t& s) {
    return static_cast<double>(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

inline void measure_semantic(double* fork_ns, double* mask_p50_us, double* viol_rate) {
    esmc_env_t* root = nullptr;
    esmc_env_create(&root);
    esmc_env_bind_symbol(root, "x", ESMC_TYPE_INT);
    esmc_env_allow_tool(root, "safe_tool");

    constexpr int kForks = 20000;
    std::vector<esmc_env_t*> forks(kForks, nullptr);
    const auto f0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kForks; ++i) esmc_env_fork(root, &forks[i]);
    const auto f1 = std::chrono::steady_clock::now();
    *fork_ns = std::chrono::duration<double, std::nano>(f1 - f0).count() / kForks;
    for (auto* e : forks) esmc_env_destroy(e);

    constexpr size_t kVocab = 131072;
    const size_t words = (kVocab + 63u) / 64u;
    std::vector<uint64_t> mask(words, 0xAAAAAAAAAAAAAAAAULL);
    std::vector<float> logits(kVocab, 1.0f);
    std::vector<double> samples;
    samples.reserve(51);
    for (int it = 0; it < 51; ++it) {
        const auto m0 = std::chrono::steady_clock::now();
        esmc_apply_bitmask_simd(logits.data(), mask.data(), kVocab);
        const auto m1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(m1 - m0).count());
    }
    std::sort(samples.begin(), samples.end());
    *mask_p50_us = samples[samples.size() / 2];

    esmc_vocab_token_t vocab[4]{};
    vocab[0] = {0, ESMC_TOK_LET, ESMC_TYPE_VOID, "let"};
    vocab[1] = {1, ESMC_TOK_TOOL_CALL, ESMC_TYPE_INT, "safe_tool"};
    vocab[2] = {2, ESMC_TOK_TOOL_CALL, ESMC_TYPE_INT, "evil_tool"};
    vocab[3] = {3, ESMC_TOK_EOF, ESMC_TYPE_VOID, "eof"};
    int viols = 0;
    for (int t = 0; t < 1000; ++t) {
        esmc_sem_state_t* st = nullptr;
        esmc_sem_create(vocab, 4, root, &st);
        uint64_t bm = 0;
        float lg[4] = {1.0f, 2.0f, 999.0f, 0.5f};
        esmc_sem_compile_bitmask(st, &bm, 1);
        esmc_apply_bitmask_simd(lg, &bm, 4);
        int best = 0;
        for (int i = 1; i < 4; ++i) if (lg[i] > lg[best]) best = i;
        if (best == 2 || esmc_sem_advance(st, static_cast<uint32_t>(best)) != ESMC_OK) ++viols;
        esmc_sem_destroy(st);
    }
    *viol_rate = static_cast<double>(viols) / 1000.0;
    esmc_env_destroy(root);
}

inline void measure_quant_gemv(double* q8_gbs, double* q4_gbs, double* max_err) {
    constexpr size_t kRows = 256, kCols = 1024;
    const size_t blocks = kCols / 32u;
    std::vector<uint8_t> q8(kRows * blocks * 34u);
    std::vector<uint8_t> q4(kRows * blocks * 18u);
    std::vector<float> x(kCols), ys(kRows), yv(kRows);
    for (size_t i = 0; i < kCols; ++i) x[i] = std::sin(static_cast<float>(i) * 0.11f);
    const uint16_t d = esmc_fp32_to_fp16(0.05f);
    for (size_t r = 0; r < kRows; ++r) {
        for (size_t b = 0; b < blocks; ++b) {
            uint8_t* p8 = q8.data() + (r * blocks + b) * 34u;
            std::memcpy(p8, &d, 2);
            for (size_t j = 0; j < 32u; ++j) p8[2 + j] = static_cast<uint8_t>(static_cast<int8_t>((j % 17) - 8));
            uint8_t* p4 = q4.data() + (r * blocks + b) * 18u;
            std::memcpy(p4, &d, 2);
            for (size_t j = 0; j < 16u; ++j) p4[2 + j] = static_cast<uint8_t>(((j & 0x0F) << 4) | ((15 - j) & 0x0F));
        }
    }
    double merr = 0.0;
    esmc_gemv_q8_0_scalar(q8.data(), x.data(), ys.data(), kRows, kCols);
    esmc_gemv_q8_0_simd(q8.data(), x.data(), yv.data(), kRows, kCols);
    for (size_t r = 0; r < kRows; ++r) merr = std::max(merr, std::fabs(static_cast<double>(ys[r] - yv[r])));
    esmc_gemv_q4_0_scalar(q4.data(), x.data(), ys.data(), kRows, kCols);
    esmc_gemv_q4_0_simd(q4.data(), x.data(), yv.data(), kRows, kCols);
    for (size_t r = 0; r < kRows; ++r) merr = std::max(merr, std::fabs(static_cast<double>(ys[r] - yv[r])));
    *max_err = merr;

    constexpr int kIters = 200;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) esmc_gemv_q8_0_simd(q8.data(), x.data(), yv.data(), kRows, kCols);
    auto t1 = std::chrono::steady_clock::now();
    *q8_gbs = (static_cast<double>(q8.size()) * kIters) / std::chrono::duration<double>(t1 - t0).count() / 1e9;

    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) esmc_gemv_q4_0_simd(q4.data(), x.data(), yv.data(), kRows, kCols);
    t1 = std::chrono::steady_clock::now();
    *q4_gbs = (static_cast<double>(q4.size()) * kIters) / std::chrono::duration<double>(t1 - t0).count() / 1e9;
}

inline void push_bytes(std::vector<uint8_t>& out, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    out.insert(out.end(), b, b + n);
}
template <typename T> inline void push_le(std::vector<uint8_t>& out, T v) { push_bytes(out, &v, sizeof(v)); }
inline void push_str(std::vector<uint8_t>& out, const char* s) {
    const uint64_t n = std::strlen(s); push_le(out, n); push_bytes(out, s, static_cast<size_t>(n));
}

inline double measure_transformer_step_us() {
    struct TSpec { std::string n; std::vector<uint64_t> d; uint32_t t; std::vector<uint8_t> b; };
    constexpr uint32_t kV = 32, kH = 64, kF = 64, kL = 2, kHd = 4;
    auto mk_f32 = [](const char* n, std::vector<uint64_t> d) {
        uint64_t e = 1; for (uint64_t x : d) e *= x;
        TSpec s{n, std::move(d), ESMC_GGML_F32, std::vector<uint8_t>(static_cast<size_t>(e) * 4u, 0)};
        float v = 0.01f; for (uint64_t i = 0; i < e; ++i) std::memcpy(s.b.data() + i * 4u, &v, 4u);
        return s;
    };
    auto mk_q8 = [](const char* n, uint64_t cols, uint64_t rows) {
        const uint64_t blk = (cols / 32u) * rows;
        TSpec s{n, {cols, rows}, ESMC_GGML_Q8_0, std::vector<uint8_t>(static_cast<size_t>(blk) * 34u, 1)};
        const uint16_t d = esmc_fp32_to_fp16(0.01f);
        for (uint64_t i = 0; i < blk; ++i) std::memcpy(s.b.data() + i * 34u, &d, 2);
        return s;
    };
    std::vector<TSpec> ts;
    ts.push_back(mk_f32("token_embd.weight", {kH, kV}));
    ts.push_back(mk_f32("output_norm.weight", {kH}));
    ts.push_back(mk_q8("output.weight", kH, kV));
    for (uint32_t l = 0; l < kL; ++l) {
        char nm[96];
        auto add_q = [&](const char* suf, uint64_t c, uint64_t r) {
            std::snprintf(nm, sizeof(nm), "blk.%u.%s", l, suf); ts.push_back(mk_q8(nm, c, r));
        };
        std::snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", l); ts.push_back(mk_f32(nm, {kH}));
        add_q("attn_q.weight", kH, kH); add_q("attn_k.weight", kH, kH);
        add_q("attn_v.weight", kH, kH); add_q("attn_output.weight", kH, kH);
        std::snprintf(nm, sizeof(nm), "blk.%u.ffn_norm.weight", l); ts.push_back(mk_f32(nm, {kH}));
        add_q("ffn_gate.weight", kH, kF); add_q("ffn_up.weight", kH, kF); add_q("ffn_down.weight", kF, kH);
    }
    std::vector<uint8_t> buf;
    push_le<uint32_t>(buf, ESMC_GGUF_MAGIC); push_le<uint32_t>(buf, ESMC_GGUF_VERSION_3);
    push_le<uint64_t>(buf, ts.size()); push_le<uint64_t>(buf, 6);
    auto kv = [&](const char* k, uint32_t v) { push_str(buf, k); push_le<uint32_t>(buf, 4); push_le<uint32_t>(buf, v); };
    kv("llama.embedding_length", kH); kv("llama.feed_forward_length", kF); kv("llama.block_count", kL);
    kv("llama.attention.head_count", kHd); kv("llama.attention.head_count_kv", kHd); kv("llama.vocab_size", kV);
    uint64_t off = 0;
    for (const auto& t : ts) {
        push_str(buf, t.n.c_str()); push_le<uint32_t>(buf, static_cast<uint32_t>(t.d.size()));
        for (uint64_t d : t.d) push_le<uint64_t>(buf, d);
        push_le<uint32_t>(buf, t.t); push_le<uint64_t>(buf, off); off += t.b.size();
    }
    while ((buf.size() % 32u) != 0) buf.push_back(0);
    for (const auto& t : ts) push_bytes(buf, t.b.data(), t.b.size());

    esmc_gguf_t* g = nullptr;
    esmc_transformer_t* m = nullptr;
    esmc_gguf_open_buffer(buf.data(), buf.size(), &g);
    esmc_transformer_create(g, 8, 64, &m);
    uint32_t seq = 0; esmc_transformer_create_seq(m, &seq);
    std::vector<float> logits(kV);
    constexpr uint32_t kSteps = 32;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t p = 0; p < kSteps; ++p) esmc_model_decode_step(m, seq, p % kV, p, logits.data());
    const auto t1 = std::chrono::steady_clock::now();
    esmc_transformer_release_seq(m, seq);
    esmc_transformer_destroy(m);
    esmc_gguf_close(g);
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / kSteps;
}

inline void measure_lyapunov(double* out_max_norm, bool* out_bounded) {
    constexpr uint32_t kD = 16;
    esmc_mem_state_t* mem = nullptr;
    esmc_mem_create(kD, 0.99, 0.6, &mem);
    uint64_t rng = 0x517CC1B727220A95ULL;
    std::vector<float> k(kD), v(kD);
    double max_norm = 0.0;
    bool bounded = true;
    for (int t = 0; t < 10000; ++t) {
        for (uint32_t i = 0; i < kD; ++i) {
            k[i] = static_cast<float>(static_cast<int32_t>(splitmix64(rng) & 0xFFu) - 128) / 64.0f;
            v[i] = static_cast<float>(static_cast<int32_t>(splitmix64(rng) & 0xFFu) - 128) / 64.0f;
        }
        esmc_mem_delta_update_simd(mem, k.data(), v.data());
        if ((t % 100) == 0 || t == 9999) {
            const double n = esmc_mem_frobenius_norm(mem);
            if (!std::isfinite(n) || n > 50.0) bounded = false;
            if (n > max_norm) max_norm = n;
        }
    }
    esmc_mem_destroy(mem);
    *out_max_norm = max_norm;
    *out_bounded = bounded;
}

}

#endif
