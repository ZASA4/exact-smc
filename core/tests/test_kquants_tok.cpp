#include "exact_smc_kquants.h"
#include "exact_smc_gguf.h"
#include "exact_smc_tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

void push_bytes(std::vector<uint8_t>& out, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    out.insert(out.end(), b, b + n);
}
template <typename T>
void push_le(std::vector<uint8_t>& out, T v) { push_bytes(out, &v, sizeof(v)); }
void push_str(std::vector<uint8_t>& out, const std::string& s) {
    const uint64_t n = s.size();
    push_le(out, n);
    push_bytes(out, s.data(), static_cast<size_t>(n));
}

int test_kquants_parity() {
    static_assert(sizeof(esmc_block_q4_K_t) == 144, "Q4_K size mismatch");
    static_assert(sizeof(esmc_block_q6_K_t) == 210, "Q6_K size mismatch");

    constexpr size_t kRows = 4096, kCols = 4096;
    const size_t blocks = kCols / 256u;
    std::vector<esmc_block_q4_K_t> w4(kRows * blocks);
    std::vector<esmc_block_q6_K_t> w6(kRows * blocks);
    std::vector<float> x(kCols), y_ref(kRows), y_mt(kRows);
    for (size_t i = 0; i < kCols; ++i) x[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.25f;

    const uint16_t d = esmc_fp32_to_fp16(0.015625f);
    const uint16_t dmin = esmc_fp32_to_fp16(0.0078125f);
    for (size_t r = 0; r < kRows; ++r) {
        for (size_t b = 0; b < blocks; ++b) {
            const size_t idx = r * blocks + b;
            auto& b4 = w4[idx];
            b4.d = d;
            b4.dmin = dmin;
            for (size_t k = 0; k < 12u; ++k) b4.scales[k] = static_cast<uint8_t>((idx + k * 7u) & 0x3Fu);
            for (size_t k = 0; k < 128u; ++k) b4.qs[k] = static_cast<uint8_t>(((idx + k * 3u) & 0x0Fu) | (((idx + k * 5u) & 0x0Fu) << 4));

            auto& b6 = w6[idx];
            b6.d = d;
            for (size_t k = 0; k < 128u; ++k) b6.ql[k] = static_cast<uint8_t>((idx + k * 11u) & 0xFFu);
            for (size_t k = 0; k < 64u; ++k) b6.qh[k] = static_cast<uint8_t>((idx + k * 13u) & 0xFFu);
            for (size_t k = 0; k < 16u; ++k) b6.scales[k] = static_cast<int8_t>(static_cast<int>((idx + k * 3u) % 15u) - 7);
        }
    }

    if (esmc_gemv_q4_k_scalar(w4.data(), x.data(), y_ref.data(), kRows, kCols) != ESMC_OK) return 1;
    if (esmc_gemv_q4_k_mt(w4.data(), x.data(), y_mt.data(), kRows, kCols) != ESMC_OK) return 2;
    double err4 = 0.0;
    for (size_t r = 0; r < kRows; ++r) err4 = std::max(err4, std::fabs(static_cast<double>(y_ref[r] - y_mt[r])));
    if (err4 > 1e-4) {
        std::fprintf(stderr, "FAIL: Q4_K max_abs_err=%.6g > 1e-4\n", err4);
        return 3;
    }

    if (esmc_gemv_q6_k_scalar(w6.data(), x.data(), y_ref.data(), kRows, kCols) != ESMC_OK) return 4;
    if (esmc_gemv_q6_k_mt(w6.data(), x.data(), y_mt.data(), kRows, kCols) != ESMC_OK) return 5;
    double err6 = 0.0;
    for (size_t r = 0; r < kRows; ++r) err6 = std::max(err6, std::fabs(static_cast<double>(y_ref[r] - y_mt[r])));
    if (err6 > 1e-4) {
        std::fprintf(stderr, "FAIL: Q6_K max_abs_err=%.6g > 1e-4\n", err6);
        return 6;
    }
    std::printf("  K-Quants 4096x4096: Q4_K_err=%.2e Q6_K_err=%.2e\n", err4, err6);
    return 0;
}

int test_gguf_tokenizer_and_sem() {
    const std::vector<std::string> toks = {
        "<unk>", "<s>", "</s>", "l", "e", "t", " ", "x", "h", "i",
        "le", "let", "hi", "tool:safe", "tool:evil", "int", ":", "=", "42", ";"
    };
    const std::vector<float> scores(toks.size(), 0.0f);
    const std::vector<std::string> merges = {"l e", "le t", "h i"};

    std::vector<uint8_t> buf;
    push_le<uint32_t>(buf, ESMC_GGUF_MAGIC);
    push_le<uint32_t>(buf, ESMC_GGUF_VERSION_3);
    push_le<uint64_t>(buf, 0);
    push_le<uint64_t>(buf, 5);

    push_str(buf, "tokenizer.ggml.tokens");
    push_le<uint32_t>(buf, 9);
    push_le<uint32_t>(buf, 8);
    push_le<uint64_t>(buf, toks.size());
    for (const auto& t : toks) push_str(buf, t);

    push_str(buf, "tokenizer.ggml.scores");
    push_le<uint32_t>(buf, 9);
    push_le<uint32_t>(buf, 6);
    push_le<uint64_t>(buf, scores.size());
    for (float s : scores) push_le<float>(buf, s);

    push_str(buf, "tokenizer.ggml.merges");
    push_le<uint32_t>(buf, 9);
    push_le<uint32_t>(buf, 8);
    push_le<uint64_t>(buf, merges.size());
    for (const auto& m : merges) push_str(buf, m);

    push_str(buf, "tokenizer.ggml.bos_token_id");
    push_le<uint32_t>(buf, 4);
    push_le<uint32_t>(buf, 1);

    push_str(buf, "tokenizer.ggml.eos_token_id");
    push_le<uint32_t>(buf, 4);
    push_le<uint32_t>(buf, 2);

    while ((buf.size() % 32u) != 0) buf.push_back(0);

    esmc_gguf_t* g = nullptr;
    if (esmc_gguf_open_buffer(buf.data(), buf.size(), &g) != ESMC_OK) return 10;
    esmc_tokenizer_t* tok = nullptr;
    if (esmc_tokenizer_create(g, &tok) != ESMC_OK) { esmc_gguf_close(g); return 11; }

    const char* sample = "let hi";
    uint32_t ids[16]{};
    size_t n_ids = 0;
    if (esmc_tokenizer_encode(tok, sample, std::strlen(sample), ids, 16, &n_ids) != ESMC_OK) return 12;
    if (n_ids != 3 || ids[0] != 11 || ids[1] != 6 || ids[2] != 12) return 13;

    char decoded[64]{};
    size_t dec_len = 0;
    if (esmc_tokenizer_decode(tok, ids, n_ids, decoded, sizeof(decoded), &dec_len) != ESMC_OK) return 14;
    if (dec_len != std::strlen(sample) || std::strcmp(decoded, sample) != 0) return 15;

    std::vector<esmc_vocab_token_t> sv(toks.size());
    size_t n_sv = 0;
    if (esmc_tokenizer_build_sem_vocab(tok, sv.data(), sv.size(), &n_sv) != ESMC_OK) return 16;

    esmc_env_t* env = nullptr;
    esmc_env_create(&env);
    esmc_env_allow_tool(env, "safe");
    esmc_sem_state_t* st = nullptr;
    if (esmc_sem_create(sv.data(), n_sv, env, &st) != ESMC_OK) return 17;
    uint64_t mask = 0;
    if (esmc_sem_compile_bitmask(st, &mask, 1) != ESMC_OK) return 18;
    const bool allow_safe = ((mask >> 13) & 1u) != 0;
    const bool allow_evil = ((mask >> 14) & 1u) != 0;
    esmc_sem_destroy(st);
    esmc_env_destroy(env);
    esmc_tokenizer_destroy(tok);
    esmc_gguf_close(g);
    if (!allow_safe || allow_evil || esmc_env_live_nodes() != 0) return 19;
    return 0;
}

}

int test_kquants_tok() {
    const int rc = test_kquants_parity();
    if (rc != 0) return rc;
    return test_gguf_tokenizer_and_sem();
}
