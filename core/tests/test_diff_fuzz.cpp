#include "exact_smc_extra_quants.h"
#include "exact_smc_gguf.h"
#include "exact_smc_grammar.h"
#include "exact_smc_kquants.h"
#include "exact_smc_kv_quant.h"
#include "exact_smc_pcec.h"
#include "exact_smc_speculative.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

inline uint64_t xorshift(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

int fuzz_gguf(uint64_t& rng) {
    std::vector<uint8_t> buf(256);
    for (int i = 0; i < 1000; ++i) {
        const size_t sz = (i % 7 == 0) ? (size_t(xorshift(rng) % 24u)) : (32u + size_t(xorshift(rng) % 200u));
        buf.resize(sz);
        for (auto& b : buf) b = uint8_t(xorshift(rng) & 0xFFu);
        if (i % 3 == 0 && sz >= 8) {
            const uint32_t magic = ESMC_GGUF_MAGIC;
            const uint32_t ver = (i % 9 == 0) ? 2u : 3u;
            std::memcpy(buf.data(), &magic, 4);
            std::memcpy(buf.data() + 4, &ver, 4);
        }
        if (i % 5 == 0 && sz >= 24) {
            const uint64_t huge = 0xFFFFFFFFFFFFFFF0ULL;
            std::memcpy(buf.data() + 8, &huge, 8);
        }
        esmc_gguf_t* g = nullptr;
        if (esmc_gguf_open_buffer(buf.data(), buf.size(), &g) == ESMC_OK && g) {
            esmc_gguf_close(g);
        }
    }
    return 1000;
}

int fuzz_quants(uint64_t& rng) {
    constexpr size_t kRows = 4, kCols = 256;
    std::vector<float> x(kCols), f32(kRows * kCols), yr(kRows), ym(kRows);
    std::vector<uint16_t> f16(kRows * kCols);
    std::vector<uint8_t> q4(kRows * 8u * 18u), q8(kRows * 8u * 34u);
    std::vector<esmc_block_q5_0_t> q5(kRows * 8u);
    std::vector<esmc_block_q4_K_t> q4k(kRows);
    std::vector<esmc_block_q5_K_t> q5k(kRows);
    std::vector<esmc_block_q6_K_t> q6k(kRows);
    int passed = 0;

    for (int i = 0; i < 1500; ++i) {
        const uint16_t d = esmc_fp32_to_fp16(0.005f + 0.001f * float(xorshift(rng) % 16u));
        const uint16_t dm = esmc_fp32_to_fp16(0.002f + 0.001f * float(xorshift(rng) % 8u));
        for (size_t c = 0; c < kCols; ++c) x[c] = float(int(xorshift(rng) % 21u) - 10) * 0.05f;
        const int fmt = i % 8;
        double err = 0.0;
        if (fmt == 0) {
            for (auto& v : f32) v = float(int(xorshift(rng) % 21u) - 10) * 0.1f;
            for (size_t r = 0; r < kRows; ++r) {
                float s = 0.0f;
                for (size_t c = 0; c < kCols; ++c) s += f32[r * kCols + c] * x[c];
                yr[r] = s;
            }
            esmc_gemv_f32_simd(f32.data(), x.data(), ym.data(), kRows, kCols);
        } else if (fmt == 1) {
            for (auto& v : f16) v = esmc_fp32_to_fp16(float(int(xorshift(rng) % 21u) - 10) * 0.1f);
            esmc_gemv_f16_scalar(f16.data(), x.data(), yr.data(), kRows, kCols);
            esmc_gemv_f16_mt(f16.data(), x.data(), ym.data(), kRows, kCols);
        } else if (fmt == 2) {
            for (size_t b = 0; b < kRows * 8u; ++b) {
                uint8_t* p = q4.data() + b * 18u;
                std::memcpy(p, &d, 2);
                for (int j = 0; j < 16; ++j) p[2 + j] = uint8_t(xorshift(rng) & 0xFFu);
            }
            esmc_gemv_q4_0_scalar(q4.data(), x.data(), yr.data(), kRows, kCols);
            esmc_gemv_q4_0_mt(q4.data(), x.data(), ym.data(), kRows, kCols);
        } else if (fmt == 3) {
            for (auto& b : q5) {
                b.d = d;
                for (int j = 0; j < 4; ++j) b.qh[j] = uint8_t(xorshift(rng) & 0xFFu);
                for (int j = 0; j < 16; ++j) b.qs[j] = uint8_t(xorshift(rng) & 0xFFu);
            }
            esmc_gemv_q5_0_scalar(q5.data(), x.data(), yr.data(), kRows, kCols);
            esmc_gemv_q5_0_mt(q5.data(), x.data(), ym.data(), kRows, kCols);
        } else if (fmt == 4) {
            for (size_t b = 0; b < kRows * 8u; ++b) {
                uint8_t* p = q8.data() + b * 34u;
                std::memcpy(p, &d, 2);
                for (int j = 0; j < 32; ++j) p[2 + j] = uint8_t(int8_t(int(xorshift(rng) % 21u) - 10));
            }
            esmc_gemv_q8_0_scalar(q8.data(), x.data(), yr.data(), kRows, kCols);
            esmc_gemv_q8_0_mt(q8.data(), x.data(), ym.data(), kRows, kCols);
        } else if (fmt == 5) {
            for (auto& b : q4k) {
                b.d = d; b.dmin = dm;
                for (int j = 0; j < 12; ++j) b.scales[j] = uint8_t(xorshift(rng) & 0x3Fu);
                for (int j = 0; j < 128; ++j) b.qs[j] = uint8_t(xorshift(rng) & 0xFFu);
            }
            esmc_gemv_q4_k_scalar(q4k.data(), x.data(), yr.data(), kRows, kCols);
            esmc_gemv_q4_k_mt(q4k.data(), x.data(), ym.data(), kRows, kCols);
        } else if (fmt == 6) {
            for (auto& b : q5k) {
                b.d = d; b.dmin = dm;
                for (int j = 0; j < 12; ++j) b.scales[j] = uint8_t(xorshift(rng) & 0x3Fu);
                for (int j = 0; j < 32; ++j) b.qh[j] = uint8_t(xorshift(rng) & 0xFFu);
                for (int j = 0; j < 128; ++j) b.qs[j] = uint8_t(xorshift(rng) & 0xFFu);
            }
            esmc_gemv_q5_k_scalar(q5k.data(), x.data(), yr.data(), kRows, kCols);
            esmc_gemv_q5_k_mt(q5k.data(), x.data(), ym.data(), kRows, kCols);
        } else {
            for (auto& b : q6k) {
                b.d = d;
                for (int j = 0; j < 128; ++j) b.ql[j] = uint8_t(xorshift(rng) & 0xFFu);
                for (int j = 0; j < 64; ++j) b.qh[j] = uint8_t(xorshift(rng) & 0xFFu);
                for (int j = 0; j < 16; ++j) b.scales[j] = int8_t(int(xorshift(rng) % 15u) - 7);
            }
            esmc_gemv_q6_k_scalar(q6k.data(), x.data(), yr.data(), kRows, kCols);
            esmc_gemv_q6_k_mt(q6k.data(), x.data(), ym.data(), kRows, kCols);
        }
        for (size_t r = 0; r < kRows; ++r) err = std::max(err, std::fabs(double(yr[r] - ym[r])));
        if (!std::isfinite(err) || err > 5e-4) return -1;
        ++passed;
    }
    return passed;
}

int fuzz_kv(uint64_t& rng) {
    constexpr uint32_t kDim = 32;
    std::vector<float> k(kDim), v(kDim), q(kDim, 0.2f), out(kDim);
    for (int i = 0; i < 1000; ++i) {
        const auto mode = (i % 2 == 0) ? ESMC_KV_Q8_0 : ESMC_KV_Q4_0;
        esmc_kv_quant_pool_t* pool = nullptr;
        if (esmc_kv_quant_pool_create(mode, kDim, 4, 2, 16, &pool) != ESMC_OK) return -1;
        uint32_t s0 = 0, s1 = 0;
        esmc_kv_quant_create_sequence(pool, &s0);
        for (int t = 0; t < 6; ++t) {
            for (uint32_t d = 0; d < kDim; ++d) {
                k[d] = float(int(xorshift(rng) % 15u) - 7) * 0.2f;
                v[d] = float(int(xorshift(rng) % 15u) - 7) * 0.2f;
            }
            esmc_kv_quant_append_token(pool, s0, k.data(), v.data());
        }
        esmc_kv_quant_fork_sequence(pool, s0, &s1);
        const uint32_t ids[2] = {s0, s1};
        const float qs[2 * kDim]{};
        std::vector<float> outs(2 * kDim);
        esmc_flash_decode_quant_kv(pool, ids, 2, qs, 0.1767f, outs.data());
        for (float val : outs) { if (!std::isfinite(val)) { esmc_kv_quant_pool_destroy(pool); return -1; } }
        esmc_kv_quant_stats_t st{};
        esmc_kv_quant_get_stats(pool, &st);
        esmc_kv_quant_release_sequence(pool, s0);
        esmc_kv_quant_release_sequence(pool, s1);
        esmc_kv_quant_pool_destroy(pool);
        if (st.zero_copy_bytes_copied != 0u) return -1;
    }
    return 1000;
}

int fuzz_spec(uint64_t& rng) {
    uint64_t srng = 0x1234ULL;
    for (int i = 0; i < 500; ++i) {
        uint32_t dt[4]{};
        float dp[16]{}, tl[16]{};
        uint8_t vm[16]{};
        for (int j = 0; j < 4; ++j) {
            dt[j] = uint32_t(xorshift(rng) % 5u);
            for (int v = 0; v < 4; ++v) {
                dp[j * 4 + v] = float(xorshift(rng) % 10u) * 0.1f;
                tl[j * 4 + v] = float(int(xorshift(rng) % 20u) - 10) * 0.3f;
                vm[j * 4 + v] = uint8_t(xorshift(rng) % 2u);
            }
        }
        uint32_t em[4]{};
        esmc_spec_result_t res{};
        if (esmc_spec_verify_step(4, 4, dt, dp, tl, vm, nullptr, 0.0, &srng, em, &res) != ESMC_OK) return -1;
        if (!std::isfinite(res.delta_log_weight)) return -1;
        if (!res.dead_end) {
            for (uint32_t k = 0; k < res.emitted_count; ++k) {
                if (em[k] >= 4u || vm[k * 4u + em[k]] == 0u) return -1;
            }
        }
    }
    return 500;
}

int fuzz_grammar(uint64_t& rng) {
    const std::vector<const char*> vocab = {"a", "b", "c", "BAD"};
    esmc_grammar_t* g = nullptr;
    if (esmc_grammar_compile("s ::= (\"a\" | \"b\") \"c\"* ;", vocab.data(), vocab.size(), &g) != ESMC_OK) return -1;
    uint64_t mask[1]{};
    for (int i = 0; i < 500; ++i) {
        esmc_grammar_state_t* st = nullptr;
        esmc_grammar_state_create(g, nullptr, &st);
        for (int step = 0; step < 5; ++step) {
            esmc_grammar_compile_bitmask(st, mask, 1);
            const uint32_t cand = uint32_t(xorshift(rng) % 4u);
            const bool ok = ((mask[0] >> cand) & 1ULL) != 0ULL;
            const esmc_status_t rc = esmc_grammar_advance(st, cand);
            if ((rc == ESMC_OK) != ok) { esmc_grammar_state_destroy(st); esmc_grammar_destroy(g); return -1; }
        }
        esmc_grammar_state_destroy(st);
    }
    esmc_grammar_destroy(g);
    return 500;
}

int fuzz_pcec(uint64_t& rng) {
    uint8_t leaves[6][32]{};
    for (int l = 0; l < 6; ++l) for (int j = 0; j < 32; ++j) leaves[l][j] = uint8_t(l * 31 + j);
    const uint8_t key[16] = "exact-smc-fuzz!";
    esmc_pcec_t cert{};
    if (esmc_pcec_build(leaves, key, sizeof(key), &cert) != ESMC_OK) return -1;
    if (!esmc_pcec_verify(&cert, key, sizeof(key))) return -1;
    for (int i = 0; i < 500; ++i) {
        esmc_pcec_t bad = cert;
        auto* raw = reinterpret_cast<uint8_t*>(&bad);
        const size_t byte = size_t(xorshift(rng) % sizeof(bad));
        raw[byte] ^= uint8_t(1u << (xorshift(rng) % 8u));
        if (esmc_pcec_verify(&bad, key, sizeof(key)) != 0) return -1;
    }
    return 500;
}

}

int test_diff_fuzz() {
    uint64_t rng = 0xDEADC0DEBEEFCAFEULL;
    const int c1 = fuzz_gguf(rng);
    const int c2 = fuzz_quants(rng);
    const int c3 = fuzz_kv(rng);
    const int c4 = fuzz_spec(rng);
    const int c5 = fuzz_grammar(rng);
    const int c6 = fuzz_pcec(rng);
    if (c1 < 0 || c2 < 0 || c3 < 0 || c4 < 0 || c5 < 0 || c6 < 0) return 1;
    const int total = c1 + c2 + c3 + c4 + c5 + c6;
    if (total != 5000) return 2;
    std::printf("  DiffFuzz: %d/5000 passed (gguf=%d quants=%d kv=%d spec=%d gram=%d pcec=%d)\n",
                total, c1, c2, c3, c4, c5, c6);
    return 0;
}
