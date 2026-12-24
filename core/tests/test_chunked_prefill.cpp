#include "exact_smc_prefill.h"
#include "exact_smc_gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

std::vector<uint8_t> make_q8(size_t rows, size_t cols, uint32_t seed) {
    const size_t blks = cols / 32u;
    std::vector<uint8_t> out(rows * blks * 34u, 0u);
    const uint16_t d = esmc_fp32_to_fp16(0.015625f);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < blks; ++b) {
            uint8_t* p = out.data() + (r * blks + b) * 34u;
            std::memcpy(p, &d, 2);
            for (size_t i = 0; i < 32u; ++i) {
                p[2u + i] = uint8_t(int8_t(int((seed + r * 17u + b * 11u + i * 7u) % 15u) - 7));
            }
        }
    }
    return out;
}

}

int test_chunked_prefill() {
    esmc_prefill_cfg_t cfg{};
    cfg.dim = 64; cfg.kv_dim = 32; cfg.ffn_dim = 128;
    cfg.n_heads = 4; cfg.n_kv_heads = 2; cfg.head_dim = 16;
    cfg.rms_eps = 1e-5f; cfg.rope_theta = 10000.0f; cfg.default_chunk_size = 64;

    std::vector<float> r1(cfg.dim, 1.0f), r2(cfg.dim, 1.0f);
    auto wq = make_q8(cfg.dim, cfg.dim, 1), wk = make_q8(cfg.kv_dim, cfg.dim, 2);
    auto wv = make_q8(cfg.kv_dim, cfg.dim, 3), wo = make_q8(cfg.dim, cfg.dim, 4);
    auto wg = make_q8(cfg.ffn_dim, cfg.dim, 5), wu = make_q8(cfg.ffn_dim, cfg.dim, 6);
    auto wd = make_q8(cfg.dim, cfg.ffn_dim, 7);
    esmc_prefill_layer_t layer{r1.data(), r2.data(), wq.data(), wk.data(), wv.data(),
                               wo.data(), wg.data(), wu.data(), wd.data()};

    constexpr uint32_t kPrompt = 256;
    constexpr uint32_t kDecodeN = 8;
    std::vector<float> prompt_x(size_t(kPrompt) * cfg.dim);
    for (size_t i = 0; i < prompt_x.size(); ++i) prompt_x[i] = std::sin(float(i) * 0.03f) * 0.1f;

    // 1. Naive single-token sequential reference prefill.
    esmc_kv_pool_t* pool_ref = nullptr;
    if (esmc_kv_pool_create(cfg.kv_dim, 16, 128, &pool_ref) != ESMC_OK) return 1;
    uint32_t seq_ref = 0;
    esmc_kv_create_sequence(pool_ref, &seq_ref);
    std::vector<float> out_ref(prompt_x.size());
    if (esmc_chunked_prefill_layer(&cfg, &layer, pool_ref, seq_ref, prompt_x.data(), kPrompt, 1u, out_ref.data()) != ESMC_OK) {
        return 2;
    }

    // 2. Compare chunk_size = {16, 32, 64} parity <= 1e-4.
    double max_err = 0.0;
    for (uint32_t cs : {16u, 32u, 64u}) {
        esmc_kv_pool_t* pool = nullptr;
        if (esmc_kv_pool_create(cfg.kv_dim, 16, 128, &pool) != ESMC_OK) return 3;
        uint32_t sid = 0;
        esmc_kv_create_sequence(pool, &sid);
        std::vector<float> out_c(prompt_x.size());
        if (esmc_chunked_prefill_layer(&cfg, &layer, pool, sid, prompt_x.data(), kPrompt, cs, out_c.data()) != ESMC_OK) {
            return 4;
        }
        for (size_t i = 0; i < out_ref.size(); ++i) {
            max_err = std::max(max_err, std::fabs(double(out_c[i] - out_ref[i])));
        }
        esmc_kv_release_sequence(pool, sid);
        esmc_kv_stats_t st{};
        esmc_kv_get_stats(pool, &st);
        esmc_kv_pool_destroy(pool);
        if (st.active_pages != 0) return 5;
    }

    // 3. Mixed prefill chunk (64) + N=8 concurrent decode particles in ONE unified GEMM pass.
    esmc_kv_pool_t* pool_m = nullptr;
    if (esmc_kv_pool_create(cfg.kv_dim, 16, 256, &pool_m) != ESMC_OK) return 6;
    uint32_t p_sid = 0, dec_root = 0;
    esmc_kv_create_sequence(pool_m, &p_sid);
    esmc_kv_create_sequence(pool_m, &dec_root);
    std::vector<float> kv_dummy(cfg.kv_dim, 0.05f);
    for (uint32_t t = 0; t < 32u; ++t) esmc_kv_append_token(pool_m, dec_root, kv_dummy.data(), kv_dummy.data());
    uint32_t dec_sids[kDecodeN]{}, dec_pos[kDecodeN]{};
    dec_sids[0] = dec_root; dec_pos[0] = 32u;
    for (uint32_t i = 1; i < kDecodeN; ++i) {
        esmc_kv_fork_sequence(pool_m, dec_root, &dec_sids[i]);
        dec_pos[i] = 32u;
    }
    const uint32_t kMixPrefill = 64;
    std::vector<float> mix_in((kMixPrefill + kDecodeN) * cfg.dim);
    std::copy_n(prompt_x.data(), size_t(kMixPrefill) * cfg.dim, mix_in.data());
    for (size_t i = 0; i < size_t(kDecodeN) * cfg.dim; ++i) {
        mix_in[size_t(kMixPrefill) * cfg.dim + i] = std::cos(float(i) * 0.05f) * 0.1f;
    }
    std::vector<float> mix_out(mix_in.size());
    if (esmc_step_mixed_batch(&cfg, &layer, pool_m, p_sid, 0u, kMixPrefill,
                              dec_sids, dec_pos, kDecodeN, mix_in.data(), mix_out.data()) != ESMC_OK) {
        return 7;
    }
    for (size_t i = 0; i < size_t(kMixPrefill) * cfg.dim; ++i) {
        max_err = std::max(max_err, std::fabs(double(mix_out[i] - out_ref[i])));
    }
    esmc_kv_release_sequence(pool_m, p_sid);
    for (uint32_t s : dec_sids) esmc_kv_release_sequence(pool_m, s);
    esmc_kv_stats_t stm{};
    esmc_kv_get_stats(pool_m, &stm);
    esmc_kv_pool_destroy(pool_m);

    esmc_kv_release_sequence(pool_ref, seq_ref);
    esmc_kv_pool_destroy(pool_ref);

    if (max_err > 1e-4 || stm.active_pages != 0) {
        std::fprintf(stderr, "FAIL: chunked prefill err=%.3e leaks=%llu\n",
                     max_err, static_cast<unsigned long long>(stm.active_pages));
        return 8;
    }
    std::printf("  ChunkedPrefill(len=256, cs={16,32,64}, +N8 decode): err=%.2e leaks=0\n", max_err);
    return 0;
}
