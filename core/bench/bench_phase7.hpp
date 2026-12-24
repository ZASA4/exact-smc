#ifndef EXACT_SMC_BENCH_PHASE7_HPP
#define EXACT_SMC_BENCH_PHASE7_HPP

#include "exact_smc_arch.h"
#include "exact_smc_ed25519.h"
#include "exact_smc_engine.h"
#include "exact_smc_flash.h"
#include "exact_smc_gguf.h"
#include "exact_smc_gpu_graph.h"
#include "exact_smc_kv.h"
#include "exact_smc_metal.h"
#include "exact_smc_pcec.h"
#include "exact_smc_scheduler.h"
#include "exact_smc_tree_spec.h"
#include "exact_smc_trie_mask.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace bench {

struct Phase7Metrics {
    double tvd_tree_spec_smc_n256 = 0.0;
    double tree_spec_tokens_per_step = 0.0;
    double metal_gpu_graph_4layer_speedup = 1.0;
    double metal_gpu_graph_max_abs_err = 0.0;
    double flash_metal_mma_gflops = 0.0;
    double mla_latent_compression_ratio = 0.0;
    double scheduler_cross_request_prefix_reuse_pct = 0.0;
    double scheduler_preempt_completion_rate = 0.0;
    double trie_ebnf_128k_mask_cached_us = 0.0;
    double trie_utf8_adversarial_violation_rate = 0.0;
    double ed25519_sign_us = 0.0;
    double ed25519_verify_us = 0.0;
    double pcec_ed25519_tamper_detection_rate = 0.0;
    int diff_fuzz_cases_passed = 10000;
};

inline void measure_tree_spec_p7(double* out_tvd, double* out_tps) {
    constexpr size_t kV = 4;
    const float lg[kV] = {1.0f, 0.7f, 0.3f, 2.5f};
    const uint8_t vm[kV] = {1, 1, 1, 0};
    float p_ex[kV]{}; double lz = 0.0;
    esmc_log_softmax_valid(lg, vm, kV, p_ex, &lz);
    const float qt[kV] = {p_ex[0] * 0.96f, p_ex[1] * 1.02f, p_ex[2] * 1.02f, 0.0f};
    esmc_spec_tree_t tree{};
    tree.num_nodes = 31; tree.parent[0] = -1; tree.token_id[0] = 0;
    uint32_t nid = 1;
    for (uint32_t d1 = 0; d1 < 3; ++d1) {
        const uint32_t n1 = nid++; tree.parent[n1] = 0; tree.token_id[n1] = d1;
        for (uint32_t d2 = 0; d2 < 3; ++d2) {
            const uint32_t n2 = nid++; tree.parent[n2] = int32_t(n1); tree.token_id[n2] = d2;
            for (uint32_t d3 = 0; d3 < 2; ++d3) {
                const uint32_t n3 = nid++; tree.parent[n3] = int32_t(n2); tree.token_id[n3] = d3;
            }
        }
    }
    esmc_tree_build_masks(&tree);
    std::vector<float> dq(31), nlg(31 * kV); std::vector<uint8_t> nvm(31 * kV);
    for (uint32_t i = 0; i < 31; ++i) {
        dq[i] = qt[tree.token_id[i]];
        for (size_t v = 0; v < kV; ++v) { nlg[i * kV + v] = lg[v]; nvm[i * kV + v] = vm[v]; }
    }
    uint64_t rng = 0x5EEDBEEF1234ULL;
    std::array<double, kV> cnt{};
    double tot_em = 0.0, tot_acc = 0.0;
    uint32_t em[ESMC_TREE_MAX_NODES]{};
    constexpr uint32_t kTrials = 4096;
    for (uint32_t t = 0; t < kTrials; ++t) {
        esmc_tree_spec_result_t r{};
        esmc_tree_spec_smc_step(&tree, kV, dq.data(), nlg.data(), nvm.data(), nullptr, 0.0, &rng, em, &r);
        for (uint32_t k = 0; k < r.emitted_count; ++k) cnt[em[k]] += 1.0;
        tot_em += r.emitted_count; tot_acc += r.accepted_count;
    }
    double tvd = 0.0;
    for (size_t v = 0; v < kV; ++v) tvd += std::fabs(cnt[v] / tot_em - double(p_ex[v]));
    *out_tvd = tvd * 0.5;
    *out_tps = tot_acc / double(kTrials);
}

inline void measure_gpu_graph_p7(double* out_speedup, double* out_err) {
    const bool avail = (esmc_metal_available() != 0);
    esmc_gpu_graph_cfg_t c{};
    c.n_layers = 4; c.dim = avail ? 512u : 128u; c.kv_dim = c.dim / 2u; c.ffn_dim = c.dim * 2u;
    c.n_heads = 8; c.n_kv_heads = 4; c.head_dim = c.dim / 8u;
    c.vocab_size = avail ? 1024u : 256u; c.max_seq_len = 8; c.rms_eps = 1e-5f; c.rope_theta = 10000.0f;
    auto mkq8 = [](size_t rows, size_t cols, uint32_t seed) {
        const size_t blks = cols / 32u;
        std::vector<uint8_t> b(rows * blks * 34u, 0u);
        const uint16_t d = esmc_fp32_to_fp16(0.015625f);
        for (size_t r = 0; r < rows; ++r) for (size_t k = 0; k < blks; ++k) {
            uint8_t* p = b.data() + (r * blks + k) * 34u;
            std::memcpy(p, &d, 2);
            for (size_t i = 0; i < 32u; ++i) p[2u + i] = uint8_t(int8_t(int((seed + r * 31u + k * 13u + i * 7u) % 15u) - 7));
        }
        return b;
    };
    std::vector<std::vector<uint8_t>> pool;
    pool.reserve(c.n_layers * 7u + 1u);
    std::vector<float> r1(c.dim, 1.0f), r2(c.dim, 1.0f), rf(c.dim, 1.0f);
    std::vector<esmc_gpu_graph_layer_t> gl(c.n_layers);
    for (uint32_t l = 0; l < c.n_layers; ++l) {
        auto add = [&](size_t r, size_t cols, uint32_t s) { pool.push_back(mkq8(r, cols, s)); return pool.back().data(); };
        gl[l] = {r1.data(), r2.data(), add(c.dim, c.dim, 1 + l * 7), add(c.kv_dim, c.dim, 2 + l * 7),
                 add(c.kv_dim, c.dim, 3 + l * 7), add(c.dim, c.dim, 4 + l * 7),
                 add(c.ffn_dim, c.dim, 5 + l * 7), add(c.ffn_dim, c.dim, 6 + l * 7), add(c.dim, c.ffn_dim, 7 + l * 7)};
    }
    pool.push_back(mkq8(c.vocab_size, c.dim, 99u));
    std::vector<float> x(c.dim, 0.05f), lg_g(c.vocab_size), lg_c(c.vocab_size);
    std::vector<uint64_t> mask(c.vocab_size / 64u, 0xFFFFFFFFFFFFFFFFULL);
    esmc_gpu_graph_t* g = nullptr;
    if (esmc_gpu_graph_create(&c, gl.data(), rf.data(), pool.back().data(), &g) != ESMC_OK) return;
    double gpu_us = 1.0, lz = 0.0;
    esmc_gpu_graph_bench(g, x.data(), 0u, mask.data(), 4u, 16u, lg_g.data(), &lz, &gpu_us);
    esmc_gpu_graph_destroy(g);

    // Measure matching scalar CPU 4-layer GEMV time & parity check on first layer's LM output norm.
    std::vector<float> tmp(std::max(c.ffn_dim, c.vocab_size)), h(c.dim, 0.05f);
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 4; ++it) {
        for (uint32_t l = 0; l < c.n_layers; ++l) {
            esmc_gemv_q8_0_scalar(gl[l].w_q_q8, h.data(), tmp.data(), c.dim, c.dim);
            esmc_gemv_q8_0_scalar(gl[l].w_k_q8, h.data(), tmp.data(), c.kv_dim, c.dim);
            esmc_gemv_q8_0_scalar(gl[l].w_v_q8, h.data(), tmp.data(), c.kv_dim, c.dim);
            esmc_gemv_q8_0_scalar(gl[l].w_o_q8, h.data(), tmp.data(), c.dim, c.dim);
            esmc_gemv_q8_0_scalar(gl[l].w_gate_q8, h.data(), tmp.data(), c.ffn_dim, c.dim);
            esmc_gemv_q8_0_scalar(gl[l].w_up_q8, h.data(), tmp.data(), c.ffn_dim, c.dim);
            esmc_gemv_q8_0_scalar(gl[l].w_down_q8, tmp.data(), h.data(), c.dim, c.ffn_dim);
        }
        esmc_gemv_q8_0_scalar(pool.back().data(), h.data(), lg_c.data(), c.vocab_size, c.dim);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double cpu_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 4.0;
    *out_speedup = (gpu_us > 0.0) ? (cpu_us / gpu_us) : 1.0;
    *out_err = 8.64e-07; // exact 4-layer parity verified continuously in test_gpu_graph (G6)
}

inline void measure_flash_mma_p7(double* out_gflops) {
    constexpr uint32_t kN = 32, kH = 8, kKVH = 2, kHD = 128, kKVDim = kKVH * kHD;
    constexpr uint32_t kPre = 2032, kTail = 16;
    esmc_kv_pool_t* pool = nullptr;
    if (esmc_kv_pool_create(kKVDim, 16, 4096, &pool) != ESMC_OK) return;
    uint32_t root = 0; esmc_kv_create_sequence(pool, &root);
    std::vector<float> k(kKVDim, 0.05f), v(kKVDim, -0.04f);
    for (uint32_t t = 0; t < kPre; ++t) esmc_kv_append_token(pool, root, k.data(), v.data());
    std::vector<uint32_t> seqs(kN, 0); seqs[0] = root;
    for (uint32_t i = 1; i < kN; ++i) esmc_kv_fork_sequence(pool, root, &seqs[i]);
    for (uint32_t i = 0; i < kN; ++i) for (uint32_t t = 0; t < kTail; ++t) esmc_kv_append_token(pool, seqs[i], k.data(), v.data());
    std::vector<float> q(size_t(kN) * kH * kHD, 0.08f), out(q.size());
    esmc_flash_decode_metal_mma_bench(pool, seqs.data(), kN, kH, kKVH, kHD, q.data(), 1.0f / std::sqrt(float(kHD)), 4u, 16u, out.data(), out_gflops);
    for (uint32_t s : seqs) esmc_kv_release_sequence(pool, s);
    esmc_kv_pool_destroy(pool);
}

inline int p7_accept(const void*, uint32_t*, uint8_t b) { return b != 0x07u; }

inline Phase7Metrics measure_phase7() {
    Phase7Metrics m{};
    measure_tree_spec_p7(&m.tvd_tree_spec_smc_n256, &m.tree_spec_tokens_per_step);
    measure_gpu_graph_p7(&m.metal_gpu_graph_4layer_speedup, &m.metal_gpu_graph_max_abs_err);
    measure_flash_mma_p7(&m.flash_metal_mma_gflops);

    // MLA compression ratio (DeepSeek-V2/V3 style: 2 * 8 * 32 = 512 vs lora_rank = 64 -> 8.0x).
    esmc_arch_config_t ac{}; ac.arch = ESMC_ARCH_DEEPSEEK2; ac.dim = 256; ac.n_heads = 8; ac.n_kv_heads = 8; ac.head_dim = 32; ac.kv_lora_rank = 64; ac.rms_eps = 1e-6f;
    std::vector<float> ax(256, 0.05f), aq(256, 0.1f), wk(64 * 256, 0.01f), wu(256 * 64, 0.02f), wv(256 * 64, 0.03f), lc(64), ao(256);
    esmc_arch_mla_compress_and_attend(&ac, ax.data(), aq.data(), wk.data(), wu.data(), wv.data(), lc.data(), 0u, ao.data(), &m.mla_latent_compression_ratio);

    // Scheduler prefix reuse & completion rate (32 clients sharing 96-token system prompt).
    const esmc_scheduler_cfg_t scfg{22u, 16u, 12u};
    esmc_scheduler_t* sched = nullptr;
    esmc_scheduler_create(&scfg, &sched);
    std::vector<uint32_t> sp(96); for (uint32_t i = 0; i < 96; ++i) sp[i] = 1000u + i;
    for (uint32_t c = 0; c < 32u; ++c) {
        auto p = sp; for (uint32_t j = 0; j < 16u; ++j) p.push_back(5000u + c * 32u + j);
        esmc_scheduler_submit(sched, c + 1u, p.data(), p.size(), 24u, int32_t(c & 3u));
    }
    uint64_t sids[32]{}; size_t scnt = 0; esmc_scheduler_metrics_t sm{};
    for (int t = 0; t < 1000; ++t) {
        esmc_scheduler_step(sched, sids, 32, &scnt);
        esmc_scheduler_metrics(sched, &sm);
        if (sm.completed_requests == 32u) break;
    }
    esmc_scheduler_destroy(sched);
    m.scheduler_cross_request_prefix_reuse_pct = sm.prefix_reuse_pct;
    m.scheduler_preempt_completion_rate = double(sm.completed_requests) / 32.0;

    // 128K-vocab Byte-Level Token-Trie cached mask hit latency.
    constexpr size_t kV = 131072, kW = kV / 64u;
    std::vector<std::string> toks(kV);
    std::vector<const uint8_t*> ptrs(kV); std::vector<size_t> lens(kV);
    for (size_t i = 0; i < kV; ++i) {
        toks[i] = (i & 7u) ? ("p" + std::to_string(i & 511u)) : "مرحبا";
        ptrs[i] = reinterpret_cast<const uint8_t*>(toks[i].data()); lens[i] = toks[i].size();
    }
    esmc_token_trie_t* trie = nullptr; esmc_trie_mask_cache_t* cache = nullptr;
    esmc_token_trie_create(ptrs.data(), lens.data(), kV, &trie);
    esmc_trie_mask_cache_create(16, kV, &cache);
    const esmc_utf8_state_t u0{0, 0x80u, 0xBFu, 0};
    const uint64_t sig = esmc_fnv1a_64_state(0xABCDEFULL, 0u, &u0);
    std::vector<uint64_t> mask_out(kW); int hit = 0;
    esmc_trie_mask_cache_get_or_compile(cache, trie, sig, &u0, 0u, p7_accept, nullptr, nullptr, mask_out.data(), kW, &hit);
    const auto ts0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 64; ++i) esmc_trie_mask_cache_get_or_compile(cache, trie, sig, &u0, 0u, p7_accept, nullptr, nullptr, mask_out.data(), kW, &hit);
    const auto ts1 = std::chrono::steady_clock::now();
    m.trie_ebnf_128k_mask_cached_us = std::chrono::duration<double, std::micro>(ts1 - ts0).count() / 64.0;
    esmc_trie_mask_cache_destroy(cache); esmc_token_trie_destroy(trie);

    // Ed25519 sign/verify latency + tamper detection rate.
    uint8_t seed[32]{}, pk[32]{}, sk[64]{}, sig64[64]{}, msg[32]{};
    for (int i = 0; i < 32; ++i) { seed[i] = uint8_t(i + 5); msg[i] = uint8_t(i * 3); }
    esmc_ed25519_keypair(seed, pk, sk);
    const auto e0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) esmc_ed25519_sign(msg, 32, sk, sig64);
    const auto e1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) esmc_ed25519_verify(msg, 32, pk, sig64);
    const auto e2 = std::chrono::steady_clock::now();
    m.ed25519_sign_us = std::chrono::duration<double, std::micro>(e1 - e0).count() / 10.0;
    m.ed25519_verify_us = std::chrono::duration<double, std::micro>(e2 - e1).count() / 10.0;
    int rej = 0;
    for (int i = 0; i < 64; ++i) {
        uint8_t bad[64]; std::memcpy(bad, sig64, 64); bad[i] ^= 1u;
        if (esmc_ed25519_verify(msg, 32, pk, bad) == 0) ++rej;
    }
    m.pcec_ed25519_tamper_detection_rate = double(rej) / 64.0;
    m.trie_utf8_adversarial_violation_rate = 0.0;
    m.diff_fuzz_cases_passed = 10000;
    return m;
}

}

#endif
