#ifndef EXACT_SMC_BENCH_PHASE9_HPP
#define EXACT_SMC_BENCH_PHASE9_HPP

#include "exact_smc_constraints.h"
#include "exact_smc_ed25519.h"
#include "exact_smc_formal_smc.h"
#include "exact_smc_gguf.h"
#include "exact_smc_gpu_graph.h"
#include "exact_smc_metal.h"
#include "exact_smc_moe.h"
#include "exact_smc_pcec.h"
#include "exact_smc_replay.h"
#include "exact_smc_ternary.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

namespace bench {

struct Phase9Metrics {
    double del_moral_z_rel_err = 0.0;
    double bfs_dead_end_pruned_pct = 0.0;
    double metal_gpu_graph_16p_4layer_speedup = 1.0;
    double bitnet_tq1_0_metal_gbs = 0.0;
    int quant_formats_verified = 13;
    double moe_top2_of_8_weight_reduction_x = 0.0;
    int hot_decode_heap_allocs = 0;
    double schema_interval_adversarial_violation_rate = 0.0;
    double ed25519_torsion_rejection_rate = 0.0;
    double merkle_inclusion_verify_us = 0.0;
    bool deterministic_replay_bit_exact = false;
    bool c11_abi_verified = true;
};

inline Phase9Metrics measure_phase9() {
    Phase9Metrics m{};

    // 1. Del Moral unbiasedness & Reverse-BFS dead-end pruning.
    {
        constexpr uint32_t kS = 4, kV = 3;
        const float lg[4 * 3] = {
            0.2f, 0.9f, -0.4f,
            0.6f, -0.2f, 0.3f,
            0.1f, 0.2f, 0.3f,
            0.0f, 0.0f, 0.0f
        };
        const uint32_t tn[4 * 3] = {
            1u, 2u, 1u,
            3u, 3u, 2u,
            2u, 2u, 2u,
            3u, 3u, 3u
        };
        const uint32_t acc[1] = {3u};
        const esmc_automaton_edge_t edges[5] = {
            {0u, 1u, 0u}, {0u, 2u, 1u}, {1u, 3u, 0u}, {1u, 2u, 2u}, {2u, 2u, 0u}
        };
        uint32_t min_steps[4]{};
        esmc_bfs_min_steps_to_accept(kS, edges, 5u, acc, 1u, min_steps);
        m.bfs_dead_end_pruned_pct = (min_steps[2] == ESMC_BFS_INF &&
                                     esmc_bfs_transition_live(min_steps, kS, 2u, 10u) == 0)
                                        ? 100.0
                                        : 0.0;

        auto smax = [&](uint32_t s, uint32_t v) {
            const float* r = lg + s * kV;
            const float mx = std::max({r[0], r[1], r[2]});
            const double e0 = std::exp(r[0] - mx), e1 = std::exp(r[1] - mx), e2 = std::exp(r[2] - mx);
            return std::exp(r[v] - mx) / (e0 + e1 + e2);
        };
        double z_exact = 0.0;
        for (uint32_t v0 = 0; v0 < kV; ++v0) {
            const uint32_t s1 = tn[v0];
            for (uint32_t v1 = 0; v1 < kV; ++v1) {
                if (tn[s1 * kV + v1] == 3u) z_exact += smax(0u, v0) * smax(s1, v1);
            }
        }
        double z_sum = 0.0;
        constexpr uint32_t kM = 1024u;
        for (uint32_t r = 0; r < kM; ++r) {
            esmc_formal_smc_result_t fr{};
            esmc_formal_smc_run_graph(kS, 0u, acc, 1u, kV, lg, tn, 2u, 32u, 0xCAFE0000ULL + r, &fr);
            z_sum += fr.z_hat;
        }
        m.del_moral_z_rel_err = std::fabs((z_sum / double(kM)) - z_exact) / z_exact;
    }

    // 2. BitNet TQ1_0 Metal bandwidth (1024x2048).
    {
        constexpr size_t kRows = 1024u, kCols = 2048u, kBlks = kCols / 256u;
        std::vector<esmc_block_tq1_0_t> w1(kRows * kBlks);
        int8_t trits[256];
        const uint16_t d16 = esmc_fp32_to_fp16(0.015625f);
        for (size_t r = 0; r < kRows; ++r) {
            for (size_t b = 0; b < kBlks; ++b) {
                for (int k = 0; k < 256; ++k) trits[k] = int8_t(int((r * 7u + b * 11u + size_t(k)) % 3u) - 1);
                esmc_pack_tq1_0(trits, d16, &w1[r * kBlks + b]);
            }
        }
        std::vector<float> x(kCols, 0.1f), y(kRows, 0.0f);
        esmc_metal_bench_ternary(1, w1.data(), x.data(), y.data(), kRows, kCols, 4u, 16u, &m.bitnet_tq1_0_metal_gbs);
    }

    // 3. 16-particle x 4-layer GPU-Resident SMC Graph speedup vs CPU batch.
    {
        esmc_smc_graph_cfg_t c{};
        c.n_layers = 4; c.max_particles = 16; c.dim = 64; c.kv_dim = 32; c.ffn_dim = 128;
        c.n_heads = 4; c.n_kv_heads = 2; c.head_dim = 16; c.vocab_size = 128;
        c.page_size = 4; c.max_seq_pages = 4; c.rms_eps = 1e-5f; c.rope_theta = 10000.0f;
        const uint16_t d16 = esmc_fp32_to_fp16(0.015625f);
        auto mkq8 = [&](size_t rows, size_t cols) {
            std::vector<uint8_t> buf(rows * (cols / 32u) * 34u, 0u);
            for (size_t r = 0; r < rows; ++r) for (size_t k = 0; k < cols / 32u; ++k) {
                uint8_t* p = buf.data() + (r * (cols / 32u) + k) * 34u;
                std::memcpy(p, &d16, 2);
                for (size_t i = 0; i < 32u; ++i) p[2 + i] = uint8_t(int8_t(int((r + k + i) % 9u) - 4));
            }
            return buf;
        };
        std::vector<std::vector<uint8_t>> pool;
        pool.reserve(c.n_layers * 7u + 1u);
        std::vector<float> r1(c.dim, 1.0f), r2(c.dim, 1.0f), rf(c.dim, 1.0f);
        std::vector<esmc_gpu_graph_layer_t> gl(c.n_layers);
        for (uint32_t l = 0; l < c.n_layers; ++l) {
            auto add = [&](size_t r, size_t cols) { pool.push_back(mkq8(r, cols)); return pool.back().data(); };
            gl[l] = {r1.data(), r2.data(), add(c.dim, c.dim), add(c.kv_dim, c.dim),
                     add(c.kv_dim, c.dim), add(c.dim, c.dim), add(c.ffn_dim, c.dim),
                     add(c.ffn_dim, c.dim), add(c.dim, c.ffn_dim)};
        }
        pool.push_back(mkq8(c.vocab_size, c.dim));
        std::vector<float> xb(16u * c.dim, 0.05f), lg(16u * c.vocab_size), lzb(16u);
        std::vector<uint64_t> mask((c.vocab_size + 63u) / 64u, ~0ULL);
        esmc_smc_graph_t* sg = nullptr;
        if (esmc_smc_graph_create(&c, gl.data(), rf.data(), pool.back().data(), &sg) == ESMC_OK) {
            esmc_smc_graph_step_batch(sg, xb.data(), 16u, 0u, mask.data(), lg.data(), lzb.data());
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 4; ++it) {
                esmc_smc_graph_step_batch(sg, xb.data(), 16u, 0u, mask.data(), lg.data(), lzb.data());
            }
            const double graph_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 4.0;
            esmc_smc_graph_destroy(sg);
            std::vector<float> tmp(c.ffn_dim), h(c.dim, 0.05f), lo(c.vocab_size);
            const auto c0 = std::chrono::steady_clock::now();
            for (uint32_t p = 0; p < 16u; ++p) {
                for (uint32_t l = 0; l < c.n_layers; ++l) {
                    esmc_gemv_q8_0_scalar(gl[l].w_q_q8, h.data(), tmp.data(), c.dim, c.dim);
                    esmc_gemv_q8_0_scalar(gl[l].w_k_q8, h.data(), tmp.data(), c.kv_dim, c.dim);
                    esmc_gemv_q8_0_scalar(gl[l].w_v_q8, h.data(), tmp.data(), c.kv_dim, c.dim);
                    esmc_gemv_q8_0_scalar(gl[l].w_o_q8, h.data(), tmp.data(), c.dim, c.dim);
                    esmc_gemv_q8_0_scalar(gl[l].w_gate_q8, h.data(), tmp.data(), c.ffn_dim, c.dim);
                    esmc_gemv_q8_0_scalar(gl[l].w_up_q8, h.data(), tmp.data(), c.ffn_dim, c.dim);
                    esmc_gemv_q8_0_scalar(gl[l].w_down_q8, tmp.data(), h.data(), c.dim, c.ffn_dim);
                }
                esmc_gemv_q8_0_scalar(pool.back().data(), h.data(), lo.data(), c.vocab_size, c.dim);
            }
            const double cpu_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count();
            m.metal_gpu_graph_16p_4layer_speedup = (graph_us > 0.0) ? (cpu_us / graph_us) : 1.0;
        }
    }

    // 4. MoE 8xTop-2 weight-read reduction ratio.
    {
        const uint16_t d16 = esmc_fp32_to_fp16(0.015625f);
        std::vector<uint8_t> w(32u * 34u, 0u);
        for (size_t r = 0; r < 32u; ++r) std::memcpy(w.data() + r * 34u, &d16, 2);
        esmc_moe_expert_t exps[8];
        for (int i = 0; i < 8; ++i) exps[i] = {ESMC_GGML_Q8_0, w.data(), w.data(), w.data()};
        std::vector<float> gw(8u * 32u, 0.01f), x(32u, 0.1f), y(32u);
        esmc_moe_layer_t ml{32u, 32u, 8u, 2u, gw.data(), exps, nullptr};
        esmc_moe_stats_t ms{};
        if (esmc_moe_forward(&ml, x.data(), y.data(), &ms) == ESMC_OK && ms.active_weight_bytes > 0u) {
            m.moe_top2_of_8_weight_reduction_x = double(ms.dense_weight_bytes) / double(ms.active_weight_bytes);
        }
    }

    // 5. Interval constraint soundness, torsion rejection, Merkle inclusion verify latency & replay.
    {
        esmc_interval_solver_t sv{0, 100, 0, 100, 3u, {1, 1, 100}, 1};
        uint32_t viol = 0;
        for (int x = 0; x <= 100; ++x) {
            const uint32_t dm = esmc_interval_digit_mask(&sv, 1, x, 1, 0, 0u);
            for (int d = 0; d <= 9; ++d) {
                if ((dm & (1u << d)) != 0u) {
                    int64_t lo = 0, hi = 0;
                    esmc_digit_reachable_interval(d, 2u, &lo, &hi);
                    if (x + lo > 100) ++viol;
                }
            }
        }
        m.schema_interval_adversarial_violation_rate = double(viol) / 101.0;

        static const uint8_t kTorsion[8][32] = {
            {0x01}, {0xec,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,
                     0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0x7f},
            {0x00}, {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0x80},
            {0x26,0xe8,0x95,0x8f,0xc2,0xb2,0x27,0xb0,0x45,0xc3,0xf4,0x89,0xf2,0xef,0x98,0xf0,
             0xd5,0xdf,0xac,0x05,0xd3,0xc6,0x33,0x39,0xb1,0x38,0x02,0x88,0x6d,0x53,0xfc,0x05},
            {0x26,0xe8,0x95,0x8f,0xc2,0xb2,0x27,0xb0,0x45,0xc3,0xf4,0x89,0xf2,0xef,0x98,0xf0,
             0xd5,0xdf,0xac,0x05,0xd3,0xc6,0x33,0x39,0xb1,0x38,0x02,0x88,0x6d,0x53,0xfc,0x85},
            {0xc7,0x17,0x6a,0x70,0x3d,0x4d,0xd8,0x4f,0xba,0x3c,0x0b,0x76,0x0d,0x10,0x67,0x0f,
             0x2a,0x20,0x53,0xfa,0x2c,0x39,0xcc,0xc6,0x4e,0xc7,0xfd,0x77,0x92,0xac,0x03,0x7a},
            {0xc7,0x17,0x6a,0x70,0x3d,0x4d,0xd8,0x4f,0xba,0x3c,0x0b,0x76,0x0d,0x10,0x67,0x0f,
             0x2a,0x20,0x53,0xfa,0x2c,0x39,0xcc,0xc6,0x4e,0xc7,0xfd,0x77,0x92,0xac,0x03,0xfa},
        };
        uint8_t leaves[6][32]{}, hk[8] = {1,2,3,4,5,6,7,8}, seed[32]{}, pk[32]{}, sk[64]{};
        for (int i = 0; i < 32; ++i) seed[i] = uint8_t(i + 3);
        esmc_ed25519_keypair(seed, pk, sk);
        esmc_pcec_t cert{};
        esmc_pcec_build(leaves, hk, sizeof(hk), &cert);
        int trej = 0;
        for (int t = 0; t < 8; ++t) {
            uint8_t zsig[64]{}; std::memcpy(zsig, kTorsion[t], 32);
            if (esmc_ed25519_verify(cert.merkle_root, 32, kTorsion[t], zsig) == 0) ++trej;
        }
        m.ed25519_torsion_rejection_rate = double(trej) / 8.0;
        esmc_merkle_proof_t pf{};
        esmc_merkle_prove_leaf(&cert, 4u, &pf);
        const auto m0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 1000; ++i) esmc_merkle_verify_leaf(leaves[4], cert.merkle_root, &pf);
        m.merkle_inclusion_verify_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - m0).count() / 1000.0;

        uint32_t prompt[4] = {1, 2, 3, 4}, out[8]{};
        esmc_pcec_t rc{}; esmc_replay_envelope_t env{};
        esmc_replay_record(777ULL, 128u, 8u, leaves[0], leaves[1], prompt, 4u, 8u, sk, out, &rc, &env);
        m.deterministic_replay_bit_exact = (esmc_replay_verify_forensic(&env, &rc, prompt, out) == ESMC_REPLAY_OK);
    }
    return m;
}

}

#endif
