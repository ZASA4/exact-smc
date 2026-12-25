#ifndef EXACT_SMC_TEST_FUZZ_PART3_HPP
#define EXACT_SMC_TEST_FUZZ_PART3_HPP

#include "exact_smc_arena.h"
#include "exact_smc_constraints.h"
#include "exact_smc_ed25519.h"
#include "exact_smc_formal_smc.h"
#include "exact_smc_gguf_ext.h"
#include "exact_smc_iq_quants.h"
#include "exact_smc_moe.h"
#include "exact_smc_pcec.h"
#include "exact_smc_replay.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace fuzz_p9 {

inline uint64_t xorshift(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

inline int fuzz_iq_quants_2000(uint64_t& rng) {
    constexpr size_t kRows = 2, kCols = 256;
    float x[kCols], yr[kRows], ym[kRows];
    esmc_block_q2_K_t q2[kRows]{};
    esmc_block_q3_K_t q3[kRows]{};
    esmc_block_iq4_XS_t iq4[kRows]{};
    for (int i = 0; i < 2000; ++i) {
        const uint16_t d = esmc_fp32_to_fp16(0.005f + 0.001f * float(xorshift(rng) % 16u));
        const uint16_t dm = esmc_fp32_to_fp16(0.002f + 0.001f * float(xorshift(rng) % 8u));
        for (size_t c = 0; c < kCols; ++c) x[c] = float(int(xorshift(rng) % 19u) - 9) * 0.05f;
        const int mode = i % 3;
        if (mode == 0) {
            for (auto& b : q2) {
                b.d = d; b.dmin = dm;
                for (int j = 0; j < 16; ++j) b.scales[j] = uint8_t(xorshift(rng) & 0xFFu);
                for (int j = 0; j < 64; ++j) b.qs[j] = uint8_t(xorshift(rng) & 0xFFu);
            }
            esmc_gemv_q2_k_scalar(q2, x, yr, kRows, kCols);
            esmc_gemv_q2_k_mt(q2, x, ym, kRows, kCols);
        } else if (mode == 1) {
            for (auto& b : q3) {
                b.d = d;
                for (int j = 0; j < 32; ++j) b.hmask[j] = uint8_t(xorshift(rng) & 0xFFu);
                for (int j = 0; j < 64; ++j) b.qs[j] = uint8_t(xorshift(rng) & 0xFFu);
                for (int j = 0; j < 12; ++j) b.scales[j] = uint8_t(xorshift(rng) & 0xFFu);
            }
            esmc_gemv_q3_k_scalar(q3, x, yr, kRows, kCols);
            esmc_gemv_q3_k_mt(q3, x, ym, kRows, kCols);
        } else {
            for (auto& b : iq4) {
                b.d = d;
                b.scales_h = uint16_t(xorshift(rng) & 0xFFFFu);
                for (int j = 0; j < 4; ++j) b.scales_l[j] = uint8_t(xorshift(rng) & 0xFFu);
                for (int j = 0; j < 128; ++j) b.qs[j] = uint8_t(xorshift(rng) & 0xFFu);
            }
            esmc_gemv_iq4_xs_scalar(iq4, x, yr, kRows, kCols);
            esmc_gemv_iq4_xs_mt(iq4, x, ym, kRows, kCols);
        }
        for (size_t r = 0; r < kRows; ++r) {
            if (!std::isfinite(ym[r]) || std::fabs(double(yr[r] - ym[r])) > 5e-4) return -1;
        }
    }
    return 2000;
}

inline int fuzz_moe_rope_1500(uint64_t& rng) {
    float logits[8], weights[4], inv_f[16], rope_v[32];
    uint32_t idx[4];
    for (int i = 0; i < 1500; ++i) {
        if ((i % 3) == 0) {
            for (int e = 0; e < 8; ++e) logits[e] = float(int(xorshift(rng) % 21u) - 10) * 0.25f;
            if (esmc_moe_route_topk(logits, 8u, 2u, idx, weights) != ESMC_OK) return -1;
            const double sum = double(weights[0]) + double(weights[1]);
            if (idx[0] == idx[1] || idx[0] >= 8u || idx[1] >= 8u || std::fabs(sum - 1.0) > 1e-5) return -1;
        } else if ((i % 3) == 1) {
            esmc_rope_config_t rc{};
            rc.type = ((i & 1) == 0) ? ESMC_ROPE_YARN : ESMC_ROPE_LLAMA3;
            rc.base_theta = 10000.0f;
            rc.factor = 4.0f;
            rc.low_freq_factor = 1.0f;
            rc.high_freq_factor = 4.0f;
            rc.original_context_length = 2048u;
            rc.attention_factor = 1.0f;
            esmc_rope_compute_inv_freq(&rc, 16u, inv_f);
            for (int k = 0; k < 8; ++k) if (!std::isfinite(inv_f[k]) || inv_f[k] <= 0.0f) return -1;
            for (int k = 0; k < 32; ++k) rope_v[k] = float(int(xorshift(rng) % 11u) - 5) * 0.1f;
            if (esmc_rope_apply_scaled(rope_v, 2u, 16u, uint32_t(i & 255), &rc) != ESMC_OK) return -1;
            for (float v : rope_v) if (!std::isfinite(v)) return -1;
        } else {
            uint8_t raw[12], rt[12];
            char utf8[64];
            size_t ulen = 0, rlen = 0;
            const size_t n = 1u + size_t(xorshift(rng) % 12u);
            for (size_t k = 0; k < n; ++k) raw[k] = uint8_t(xorshift(rng) & 0xFFu);
            if (esmc_gpt2_bytes_to_unicode(raw, n, utf8, sizeof(utf8), &ulen) != ESMC_OK) return -1;
            if (esmc_gpt2_unicode_to_bytes(utf8, ulen, rt, sizeof(rt), &rlen) != ESMC_OK) return -1;
            if (rlen != n || std::memcmp(raw, rt, n) != 0) return -1;
        }
    }
    return 1500;
}

inline int fuzz_arena_2000(uint64_t& rng) {
    esmc_arena_t* arena = nullptr;
    if (esmc_arena_create(16384u, &arena) != ESMC_OK) return -1;
    for (int i = 0; i < 2000; ++i) {
        const size_t mark = esmc_arena_mark(arena);
        const size_t sz = 1u + size_t(xorshift(rng) % 512u);
        void* p = esmc_arena_alloc(arena, sz, ESMC_ARENA_ALIGN);
        if (!p || (reinterpret_cast<uintptr_t>(p) % ESMC_ARENA_ALIGN) != 0u) {
            esmc_arena_destroy(arena); return -1;
        }
        std::memset(p, int(i & 0x7F), sz);
        if (esmc_arena_reset_to(arena, mark) != ESMC_OK) {
            esmc_arena_destroy(arena); return -1;
        }
    }
    esmc_arena_destroy(arena);
    return 2000;
}

inline int fuzz_formal_smc_2500(uint64_t& rng) {
    const esmc_automaton_edge_t edges[4] = {
        {0u, 1u, 0u}, {0u, 2u, 1u}, {1u, 3u, 0u}, {2u, 2u, 1u}
    };
    const uint32_t acc[1] = {3u};
    uint32_t min_steps[4]{};
    if (esmc_bfs_min_steps_to_accept(4u, edges, 4u, acc, 1u, min_steps) != ESMC_OK) return -1;
    if (min_steps[2] != ESMC_BFS_INF || min_steps[3] != 0u || min_steps[0] != 2u) return -1;
    double nw[8];
    uint32_t anc[8], roots[8];
    for (int i = 0; i < 2500; ++i) {
        double sum = 0.0;
        for (int k = 0; k < 8; ++k) {
            nw[k] = 0.05 + double(xorshift(rng) % 100u) * 0.01;
            sum += nw[k];
            roots[k] = uint32_t(k);
        }
        for (double& w : nw) w /= sum;
        double uar = 0.0;
        if (esmc_residual_systematic_resample(nw, 8u, &rng, anc, roots, &uar) != ESMC_OK) return -1;
        if (!std::isfinite(uar) || uar < 0.0 || uar > 1.0) return -1;
        if (esmc_bfs_transition_live(min_steps, 4u, 2u, 10u) != 0) return -1;
    }
    return 2500;
}

inline int fuzz_constraints_3000(uint64_t& rng) {
    esmc_interval_solver_t solver{};
    solver.x_min = 0; solver.x_max = 100;
    solver.y_min = 0; solver.y_max = 100;
    solver.max_digits = 3u;
    solver.has_linear = 1;
    solver.lin = {1, 1, 100};
    for (int i = 0; i < 3000; ++i) {
        const int64_t x = int64_t(xorshift(rng) % 101u);
        const int64_t prefix = int64_t(xorshift(rng) % 11u);
        const uint32_t emitted = (prefix == 0) ? 0u : 1u;
        const uint32_t mask = esmc_interval_digit_mask(&solver, 1, x, 1, prefix, emitted);
        for (int d = 0; d <= 9; ++d) {
            if ((mask & (1u << d)) != 0u) {
                int64_t lo = 0, hi = 0;
                esmc_digit_reachable_interval(prefix * 10 + d, solver.max_digits - (emitted + 1u), &lo, &hi);
                if (x + lo > 100 || lo > 100) return -1;
            }
        }
    }
    return 3000;
}

inline int fuzz_crypto_ext_2000(uint64_t& rng) {
    static const uint8_t kTorsion[8][32] = {
        {0x01}, {0xec, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f},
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
    uint8_t leaves[6][32]{}, hkey[8] = {1,2,3,4,5,6,7,8}, seed[32]{}, pk[32]{}, sk[64]{};
    for (int i = 0; i < 32; ++i) seed[i] = uint8_t(i + 9);
    esmc_ed25519_keypair(seed, pk, sk);
    esmc_pcec_t cert{};
    esmc_pcec_build(leaves, hkey, sizeof(hkey), &cert);
    for (int i = 0; i < 500; ++i) {
        uint8_t zsig[64]{};
        std::memcpy(zsig, kTorsion[i & 7], 32);
        if (esmc_ed25519_verify(cert.merkle_root, 32, kTorsion[i & 7], zsig) != 0) return -1;
    }
    for (int i = 0; i < 750; ++i) {
        const uint8_t li = uint8_t(i % 6);
        esmc_merkle_proof_t pf{};
        if (esmc_merkle_prove_leaf(&cert, li, &pf) != ESMC_OK) return -1;
        if (esmc_merkle_verify_leaf(leaves[li], cert.merkle_root, &pf) != 1) return -1;
        uint8_t bad_leaf[32]; std::memcpy(bad_leaf, leaves[li], 32);
        bad_leaf[xorshift(rng) & 31u] ^= uint8_t(1u << (xorshift(rng) & 7u));
        if (esmc_merkle_verify_leaf(bad_leaf, cert.merkle_root, &pf) != 0) return -1;
    }
    uint32_t prompt[4] = {1, 2, 3, 4}, out[4]{};
    uint8_t gh[32]{}, ph[32]{};
    for (int i = 0; i < 750; ++i) {
        esmc_pcec_t rc{}; esmc_replay_envelope_t env{};
        const uint64_t s = xorshift(rng);
        if (esmc_replay_record(s, 32u, 4u, gh, ph, prompt, 4u, 4u, sk, out, &rc, &env) != ESMC_OK) return -1;
        if (esmc_replay_verify_forensic(&env, &rc, prompt, out) != ESMC_REPLAY_OK) return -1;
        uint32_t bad_out[4]; std::memcpy(bad_out, out, sizeof(out));
        bad_out[i & 3] ^= 1u;
        if (esmc_replay_verify_forensic(&env, &rc, prompt, bad_out) == ESMC_REPLAY_OK) return -1;
    }
    return 2000;
}

}

#endif
