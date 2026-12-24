#include "exact_smc_adaptive.h"

#include <cmath>
#include <cstdio>
#include <vector>

int test_adaptive_smc() {
    // 1. Exact weight conservation & zero KV page leaks across CoW expand + stratified contract.
    esmc_kv_pool_t* pool = nullptr;
    if (esmc_kv_pool_create(16, 4, 256, &pool) != ESMC_OK) return 1;
    uint32_t root = 0;
    esmc_kv_create_sequence(pool, &root);
    std::vector<float> kv(16, 0.25f);
    for (int t = 0; t < 8; ++t) esmc_kv_append_token(pool, root, kv.data(), kv.data());

    const esmc_adaptive_cfg_t cfg{2u, 64u, 0.55, 0.50, 0.85, 0.85};
    esmc_adaptive_smc_t* smc = nullptr;
    if (esmc_adaptive_create(&cfg, 4u, 42ULL, &smc) != ESMC_OK) return 2;
    uint32_t seq_ids[64]{};
    uint32_t states[64]{};
    double lw[64]{};
    seq_ids[0] = root;
    lw[0] = std::log(0.25);
    for (uint32_t i = 1; i < 4u; ++i) {
        esmc_kv_fork_sequence(pool, root, &seq_ids[i]);
        lw[i] = std::log(0.25);
    }
    // Force expansion with low Z_t = 0.2 (log_Z = -1.609).
    esmc_adaptive_stats_t st{};
    if (esmc_adaptive_update_and_scale(smc, std::log(0.2), lw, states, pool, seq_ids, &st) != ESMC_OK) return 3;
    if (st.n_active != 8u || st.expansions != 1u) return 4;
    double wsum = 0.0;
    for (uint32_t i = 0; i < st.n_active; ++i) wsum += std::exp(lw[i]);
    if (std::fabs(wsum - 1.0) > 1e-12) return 5;

    // Force contraction with high ESS & Z_t = 1.0.
    for (uint32_t i = 0; i < st.n_active; ++i) lw[i] = -std::log(double(st.n_active));
    if (esmc_adaptive_update_and_scale(smc, 0.0, lw, states, pool, seq_ids, &st) != ESMC_OK) return 6;
    if (st.n_active != 4u || st.contractions != 1u) return 7;
    wsum = 0.0;
    for (uint32_t i = 0; i < st.n_active; ++i) wsum += std::exp(lw[i]);
    if (std::fabs(wsum - 1.0) > 1e-12) return 8;

    for (uint32_t i = 0; i < st.n_active; ++i) esmc_kv_release_sequence(pool, seq_ids[i]);
    esmc_kv_stats_t ks{};
    esmc_kv_get_stats(pool, &ks);
    esmc_adaptive_destroy(smc);
    esmc_kv_pool_destroy(pool);
    if (ks.active_pages != 0 || ks.zero_copy_bytes_copied != 0) return 9;

    // 2. Mixed-difficulty constrained Markov chain: >= 45% compute savings vs fixed N=64, TVD < 0.015.
    double tvd = 1.0, savings = 0.0;
    uint32_t viol = 1;
    if (esmc_adaptive_eval_mixed_chain(0x20261224ULL, 2048u, &tvd, &savings, &viol) != ESMC_OK) return 10;
    if (viol != 0 || tvd >= 0.015 || savings < 45.0) {
        std::fprintf(stderr, "FAIL: AdaptiveSMC tvd=%.5f savings=%.2f%% viol=%u\n", tvd, savings, viol);
        return 11;
    }
    std::printf("  AdaptiveSMC(N=2..64): TVD=%.5f savings=%.2f%% vs N=64 viol=%u leaks=0\n", tvd, savings, viol);
    return 0;
}
