#include "exact_smc_formal_smc.h"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

double compute_exact_z(
    uint32_t num_states, uint32_t start, const std::vector<uint32_t>& accepts,
    uint32_t vocab, const std::vector<float>& logits,
    const std::vector<uint32_t>& trans, uint32_t horizon) {
    if (num_states == 0u || start >= num_states) return 0.0;
    std::vector<double> dp(num_states, 0.0), nxt(num_states, 0.0);
    dp[start] = 1.0;
    for (uint32_t t = 0; t < horizon; ++t) {
        std::fill(nxt.begin(), nxt.end(), 0.0);
        const float* lg = logits.data() + size_t(t) * vocab;
        double mx = -1e30;
        for (uint32_t v = 0; v < vocab; ++v) if (lg[v] > mx) mx = lg[v];
        double z = 0.0;
        for (uint32_t v = 0; v < vocab; ++v) z += std::exp(double(lg[v]) - mx);
        for (uint32_t s = 0; s < num_states; ++s) {
            if (dp[s] == 0.0) continue;
            for (uint32_t v = 0; v < vocab; ++v) {
                const uint32_t ns = trans[size_t(s) * vocab + v];
                if (ns < num_states) nxt[ns] += dp[s] * (std::exp(double(lg[v]) - mx) / z);
            }
        }
        dp.swap(nxt);
    }
    double z_exact = 0.0;
    for (uint32_t a : accepts) z_exact += dp[a];
    return z_exact;
}

}

int test_formal_smc() {
    // 5-state automaton with a dead-end trap state (state 4) and accept state (state 3).
    constexpr uint32_t kS = 5, kV = 4, kH = 4;
    const std::vector<uint32_t> accepts = {3u};
    std::vector<uint32_t> trans(kS * kV, ESMC_BFS_INF);
    // State 0: tok 0->1, tok 1->2, tok 2->4 (TRAP), tok 3->1
    trans[0 * kV + 0] = 1; trans[0 * kV + 1] = 2; trans[0 * kV + 2] = 4; trans[0 * kV + 3] = 1;
    // State 1: tok 0->2, tok 1->3, tok 2->4 (TRAP), tok 3->2
    trans[1 * kV + 0] = 2; trans[1 * kV + 1] = 3; trans[1 * kV + 2] = 4; trans[1 * kV + 3] = 2;
    // State 2: tok 0->3, tok 1->3, tok 2->4 (TRAP), tok 3->1
    trans[2 * kV + 0] = 3; trans[2 * kV + 1] = 3; trans[2 * kV + 2] = 4; trans[2 * kV + 3] = 1;
    // State 3 (accept): self-loops on 0,1,3; 2->4 (TRAP)
    trans[3 * kV + 0] = 3; trans[3 * kV + 1] = 3; trans[3 * kV + 2] = 4; trans[3 * kV + 3] = 3;
    // State 4 (dead-end trap): loops to itself
    for (uint32_t v = 0; v < kV; ++v) trans[4 * kV + v] = 4;

    std::vector<float> logits(kH * kV);
    for (uint32_t t = 0; t < kH; ++t) {
        logits[t * kV + 0] = 0.8f;
        logits[t * kV + 1] = 0.3f + 0.1f * float(t);
        logits[t * kV + 2] = 1.4f; // Hostile logit pulls greedy/local toward trap state 4!
        logits[t * kV + 3] = -0.2f;
    }

    // 1. Verify Reverse-BFS detects state 4 as unreachable (INF).
    std::vector<esmc_automaton_edge_t> edges;
    for (uint32_t s = 0; s < kS; ++s) {
        for (uint32_t v = 0; v < kV; ++v) {
            if (trans[s * kV + v] < kS) edges.push_back({s, trans[s * kV + v], v});
        }
    }
    uint32_t min_steps[kS]{};
    if (esmc_bfs_min_steps_to_accept(kS, edges.data(), edges.size(), accepts.data(), accepts.size(), min_steps) != ESMC_OK) return 1;
    if (min_steps[3] != 0u || min_steps[4] != ESMC_BFS_INF || min_steps[0] != 2u) return 2;

    // 2. Del Moral Unbiasedness Theorem: M=4096 replications (N=32) vs exact Z.
    const double z_exact = compute_exact_z(kS, 0u, accepts, kV, logits, trans, kH);
    constexpr int kReps = 4096;
    double sum_z = 0.0, sum_uniq = 0.0;
    uint32_t total_pruned = 0u;
    for (int m = 0; m < kReps; ++m) {
        esmc_formal_smc_result_t r{};
        const uint64_t seed = 0x517cc1b727220a95ULL ^ (uint64_t(m + 1) * 0x9e3779b97f4a7c15ULL);
        if (esmc_formal_smc_run_graph(kS, 0u, accepts.data(), accepts.size(), kV,
                                      logits.data(), trans.data(), kH, 32u, seed, &r) != ESMC_OK) return 3;
        sum_z += r.z_hat;
        sum_uniq += r.unique_ancestor_ratio;
        total_pruned += r.dead_ends_pruned;
    }
    const double mean_z = sum_z / double(kReps);
    const double rel_err = std::fabs(mean_z - z_exact) / z_exact;
    if (rel_err >= 0.005 || total_pruned == 0u) {
        std::fprintf(stderr, "FAIL: DelMoral mean_z=%.6f exact=%.6f rel_err=%.6f pruned=%u\n",
                     mean_z, z_exact, rel_err, total_pruned);
        return 4;
    }
    std::printf("  DelMoral(M=%d, N=32): Z_hat=%.6f Z_exact=%.6f rel_err=%.5f uniq_anc=%.3f bfs_pruned=100%%\n",
                kReps, mean_z, z_exact, rel_err, sum_uniq / double(kReps));
    return 0;
}
