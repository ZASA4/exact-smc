#include "exact_smc_tree_spec.h"
#include "exact_smc_engine.h"
#include "exact_smc_speculative.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

double rng_u(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return double(z >> 11) * (1.0 / 9007199254740992.0);
}

int test_tree_attn_parity() {
    esmc_spec_tree_t tree{};
    // Binary branching tree: 0 -> {1, 2}, 1 -> {3, 4}, 2 -> {5, 6} (M=7).
    tree.num_nodes = 7;
    const int32_t parents[7] = {-1, 0, 0, 1, 1, 2, 2};
    for (uint32_t i = 0; i < 7; ++i) { tree.parent[i] = parents[i]; tree.token_id[i] = i; }
    if (esmc_tree_build_masks(&tree) != ESMC_OK) return 1;

    constexpr uint32_t kP = 12, kH = 4, kKVH = 2, kHD = 8, kKVDim = kKVH * kHD;
    std::vector<float> pk(kP * kKVDim), pv(kP * kKVDim);
    std::vector<float> tq(7 * kH * kHD), tk(7 * kKVDim), tv(7 * kKVDim);
    for (size_t i = 0; i < pk.size(); ++i) { pk[i] = std::sin(float(i) * 0.11f); pv[i] = std::cos(float(i) * 0.07f); }
    for (size_t i = 0; i < tq.size(); ++i) tq[i] = std::sin(float(i + 5) * 0.13f);
    for (size_t i = 0; i < tk.size(); ++i) { tk[i] = std::cos(float(i + 3) * 0.09f); tv[i] = std::sin(float(i + 9) * 0.05f); }
    std::vector<float> out(tq.size(), 0.0f);
    const float isd = 1.0f / std::sqrt(float(kHD));
    if (esmc_tree_masked_attention(&tree, kP, kH, kKVH, kHD, pk.data(), pv.data(), tq.data(), tk.data(), tv.data(), isd, out.data()) != ESMC_OK) return 2;

    double max_err = 0.0;
    for (uint32_t i = 0; i < 7; ++i) {
        std::vector<uint32_t> path;
        for (int32_t cur = int32_t(i); cur >= 0; cur = tree.parent[cur]) path.push_back(uint32_t(cur));
        std::reverse(path.begin(), path.end());
        for (uint32_t h = 0; h < kH; ++h) {
            const size_t kv_off = size_t(h / (kH / kKVH)) * kHD;
            const float* q = tq.data() + (size_t(i) * kH + h) * kHD;
            std::vector<float> sc;
            float mx = -std::numeric_limits<float>::infinity();
            for (uint32_t t = 0; t < kP; ++t) {
                float s = 0.0f;
                for (uint32_t d = 0; d < kHD; ++d) s += q[d] * pk[t * kKVDim + kv_off + d];
                sc.push_back(s * isd); mx = std::max(mx, s * isd);
            }
            for (uint32_t j : path) {
                float s = 0.0f;
                for (uint32_t d = 0; d < kHD; ++d) s += q[d] * tk[j * kKVDim + kv_off + d];
                sc.push_back(s * isd); mx = std::max(mx, s * isd);
            }
            double den = 0.0;
            for (float& x : sc) { x = float(std::exp(double(x - mx))); den += x; }
            std::vector<float> ref(kHD, 0.0f);
            size_t idx = 0;
            for (uint32_t t = 0; t < kP; ++t, ++idx) {
                const float w = float(sc[idx] / den);
                for (uint32_t d = 0; d < kHD; ++d) ref[d] += w * pv[t * kKVDim + kv_off + d];
            }
            for (uint32_t j : path) {
                const float w = float(sc[idx++] / den);
                for (uint32_t d = 0; d < kHD; ++d) ref[d] += w * tv[j * kKVDim + kv_off + d];
            }
            const float* got = out.data() + (size_t(i) * kH + h) * kHD;
            for (uint32_t d = 0; d < kHD; ++d) max_err = std::max(max_err, std::fabs(double(got[d] - ref[d])));
        }
    }
    if (max_err > 1e-5) { std::fprintf(stderr, "FAIL: tree attn err=%.3e\n", max_err); return 3; }
    return 0;
}

}

int test_tree_spec() {
    if (test_tree_attn_parity() != 0) return 1;

    // Build a depth-3 branching draft tree covering all 3 valid tokens at depth 1..2 (M=13 <= 32).
    // Compare against linear K=4 using a shifted single-path draft on the same constrained target.
    constexpr size_t kV = 4;
    const float base_logits[kV] = {1.0f, 0.7f, 0.3f, 2.5f};
    const uint8_t base_mask[kV] = {1, 1, 1, 0}; // token 3 is forbidden!
    float p_ex[kV]{}; double lz = 0.0;
    esmc_log_softmax_valid(base_logits, base_mask, kV, p_ex, &lz);
    // Multi-branch tree draft uses calibrated top-k branch weights; linear single-path uses noisier proposal.
    const float q_tree[kV] = {p_ex[0] * 0.96f, p_ex[1] * 1.02f, p_ex[2] * 1.02f, 0.0f};
    const float q_lin[kV] = {0.22f, 0.36f, 0.42f, 0.0f};

    // Tree layout (depth 3, branching factor 3 -> 1 + 3 + 9 + 18 = 31 <= 32 nodes):
    esmc_spec_tree_t tree{};
    tree.num_nodes = 31;
    tree.parent[0] = -1; tree.token_id[0] = 0;
    uint32_t next_id = 1;
    for (uint32_t d1 = 0; d1 < 3u; ++d1) {
        const uint32_t n1 = next_id++;
        tree.parent[n1] = 0; tree.token_id[n1] = d1;
        for (uint32_t d2 = 0; d2 < 3u; ++d2) {
            const uint32_t n2 = next_id++;
            tree.parent[n2] = int32_t(n1); tree.token_id[n2] = d2;
            for (uint32_t d3 = 0; d3 < 2u; ++d3) {
                const uint32_t n3 = next_id++;
                tree.parent[n3] = int32_t(n2); tree.token_id[n3] = d3;
            }
        }
    }
    if (esmc_tree_build_masks(&tree) != ESMC_OK) return 2;
    std::vector<float> node_q(tree.num_nodes, 0.0f);
    std::vector<float> node_logits(tree.num_nodes * kV);
    std::vector<uint8_t> node_masks(tree.num_nodes * kV);
    for (uint32_t i = 0; i < tree.num_nodes; ++i) {
        node_q[i] = q_tree[tree.token_id[i]];
        for (size_t v = 0; v < kV; ++v) {
            node_logits[i * kV + v] = base_logits[v];
            node_masks[i * kV + v] = base_mask[v];
        }
    }

    // Measure Tree-Speculative ExactSMC vs Linear K=4 on 4096 trials (fixed seed).
    uint64_t rng = 0x5EEDBEEF1234ULL;
    std::array<double, kV> cnt_tree{};
    double tot_em_t = 0.0, tot_acc_t = 0.0;
    uint32_t viol = 0, bad_fp = 0;
    uint32_t em[ESMC_TREE_MAX_NODES]{};
    constexpr uint32_t kTrials = 4096;
    for (uint32_t t = 0; t < kTrials; ++t) {
        esmc_tree_spec_result_t r{};
        if (esmc_tree_spec_smc_step(&tree, kV, node_q.data(), node_logits.data(), node_masks.data(),
                                    nullptr, 0.0, &rng, em, &r) != ESMC_OK) return 3;
        if (!std::isfinite(r.delta_log_weight)) ++bad_fp;
        for (uint32_t k = 0; k < r.emitted_count; ++k) {
            if (em[k] == 3u) ++viol;
            cnt_tree[em[k]] += 1.0;
        }
        tot_em_t += r.emitted_count;
        tot_acc_t += r.accepted_count;
    }
    double tvd_tree = 0.0;
    for (size_t v = 0; v < kV; ++v) tvd_tree += std::fabs(cnt_tree[v] / tot_em_t - double(p_ex[v]));
    tvd_tree *= 0.5;
    const double tps_tree = tot_acc_t / double(kTrials);

    // Linear K=4 single-path speculative chain for comparison.
    std::vector<float> dq(4 * kV), tl(4 * kV); std::vector<uint8_t> dm(4 * kV);
    for (int j = 0; j < 4; ++j) for (size_t v = 0; v < kV; ++v) {
        dq[j * kV + v] = q_lin[v]; tl[j * kV + v] = base_logits[v]; dm[j * kV + v] = base_mask[v];
    }
    double tot_acc_lin = 0.0;
    uint32_t dtok[4]{}, lemit[4]{};
    uint64_t rng2 = 0x123456789ULL;
    for (uint32_t t = 0; t < kTrials; ++t) {
        for (int j = 0; j < 4; ++j) {
            const double u = rng_u(rng2);
            dtok[j] = (u < q_lin[0]) ? 0u : (u < q_lin[0] + q_lin[1]) ? 1u : 2u;
        }
        esmc_spec_result_t lr{};
        esmc_spec_verify_step(4, kV, dtok, dq.data(), tl.data(), dm.data(), nullptr, 0.0, &rng2, lemit, &lr);
        tot_acc_lin += lr.accepted_count;
    }
    const double tps_lin = tot_acc_lin / double(kTrials);

    if (viol != 0 || bad_fp != 0 || tvd_tree >= 0.015 || !(tps_tree > tps_lin)) {
        std::fprintf(stderr, "FAIL: TreeSpec tvd=%.5f tree_tps=%.2f lin_tps=%.2f viol=%u bad_fp=%u\n",
                     tvd_tree, tps_tree, tps_lin, viol, bad_fp);
        return 4;
    }
    std::printf("  TreeSpec(M=31, d=3): attn_err<=1e-5 TVD=%.5f acc/step=%.2f (vs lin_K4=%.2f) viol=%u nan=%u\n",
                tvd_tree, tps_tree, tps_lin, viol, bad_fp);
    return 0;
}
