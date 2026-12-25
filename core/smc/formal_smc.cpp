#include "exact_smc_formal_smc.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <vector>

namespace {

inline uint64_t xorshift64(uint64_t& s) {
    if (s == 0) s = 0x9E3779B97F4A7C15ULL;
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

inline double rand01(uint64_t& s) {
    return double(xorshift64(s) >> 11) * (1.0 / 9007199254740992.0);
}

inline uint32_t sample_cat(const double* probs, uint32_t n, uint64_t& rng) {
    const double u = rand01(rng);
    double acc = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        acc += probs[i];
        if (u <= acc) return i;
    }
    return n - 1u;
}

}

extern "C" esmc_status_t esmc_bfs_min_steps_to_accept(
    uint32_t num_states, const esmc_automaton_edge_t* edges, size_t num_edges,
    const uint32_t* accept_states, size_t num_accept, uint32_t* out_min_steps) {
    if (num_states == 0 || !out_min_steps || (num_edges > 0 && !edges) ||
        (num_accept > 0 && !accept_states)) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::vector<std::vector<uint32_t>> rev(num_states);
    for (size_t i = 0; i < num_edges; ++i) {
        if (edges[i].from_state >= num_states || edges[i].to_state >= num_states) {
            return ESMC_ERR_INVALID_ARG;
        }
        rev[edges[i].to_state].push_back(edges[i].from_state);
    }
    std::fill(out_min_steps, out_min_steps + num_states, ESMC_BFS_INF);
    std::queue<uint32_t> q;
    for (size_t i = 0; i < num_accept; ++i) {
        const uint32_t a = accept_states[i];
        if (a >= num_states) return ESMC_ERR_INVALID_ARG;
        if (out_min_steps[a] == ESMC_BFS_INF) {
            out_min_steps[a] = 0u;
            q.push(a);
        }
    }
    while (!q.empty()) {
        const uint32_t u = q.front(); q.pop();
        for (uint32_t prev : rev[u]) {
            if (out_min_steps[prev] == ESMC_BFS_INF) {
                out_min_steps[prev] = out_min_steps[u] + 1u;
                q.push(prev);
            }
        }
    }
    return ESMC_OK;
}

extern "C" int esmc_bfs_transition_live(
    const uint32_t* min_steps, uint32_t num_states, uint32_t next_state, uint32_t remaining_budget) {
    if (!min_steps || next_state >= num_states) return 0;
    const uint32_t d = min_steps[next_state];
    return (d != ESMC_BFS_INF && d <= remaining_budget) ? 1 : 0;
}

extern "C" esmc_status_t esmc_residual_systematic_resample(
    const double* norm_weights, uint32_t n, uint64_t* rng_state,
    uint32_t* out_ancestors, uint32_t* inout_roots, double* out_unique_ratio) {
    if (!norm_weights || !rng_state || !out_ancestors || n == 0) return ESMC_ERR_INVALID_ARG;
    std::vector<double> residual(n, 0.0);
    uint32_t filled = 0u;
    double rem_sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double nw = std::max(0.0, norm_weights[i]) * double(n);
        const uint32_t copies = uint32_t(std::floor(nw));
        for (uint32_t c = 0; c < copies && filled < n; ++c) out_ancestors[filled++] = i;
        residual[i] = nw - double(copies);
        rem_sum += residual[i];
    }
    const uint32_t rem_n = n - filled;
    if (rem_n > 0u) {
        if (rem_sum <= 0.0) {
            for (uint32_t k = 0; k < rem_n; ++k) out_ancestors[filled++] = k % n;
        } else {
            const double u0 = rand01(*rng_state);
            const double inv = 1.0 / rem_sum;
            double cdf = residual[0] * inv;
            uint32_t j = 0u;
            for (uint32_t k = 0; k < rem_n; ++k) {
                const double target = (u0 + double(k)) / double(rem_n);
                while (cdf < target && j + 1u < n) {
                    ++j;
                    cdf += residual[j] * inv;
                }
                out_ancestors[filled++] = j;
            }
        }
    }
    if (inout_roots) {
        std::vector<uint32_t> new_roots(n);
        std::vector<uint8_t> seen(n, 0u);
        uint32_t uniq = 0u;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t r = inout_roots[out_ancestors[i]];
            new_roots[i] = r;
            if (r < n && !seen[r]) { seen[r] = 1u; ++uniq; }
        }
        std::copy(new_roots.begin(), new_roots.end(), inout_roots);
        if (out_unique_ratio) *out_unique_ratio = double(uniq) / double(n);
    } else if (out_unique_ratio) {
        std::vector<uint8_t> seen(n, 0u);
        uint32_t uniq = 0u;
        for (uint32_t i = 0; i < n; ++i) {
            if (!seen[out_ancestors[i]]) { seen[out_ancestors[i]] = 1u; ++uniq; }
        }
        *out_unique_ratio = double(uniq) / double(n);
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_formal_smc_run_graph(
    uint32_t num_states, uint32_t start_state, const uint32_t* accept_states, size_t num_accept,
    uint32_t vocab_size, const float* step_logits, const uint32_t* trans_next,
    uint32_t horizon, uint32_t n_p, uint64_t seed, esmc_formal_smc_result_t* out_res) {
    if (num_states == 0 || start_state >= num_states || vocab_size == 0 ||
        !step_logits || !trans_next || !out_res || horizon == 0 || n_p == 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::vector<esmc_automaton_edge_t> edges;
    for (uint32_t s = 0; s < num_states; ++s) {
        for (uint32_t tok = 0; tok < vocab_size; ++tok) {
            const uint32_t nxt = trans_next[size_t(s) * vocab_size + tok];
            if (nxt < num_states) edges.push_back({s, nxt, tok});
        }
    }
    std::vector<uint32_t> min_steps(num_states, ESMC_BFS_INF);
    const esmc_status_t rc = esmc_bfs_min_steps_to_accept(
        num_states, edges.data(), edges.size(), accept_states, num_accept, min_steps.data());
    if (rc != ESMC_OK) return rc;

    std::vector<uint32_t> states(n_p, start_state), roots(n_p), next_states(n_p), anc(n_p);
    for (uint32_t i = 0; i < n_p; ++i) roots[i] = i;
    std::vector<double> logw(n_p, 0.0), w(n_p, 0.0), probs(vocab_size, 0.0);
    double log_z_hat = 0.0, ess_min = double(n_p), uniq_ratio = 1.0;
    uint32_t pruned = 0u;
    uint64_t rng = seed;

    for (uint32_t t = 0; t < horizon; ++t) {
        const uint32_t rem = horizon - t - 1u;
        const float* lg = step_logits + size_t(t) * vocab_size;
        double mx_full = -std::numeric_limits<double>::infinity();
        for (uint32_t v = 0; v < vocab_size; ++v) mx_full = std::max(mx_full, double(lg[v]));
        double z_full = 0.0;
        for (uint32_t v = 0; v < vocab_size; ++v) z_full += std::exp(double(lg[v]) - mx_full);
        const double logz_full = mx_full + std::log(z_full);

        double max_lw = -std::numeric_limits<double>::infinity();
        for (uint32_t i = 0; i < n_p; ++i) {
            const uint32_t s = states[i];
            double mx_a = -std::numeric_limits<double>::infinity();
            for (uint32_t v = 0; v < vocab_size; ++v) {
                const uint32_t nxt = trans_next[size_t(s) * vocab_size + v];
                if (esmc_bfs_transition_live(min_steps.data(), num_states, nxt, rem)) {
                    mx_a = std::max(mx_a, double(lg[v]));
                } else if (i == 0 && nxt < num_states) {
                    ++pruned;
                }
            }
            if (!std::isfinite(mx_a)) {
                logw[i] = -std::numeric_limits<double>::infinity();
                continue;
            }
            double za = 0.0;
            for (uint32_t v = 0; v < vocab_size; ++v) {
                const uint32_t nxt = trans_next[size_t(s) * vocab_size + v];
                if (esmc_bfs_transition_live(min_steps.data(), num_states, nxt, rem)) {
                    probs[v] = std::exp(double(lg[v]) - mx_a);
                    za += probs[v];
                } else {
                    probs[v] = 0.0;
                }
            }
            for (uint32_t v = 0; v < vocab_size; ++v) probs[v] /= za;
            const uint32_t tok = sample_cat(probs.data(), vocab_size, rng);
            next_states[i] = trans_next[size_t(s) * vocab_size + tok];
            logw[i] = (mx_a + std::log(za)) - logz_full;
            max_lw = std::max(max_lw, logw[i]);
        }
        if (!std::isfinite(max_lw)) {
            out_res->log_z_hat = -std::numeric_limits<double>::infinity();
            out_res->z_hat = 0.0;
            out_res->unique_ancestor_ratio = 0.0;
            out_res->ess_min = 0.0;
            out_res->dead_ends_pruned = pruned;
            return ESMC_OK;
        }
        double sum_w = 0.0, sum_w2 = 0.0;
        for (uint32_t i = 0; i < n_p; ++i) {
            w[i] = std::isfinite(logw[i]) ? std::exp(logw[i] - max_lw) : 0.0;
            sum_w += w[i];
        }
        log_z_hat += max_lw + std::log(sum_w / double(n_p));
        for (uint32_t i = 0; i < n_p; ++i) { w[i] /= sum_w; sum_w2 += w[i] * w[i]; }
        ess_min = std::min(ess_min, (sum_w2 > 0.0) ? (1.0 / sum_w2) : 0.0);
        esmc_residual_systematic_resample(w.data(), n_p, &rng, anc.data(), roots.data(), &uniq_ratio);
        for (uint32_t i = 0; i < n_p; ++i) states[i] = next_states[anc[i]];
    }
    out_res->log_z_hat = log_z_hat;
    out_res->z_hat = std::exp(log_z_hat);
    out_res->unique_ancestor_ratio = uniq_ratio;
    out_res->ess_min = ess_min;
    out_res->dead_ends_pruned = pruned;
    return ESMC_OK;
}
