#include "exact_smc_adaptive.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {

inline double rng_u01(uint64_t* s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return double(z >> 11) * (1.0 / 9007199254740992.0);
}

inline double log_sum_exp(const double* lw, uint32_t n, double* out_max) {
    double m = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < n; ++i) {
        if (std::isfinite(lw[i])) m = std::max(m, lw[i]);
    }
    if (!std::isfinite(m)) {
        if (out_max) *out_max = m;
        return -std::numeric_limits<double>::infinity();
    }
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        if (std::isfinite(lw[i])) s += std::exp(lw[i] - m);
    }
    if (out_max) *out_max = m;
    return m + std::log(std::max(s, 1e-300));
}

}

struct esmc_adaptive_smc_t {
    esmc_adaptive_cfg_t cfg{};
    esmc_adaptive_stats_t st{};
    double m2 = 0.0;
    uint64_t rng = 1ULL;
};

extern "C" esmc_status_t esmc_adaptive_create(
    const esmc_adaptive_cfg_t* cfg, uint32_t initial_n, uint64_t seed,
    esmc_adaptive_smc_t** out_smc) {
    if (!cfg || !out_smc || cfg->n_min == 0 || cfg->n_max < cfg->n_min) return ESMC_ERR_INVALID_ARG;
    auto* smc = new esmc_adaptive_smc_t();
    smc->cfg = *cfg;
    smc->rng = seed ? seed : 0xCAFEBABEULL;
    smc->st.n_active = std::clamp(initial_n, cfg->n_min, cfg->n_max);
    *out_smc = smc;
    return ESMC_OK;
}

extern "C" void esmc_adaptive_destroy(esmc_adaptive_smc_t* smc) { delete smc; }

extern "C" esmc_status_t esmc_adaptive_get_stats(
    const esmc_adaptive_smc_t* smc, esmc_adaptive_stats_t* out_stats) {
    if (!smc || !out_stats) return ESMC_ERR_INVALID_ARG;
    *out_stats = smc->st;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_adaptive_update_and_scale(
    esmc_adaptive_smc_t* smc, double step_log_z, double* log_weights,
    uint32_t* particle_states, esmc_kv_pool_t* kv_pool, uint32_t* seq_ids,
    esmc_adaptive_stats_t* out_stats) {
    if (!smc || !log_weights) return ESMC_ERR_INVALID_ARG;
    const uint32_t n = smc->st.n_active;
    if (n == 0) return ESMC_ERR_INVALID_ARG;

    smc->st.step_count += 1u;
    smc->st.total_particle_steps += n;
    const double lz = std::isfinite(step_log_z) ? step_log_z : -1e6;
    smc->st.z_t = std::exp(std::clamp(lz, -50.0, 50.0));

    // Welford online variance estimator on incremental log Z_t.
    const double k = double(smc->st.step_count);
    const double delta = lz - smc->st.log_z_mean;
    smc->st.log_z_mean += delta / k;
    const double delta2 = lz - smc->st.log_z_mean;
    smc->m2 += delta * delta2;
    smc->st.log_z_var = (smc->st.step_count > 1u) ? (smc->m2 / (k - 1.0)) : 0.0;

    double lse = log_sum_exp(log_weights, n, nullptr);
    double sum_w2 = 0.0;
    std::vector<double> norm_w(n, 0.0);
    if (std::isfinite(lse)) {
        for (uint32_t i = 0; i < n; ++i) {
            if (std::isfinite(log_weights[i])) {
                const double wi = std::exp(log_weights[i] - lse);
                norm_w[i] = wi;
                sum_w2 += wi * wi;
            }
        }
    }
    const double ess = (sum_w2 > 0.0) ? (1.0 / sum_w2) : 0.0;
    smc->st.ess = ess;
    smc->st.ess_ratio = ess / double(n);
    smc->st.total_log_weight_sum = lse;

    const bool need_expand = (smc->st.ess_ratio < smc->cfg.tau_expand) || (smc->st.z_t < smc->cfg.z_thresh);
    const bool can_contract = (smc->st.ess_ratio >= smc->cfg.tau_contract) && (smc->st.z_t >= smc->cfg.z_contract);

    if (need_expand && n < smc->cfg.n_max) {
        const uint32_t add_n = std::min(n, smc->cfg.n_max - n);
        constexpr double kLog2 = 0.6931471805599453094;
        for (uint32_t i = 0; i < add_n; ++i) {
            const uint32_t dst = n + i;
            if (kv_pool && seq_ids) {
                uint32_t child = 0;
                const esmc_status_t rc = esmc_kv_fork_sequence(kv_pool, seq_ids[i], &child);
                if (rc != ESMC_OK) return rc;
                seq_ids[dst] = child;
            }
            if (particle_states) particle_states[dst] = particle_states[i];
            // Exact weight conservation: exp(lw - log2) + exp(lw - log2) == exp(lw).
            log_weights[i] -= kLog2;
            log_weights[dst] = log_weights[i];
        }
        smc->st.n_active = n + add_n;
        smc->st.expansions += 1u;
    } else if (can_contract && n > smc->cfg.n_min && std::isfinite(lse)) {
        const uint32_t n_new = std::max(smc->cfg.n_min, n / 2u);
        std::vector<uint32_t> anc(n_new, 0u);
        std::vector<uint32_t> new_states(n_new, 0u);
        std::vector<uint32_t> new_sids(n_new, 0u);
        const double u0 = rng_u01(&smc->rng);
        double cdf = norm_w[0];
        uint32_t idx = 0;
        for (uint32_t j = 0; j < n_new; ++j) {
            const double target = (double(j) + u0) / double(n_new);
            while (idx + 1u < n && cdf < target) cdf += norm_w[++idx];
            anc[j] = idx;
            if (particle_states) new_states[j] = particle_states[idx];
        }
        if (kv_pool && seq_ids) {
            for (uint32_t j = 0; j < n_new; ++j) {
                uint32_t child = 0;
                const esmc_status_t rc = esmc_kv_fork_sequence(kv_pool, seq_ids[anc[j]], &child);
                if (rc != ESMC_OK) return rc;
                new_sids[j] = child;
            }
            for (uint32_t i = 0; i < n; ++i) esmc_kv_release_sequence(kv_pool, seq_ids[i]);
            for (uint32_t j = 0; j < n_new; ++j) seq_ids[j] = new_sids[j];
        }
        if (particle_states) {
            for (uint32_t j = 0; j < n_new; ++j) particle_states[j] = new_states[j];
        }
        const double w_each = lse - std::log(double(n_new));
        for (uint32_t j = 0; j < n_new; ++j) log_weights[j] = w_each;
        smc->st.n_active = n_new;
        smc->st.contractions += 1u;
    }

    if (out_stats) *out_stats = smc->st;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_adaptive_eval_mixed_chain(
    uint64_t seed, uint32_t n_trials, double* out_tvd, double* out_savings_pct, uint32_t* out_violations) {
    if (!out_tvd || !out_savings_pct || !out_violations || n_trials == 0) return ESMC_ERR_INVALID_ARG;
    // Mixed-difficulty constrained chain: 75% easy steps (Z_t=1.0, low variance)
    // and 25% hard trap steps (token 0 leads to dead-end; exact valid distribution over {1,2}).
    const double target_hard[3] = {0.0, 0.62, 0.38};
    std::array<double, 3> hist{};
    double total_w = 0.0;
    uint64_t total_steps_adapt = 0, total_steps_fixed = 0;
    uint32_t violations = 0;
    uint64_t rng = seed ? seed : 0x13579BDFULL;
    const esmc_adaptive_cfg_t cfg{2u, 64u, 0.55, 0.50, 0.85, 0.85};

    for (uint32_t tr = 0; tr < n_trials; ++tr) {
        esmc_adaptive_smc_t* smc = nullptr;
        esmc_adaptive_create(&cfg, 8u, rng ^ (uint64_t(tr) * 0x9E37ULL), &smc);
        std::vector<double> lw(cfg.n_max, 0.0);
        std::vector<uint32_t> states(cfg.n_max, 0u);
        esmc_adaptive_stats_t st{};
        esmc_adaptive_get_stats(smc, &st);
        for (uint32_t i = 0; i < st.n_active; ++i) lw[i] = -std::log(double(st.n_active));

        for (uint32_t step = 0; step < 8u; ++step) {
            const bool is_hard = ((step % 4u) == 3u); // 25% hard trap, 75% easy deterministic
            double step_lz = 0.0;
            if (!is_hard) {
                for (uint32_t i = 0; i < st.n_active; ++i) states[i] = 1u;
                step_lz = 0.0;
            } else {
                // Hard trap: proposal picks 0 (trap, prob 0.60), 1 (0.248), 2 (0.152).
                // Dead-end pruning assigns -inf weight to trap 0 (Z_t = 0.40), reweighting {1, 2} exactly.
                for (uint32_t i = 0; i < st.n_active; ++i) {
                    const double u = rng_u01(&rng);
                    if (u < 0.60) {
                        states[i] = 0u;
                        lw[i] = -std::numeric_limits<double>::infinity();
                    } else {
                        states[i] = (u < 0.60 + 0.248) ? 1u : 2u;
                    }
                }
                step_lz = std::log(0.40);
            }
            esmc_adaptive_update_and_scale(smc, step_lz, lw.data(), states.data(), nullptr, nullptr, &st);
            if (is_hard) {
                for (uint32_t i = 0; i < st.n_active; ++i) {
                    if (!std::isfinite(lw[i])) continue;
                    const double w = std::exp(lw[i]);
                    if (states[i] == 0u) ++violations;
                    hist[states[i]] += w;
                    total_w += w;
                }
                for (uint32_t i = 0; i < st.n_active; ++i) lw[i] = -std::log(double(st.n_active));
            }
        }
        total_steps_adapt += st.total_particle_steps;
        total_steps_fixed += uint64_t(8u) * uint64_t(cfg.n_max);
        esmc_adaptive_destroy(smc);
    }
    double tvd = 0.0;
    if (total_w > 0.0) {
        for (int k = 0; k < 3; ++k) tvd += std::fabs(hist[k] / total_w - target_hard[k]);
        tvd *= 0.5;
    } else {
        tvd = 1.0;
    }
    *out_tvd = tvd;
    *out_savings_pct = 100.0 * (1.0 - double(total_steps_adapt) / double(total_steps_fixed));
    *out_violations = violations;
    return ESMC_OK;
}
