#include "exact_smc_twist.h"

#include <algorithm>
#include <cmath>
#include <new>
#include <vector>

struct esmc_twisted_smc_t {
    uint32_t n_particles = 0;
    double tau_min = 0.35;
    double tau_max = 0.75;
    double tau_eff = 0.5;
    double ess = 0.0;
    uint64_t rng_state = 0;
    std::vector<double> log_weights;
    std::vector<double> prev_log_psi;
    std::vector<double> norm_weights;
    std::vector<double> scratch_psi;
    std::vector<uint32_t> ancestors;
};

namespace {

inline double splitmix64_u01(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

esmc_status_t recompute_weights_and_tau(esmc_twisted_smc_t* st) {
    const uint32_t n = st->n_particles;
    double max_lw = -INFINITY;
    uint32_t alive = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const double lw = st->log_weights[i];
        if (std::isnan(lw) || (std::isinf(lw) && lw > 0.0)) return ESMC_ERR_NUMERICAL;
        if (std::isfinite(lw)) {
            ++alive;
            if (lw > max_lw) max_lw = lw;
        }
    }
    if (alive == 0 || !std::isfinite(max_lw)) {
        std::fill(st->norm_weights.begin(), st->norm_weights.end(), 0.0);
        st->ess = 0.0;
        st->tau_eff = st->tau_max;
        return ESMC_ERR_NUMERICAL;
    }

    double sum_w = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double lw = st->log_weights[i];
        if (std::isfinite(lw)) {
            const double w = std::exp(lw - max_lw);
            st->norm_weights[i] = w;
            sum_w += w;
        } else {
            st->norm_weights[i] = 0.0;
        }
    }
    if (!(sum_w > 0.0) || !std::isfinite(sum_w)) {
        st->ess = 0.0;
        st->tau_eff = st->tau_max;
        return ESMC_ERR_NUMERICAL;
    }

    double sum_sq = 0.0;
    const double inv = 1.0 / sum_w;
    for (uint32_t i = 0; i < n; ++i) {
        const double wn = st->norm_weights[i] * inv;
        st->norm_weights[i] = wn;
        sum_sq += wn * wn;
    }
    st->ess = (sum_sq > 0.0) ? (1.0 / sum_sq) : 0.0;

    const double dn = static_cast<double>(n);
    const double surv_ratio = static_cast<double>(alive) / dn;
    const double ess_ratio = std::clamp(st->ess / dn, 0.0, 1.0);
    const double pressure = std::clamp(1.0 - 0.5 * (surv_ratio + ess_ratio), 0.0, 1.0);
    st->tau_eff = st->tau_min + (st->tau_max - st->tau_min) * pressure;
    return ESMC_OK;
}

}

extern "C" esmc_status_t esmc_twisted_smc_create(
    uint32_t n_particles, double tau_min, double tau_max, uint64_t seed,
    esmc_twisted_smc_t** out_state) {
    if (!out_state || n_particles == 0 ||
        !std::isfinite(tau_min) || !std::isfinite(tau_max) ||
        tau_min <= 0.0 || tau_max > 1.0 || tau_min > tau_max) {
        return ESMC_ERR_INVALID_ARG;
    }
    auto* st = new (std::nothrow) esmc_twisted_smc_t();
    if (!st) return ESMC_ERR_OUT_OF_MEMORY;
    try {
        st->n_particles = n_particles;
        st->tau_min = tau_min;
        st->tau_max = tau_max;
        st->tau_eff = 0.5 * (tau_min + tau_max);
        st->ess = static_cast<double>(n_particles);
        st->rng_state = seed;
        st->log_weights.assign(n_particles, 0.0);
        st->prev_log_psi.assign(n_particles, 0.0);
        st->scratch_psi.assign(n_particles, 0.0);
        st->norm_weights.assign(n_particles, 1.0 / static_cast<double>(n_particles));
        st->ancestors.resize(n_particles);
        for (uint32_t i = 0; i < n_particles; ++i) st->ancestors[i] = i;
    } catch (...) {
        delete st;
        return ESMC_ERR_OUT_OF_MEMORY;
    }
    *out_state = st;
    return ESMC_OK;
}

extern "C" void esmc_twisted_smc_destroy(esmc_twisted_smc_t* state) { delete state; }

extern "C" esmc_status_t esmc_twisted_smc_reset(esmc_twisted_smc_t* st, uint64_t seed) {
    if (!st) return ESMC_ERR_INVALID_ARG;
    st->rng_state = seed;
    st->tau_eff = 0.5 * (st->tau_min + st->tau_max);
    st->ess = static_cast<double>(st->n_particles);
    std::fill(st->log_weights.begin(), st->log_weights.end(), 0.0);
    std::fill(st->prev_log_psi.begin(), st->prev_log_psi.end(), 0.0);
    const double u = 1.0 / static_cast<double>(st->n_particles);
    std::fill(st->norm_weights.begin(), st->norm_weights.end(), u);
    for (uint32_t i = 0; i < st->n_particles; ++i) st->ancestors[i] = i;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_twisted_smc_step(
    esmc_twisted_smc_t* st, const double* step_log_z, const double* log_psi,
    uint32_t n_particles, double* out_ess, double* out_tau_eff) {
    if (!st || !step_log_z || !log_psi || n_particles != st->n_particles) {
        return ESMC_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0; i < n_particles; ++i) {
        const double lz = step_log_z[i];
        const double lp = log_psi[i];
        if (std::isnan(lz) || (std::isinf(lz) && lz > 0.0) || !std::isfinite(lp)) {
            return ESMC_ERR_NUMERICAL;
        }
        if (std::isfinite(st->log_weights[i]) && std::isfinite(lz)) {
            st->log_weights[i] += lz + lp - st->prev_log_psi[i];
            st->prev_log_psi[i] = lp;
        } else {
            st->log_weights[i] = -INFINITY;
            st->prev_log_psi[i] = 0.0;
        }
    }
    const esmc_status_t rc = recompute_weights_and_tau(st);
    if (out_ess) *out_ess = st->ess;
    if (out_tau_eff) *out_tau_eff = st->tau_eff;
    return rc;
}

extern "C" esmc_status_t esmc_twisted_smc_maybe_resample_stratified(
    esmc_twisted_smc_t* st, uint8_t* out_did_resample, uint32_t* out_ancestors) {
    if (!st || !out_did_resample || !out_ancestors) return ESMC_ERR_INVALID_ARG;
    const uint32_t n = st->n_particles;
    if (st->ess >= st->tau_eff * static_cast<double>(n)) {
        for (uint32_t i = 0; i < n; ++i) {
            st->ancestors[i] = i;
            out_ancestors[i] = i;
        }
        *out_did_resample = 0;
        return ESMC_OK;
    }
    if (!(st->ess > 0.0)) return ESMC_ERR_NUMERICAL;

    const double inv_n = 1.0 / static_cast<double>(n);
    double cdf = st->norm_weights[0];
    uint32_t idx = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const double u = (static_cast<double>(i) + splitmix64_u01(st->rng_state)) * inv_n;
        while (u > cdf && idx + 1u < n) {
            ++idx;
            cdf += st->norm_weights[idx];
        }
        st->ancestors[i] = idx;
        out_ancestors[i] = idx;
        st->scratch_psi[i] = st->prev_log_psi[idx];
    }
    st->prev_log_psi.swap(st->scratch_psi);
    std::fill(st->log_weights.begin(), st->log_weights.end(), 0.0);
    std::fill(st->norm_weights.begin(), st->norm_weights.end(), inv_n);
    st->ess = static_cast<double>(n);
    *out_did_resample = 1;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_twisted_smc_finalize(esmc_twisted_smc_t* st) {
    if (!st) return ESMC_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < st->n_particles; ++i) {
        if (std::isfinite(st->log_weights[i])) {
            st->log_weights[i] -= st->prev_log_psi[i];
        }
        st->prev_log_psi[i] = 0.0;
    }
    return recompute_weights_and_tau(st);
}

extern "C" double esmc_twisted_smc_get_ess(const esmc_twisted_smc_t* st) {
    return st ? st->ess : 0.0;
}

extern "C" esmc_status_t esmc_twisted_smc_get_norm_weights(
    const esmc_twisted_smc_t* st, double* out_weights, uint32_t n_particles) {
    if (!st || !out_weights || n_particles != st->n_particles) return ESMC_ERR_INVALID_ARG;
    std::copy(st->norm_weights.begin(), st->norm_weights.end(), out_weights);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_twisted_smc_get_log_weights(
    const esmc_twisted_smc_t* st, double* out_lw, uint32_t n_particles) {
    if (!st || !out_lw || n_particles != st->n_particles) return ESMC_ERR_INVALID_ARG;
    std::copy(st->log_weights.begin(), st->log_weights.end(), out_lw);
    return ESMC_OK;
}
