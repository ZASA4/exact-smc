#include "exact_smc_engine.h"

#include <algorithm>
#include <cmath>
#include <new>
#include <vector>

struct esmc_smc_state_t {
    uint32_t n_particles = 0;
    double ess_tau = 0.5;
    double ess = 0.0;
    uint64_t rng_state = 0;
    std::vector<double> log_weights;
    std::vector<double> norm_weights;
    std::vector<uint32_t> ancestors;
};

namespace {

inline double splitmix64_uniform(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

esmc_status_t recompute_normalized_weights(esmc_smc_state_t* state) {
    const uint32_t n = state->n_particles;
    double max_lw = -INFINITY;
    for (uint32_t i = 0; i < n; ++i) {
        const double lw = state->log_weights[i];
        if (std::isnan(lw)) {
            return ESMC_ERR_NUMERICAL;
        }
        if (lw > max_lw) {
            max_lw = lw;
        }
    }
    if (!std::isfinite(max_lw)) {
        std::fill(state->norm_weights.begin(), state->norm_weights.end(), 0.0);
        state->ess = 0.0;
        return ESMC_ERR_NUMERICAL;
    }

    double sum_w = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double lw = state->log_weights[i];
        if (std::isfinite(lw)) {
            const double w = std::exp(lw - max_lw);
            state->norm_weights[i] = w;
            sum_w += w;
        } else {
            state->norm_weights[i] = 0.0;
        }
    }
    if (!(sum_w > 0.0) || !std::isfinite(sum_w)) {
        state->ess = 0.0;
        return ESMC_ERR_NUMERICAL;
    }

    double sum_sq = 0.0;
    const double inv = 1.0 / sum_w;
    for (uint32_t i = 0; i < n; ++i) {
        const double wn = state->norm_weights[i] * inv;
        state->norm_weights[i] = wn;
        sum_sq += wn * wn;
    }
    state->ess = (sum_sq > 0.0) ? (1.0 / sum_sq) : 0.0;
    return ESMC_OK;
}

}

extern "C" esmc_status_t esmc_smc_create(
    uint32_t n_particles,
    double ess_tau,
    uint64_t seed,
    esmc_smc_state_t** out_state) {
    if (out_state == nullptr || n_particles == 0 ||
        !std::isfinite(ess_tau) || ess_tau <= 0.0 || ess_tau > 1.0) {
        return ESMC_ERR_INVALID_ARG;
    }

    auto* st = new (std::nothrow) esmc_smc_state_t();
    if (st == nullptr) {
        return ESMC_ERR_OUT_OF_MEMORY;
    }
    try {
        st->n_particles = n_particles;
        st->ess_tau = ess_tau;
        st->ess = static_cast<double>(n_particles);
        st->rng_state = seed;
        st->log_weights.assign(n_particles, 0.0);
        st->norm_weights.assign(n_particles, 1.0 / static_cast<double>(n_particles));
        st->ancestors.resize(n_particles);
        for (uint32_t i = 0; i < n_particles; ++i) {
            st->ancestors[i] = i;
        }
    } catch (...) {
        delete st;
        return ESMC_ERR_OUT_OF_MEMORY;
    }
    *out_state = st;
    return ESMC_OK;
}

extern "C" void esmc_smc_destroy(esmc_smc_state_t* state) {
    delete state;
}

extern "C" esmc_status_t esmc_smc_reset(esmc_smc_state_t* state, uint64_t seed) {
    if (state == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    state->rng_state = seed;
    std::fill(state->log_weights.begin(), state->log_weights.end(), 0.0);
    const double u = 1.0 / static_cast<double>(state->n_particles);
    std::fill(state->norm_weights.begin(), state->norm_weights.end(), u);
    state->ess = static_cast<double>(state->n_particles);
    for (uint32_t i = 0; i < state->n_particles; ++i) {
        state->ancestors[i] = i;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_smc_update_weights(
    esmc_smc_state_t* state,
    const double* step_log_z,
    uint32_t n_particles,
    double* out_ess) {
    if (state == nullptr || step_log_z == nullptr || n_particles != state->n_particles) {
        return ESMC_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0; i < n_particles; ++i) {
        const double inc = step_log_z[i];
        if (std::isnan(inc) || (std::isinf(inc) && inc > 0.0)) {
            return ESMC_ERR_NUMERICAL;
        }
        if (std::isfinite(state->log_weights[i]) && std::isfinite(inc)) {
            state->log_weights[i] += inc;
        } else {
            state->log_weights[i] = -INFINITY;
        }
    }
    const esmc_status_t rc = recompute_normalized_weights(state);
    if (out_ess != nullptr) {
        *out_ess = state->ess;
    }
    return rc;
}

extern "C" esmc_status_t esmc_smc_maybe_resample(
    esmc_smc_state_t* state,
    uint8_t* out_did_resample,
    uint32_t* out_ancestors) {
    if (state == nullptr || out_did_resample == nullptr || out_ancestors == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    const uint32_t n = state->n_particles;
    if (state->ess >= state->ess_tau * static_cast<double>(n)) {
        for (uint32_t i = 0; i < n; ++i) {
            state->ancestors[i] = i;
            out_ancestors[i] = i;
        }
        *out_did_resample = 0;
        return ESMC_OK;
    }

    if (!(state->ess > 0.0)) {
        return ESMC_ERR_NUMERICAL;
    }

    const double u0 = splitmix64_uniform(state->rng_state) / static_cast<double>(n);
    const double step = 1.0 / static_cast<double>(n);
    double cdf = state->norm_weights[0];
    uint32_t idx = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const double u = u0 + static_cast<double>(i) * step;
        while (u > cdf && idx + 1 < n) {
            ++idx;
            cdf += state->norm_weights[idx];
        }
        state->ancestors[i] = idx;
        out_ancestors[i] = idx;
    }

    std::fill(state->log_weights.begin(), state->log_weights.end(), 0.0);
    std::fill(state->norm_weights.begin(), state->norm_weights.end(), step);
    state->ess = static_cast<double>(n);
    *out_did_resample = 1;
    return ESMC_OK;
}

extern "C" double esmc_smc_get_ess(const esmc_smc_state_t* state) {
    return state == nullptr ? 0.0 : state->ess;
}

extern "C" esmc_status_t esmc_smc_get_norm_weights(
    const esmc_smc_state_t* state,
    double* out_weights,
    uint32_t n_particles) {
    if (state == nullptr || out_weights == nullptr || n_particles != state->n_particles) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::copy(state->norm_weights.begin(), state->norm_weights.end(), out_weights);
    return ESMC_OK;
}
