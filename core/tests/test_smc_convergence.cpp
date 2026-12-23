#include "exact_smc_engine.h"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

inline double splitmix_u01(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

// Analytical finite-horizon constrained Markov LM (T=2):
// P(x0=0) = 0.8, P(x0=1) = 0.2
// P(x1=0 | x0=0) = 0.05 (valid), P(x1=1 | x0=0) = 0.95 (dead-end invalid)
// P(x1=0 | x0=1) = 0.90 (valid), P(x1=1 | x0=1) = 0.10 (dead-end invalid)
// True posterior: P*(x0=0 | valid) = (0.8*0.05) / (0.8*0.05 + 0.2*0.90) = 2/11.
// Local logit masking: P_local(x0=0) = 0.8.
constexpr double kP0 = 0.8;
constexpr double kP1Given0 = 0.05;
constexpr double kP1Given1 = 0.90;
constexpr double kTruePost0 = (kP0 * kP1Given0) / (kP0 * kP1Given0 + (1.0 - kP0) * kP1Given1);

double run_exact_smc_trial(uint32_t n_particles, uint64_t seed) {
    esmc_smc_state_t* st = nullptr;
    if (esmc_smc_create(n_particles, 0.5, seed, &st) != ESMC_OK) {
        return -1.0;
    }

    uint64_t rng = seed ^ 0xA5A55A5A12345678ULL;
    std::vector<uint8_t> x0(n_particles, 0);
    std::vector<double> log_z0(n_particles, 0.0);
    std::vector<double> log_z1(n_particles, 0.0);
    std::vector<uint32_t> ancestors(n_particles, 0);
    std::vector<uint8_t> x0_next(n_particles, 0);
    std::vector<double> weights(n_particles, 0.0);

    for (uint32_t i = 0; i < n_particles; ++i) {
        x0[i] = (splitmix_u01(rng) < kP0) ? 0 : 1;
        log_z0[i] = 0.0;
    }
    double ess = 0.0;
    if (esmc_smc_update_weights(st, log_z0.data(), n_particles, &ess) != ESMC_OK) {
        esmc_smc_destroy(st);
        return -1.0;
    }

    for (uint32_t i = 0; i < n_particles; ++i) {
        log_z1[i] = std::log(x0[i] == 0 ? kP1Given0 : kP1Given1);
    }
    if (esmc_smc_update_weights(st, log_z1.data(), n_particles, &ess) != ESMC_OK) {
        esmc_smc_destroy(st);
        return -1.0;
    }

    uint8_t did_resample = 0;
    if (esmc_smc_maybe_resample(st, &did_resample, ancestors.data()) != ESMC_OK) {
        esmc_smc_destroy(st);
        return -1.0;
    }
    if (did_resample != 0) {
        for (uint32_t i = 0; i < n_particles; ++i) {
            x0_next[i] = x0[ancestors[i]];
        }
        x0.swap(x0_next);
    }
    if (esmc_smc_get_norm_weights(st, weights.data(), n_particles) != ESMC_OK) {
        esmc_smc_destroy(st);
        return -1.0;
    }

    double p_hat0 = 0.0;
    for (uint32_t i = 0; i < n_particles; ++i) {
        if (x0[i] == 0) {
            p_hat0 += weights[i];
        }
    }
    esmc_smc_destroy(st);
    return std::fabs(p_hat0 - kTruePost0);
}

int test_softmax_parity() {
    const float logits[] = {1.2f, -3.4f, 5.1f, 0.7f, -0.2f, 2.9f, 4.0f, -1.5f, 3.3f};
    const uint8_t mask[] = {1, 0, 1, 1, 0, 1, 0, 1, 1};
    const size_t v = sizeof(logits) / sizeof(logits[0]);

    std::vector<float> p_scalar(v, 0.0f);
    std::vector<float> p_simd(v, 0.0f);
    double lz_scalar = 0.0;
    double lz_simd = 0.0;

    if (esmc_log_softmax_valid_scalar(logits, mask, v, p_scalar.data(), &lz_scalar) != ESMC_OK ||
        esmc_log_softmax_valid(logits, mask, v, p_simd.data(), &lz_simd) != ESMC_OK) {
        std::fprintf(stderr, "FAIL: log_softmax_valid returned error\n");
        return 1;
    }

    double max_err = std::fabs(lz_scalar - lz_simd);
    for (size_t i = 0; i < v; ++i) {
        const double err = std::fabs(static_cast<double>(p_scalar[i]) - static_cast<double>(p_simd[i]));
        if (err > max_err) {
            max_err = err;
        }
    }
    if (max_err > 1e-5) {
        std::fprintf(stderr, "FAIL: softmax SIMD/scalar max_err=%g > 1e-5\n", max_err);
        return 1;
    }

    const uint8_t all_zero[9] = {0};
    double lz_dead = 0.0;
    if (esmc_log_softmax_valid(logits, all_zero, v, p_simd.data(), &lz_dead) != ESMC_OK) {
        std::fprintf(stderr, "FAIL: all-invalid mask returned error\n");
        return 1;
    }
    if (!std::isinf(lz_dead) || lz_dead > 0.0) {
        std::fprintf(stderr, "FAIL: expected -inf log_z for dead-end mask, got %g\n", lz_dead);
        return 1;
    }
    for (float p : p_simd) {
        if (std::isnan(p) || p != 0.0f) {
            std::fprintf(stderr, "FAIL: expected 0 prob for dead-end mask\n");
            return 1;
        }
    }
    return 0;
}

int test_dead_end_stability() {
    constexpr uint32_t kN = 32;
    esmc_smc_state_t* st = nullptr;
    if (esmc_smc_create(kN, 0.5, 42ULL, &st) != ESMC_OK) {
        return 1;
    }

    uint64_t rng = 999ULL;
    std::vector<double> step_lz(kN, -INFINITY);
    std::vector<double> weights(kN, 0.0);
    std::vector<uint32_t> ancestors(kN, 0);

    for (int traj = 0; traj < 1000; ++traj) {
        if (esmc_smc_reset(st, static_cast<uint64_t>(traj + 1)) != ESMC_OK) {
            esmc_smc_destroy(st);
            return 1;
        }
        const uint32_t survivor = static_cast<uint32_t>(splitmix_u01(rng) * kN) % kN;
        for (uint32_t i = 0; i < kN; ++i) {
            step_lz[i] = (i == survivor) ? -2.5 : -INFINITY;
        }
        double ess = 0.0;
        if (esmc_smc_update_weights(st, step_lz.data(), kN, &ess) != ESMC_OK) {
            esmc_smc_destroy(st);
            return 1;
        }
        if (!std::isfinite(ess) || ess < 0.99 || ess > 1.01) {
            std::fprintf(stderr, "FAIL: unexpected ESS=%g for single survivor\n", ess);
            esmc_smc_destroy(st);
            return 1;
        }
        uint8_t did_resample = 0;
        if (esmc_smc_maybe_resample(st, &did_resample, ancestors.data()) != ESMC_OK ||
            did_resample != 1) {
            esmc_smc_destroy(st);
            return 1;
        }
        for (uint32_t i = 0; i < kN; ++i) {
            if (ancestors[i] != survivor) {
                std::fprintf(stderr, "FAIL: dead particle selected as ancestor\n");
                esmc_smc_destroy(st);
                return 1;
            }
        }
        if (esmc_smc_get_norm_weights(st, weights.data(), kN) != ESMC_OK) {
            esmc_smc_destroy(st);
            return 1;
        }
        for (double w : weights) {
            if (!std::isfinite(w) || w < 0.0) {
                std::fprintf(stderr, "FAIL: non-finite weight after resampling\n");
                esmc_smc_destroy(st);
                return 1;
            }
        }
    }

    std::fill(step_lz.begin(), step_lz.end(), -INFINITY);
    double ess = 0.0;
    if (esmc_smc_update_weights(st, step_lz.data(), kN, &ess) != ESMC_ERR_NUMERICAL) {
        std::fprintf(stderr, "FAIL: all-dead particles should return ESMC_ERR_NUMERICAL\n");
        esmc_smc_destroy(st);
        return 1;
    }
    esmc_smc_destroy(st);
    return 0;
}

}

int test_smc_convergence() {
    if (test_softmax_parity() != 0 || test_dead_end_stability() != 0) {
        return 1;
    }

    const double tvd_local = std::fabs(kP0 - kTruePost0);
    if (!(tvd_local > 0.15)) {
        std::fprintf(stderr, "FAIL: expected tvd_local > 0.15, got %g\n", tvd_local);
        return 1;
    }

    const uint32_t ns[4] = {16, 64, 256, 1024};
    double tvds[4] = {0.0, 0.0, 0.0, 0.0};
    constexpr int kTrials = 128;

    for (int k = 0; k < 4; ++k) {
        double sum = 0.0;
        for (int t = 0; t < kTrials; ++t) {
            const double val = run_exact_smc_trial(
                ns[k], 0xCAFEBABEULL + static_cast<uint64_t>(k * 10000 + t));
            if (val < 0.0 || !std::isfinite(val)) {
                std::fprintf(stderr, "FAIL: invalid trial result at N=%u\n", ns[k]);
                return 1;
            }
            sum += val;
        }
        tvds[k] = sum / static_cast<double>(kTrials);
    }

    std::printf("  SMC TVD: local=%.4f N16=%.4f N64=%.4f N256=%.4f N1024=%.4f\n",
                tvd_local, tvds[0], tvds[1], tvds[2], tvds[3]);

    if (!(tvds[0] > tvds[1] && tvds[1] > tvds[2] && tvds[2] > tvds[3])) {
        std::fprintf(stderr, "FAIL: TVD did not decay monotonically\n");
        return 1;
    }
    if (!(tvds[3] < 0.03)) {
        std::fprintf(stderr, "FAIL: expected TVD(1024) < 0.03, got %.4f\n", tvds[3]);
        return 1;
    }
    return 0;
}
