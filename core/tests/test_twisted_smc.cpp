#include "exact_smc_engine.h"
#include "exact_smc_twist.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

constexpr double kTrapPrior = 0.85;
constexpr double kTrapSurv = 0.02;
constexpr double kGoodSurv = 0.90;
constexpr double kTruePostTrap =
    (kTrapPrior * kTrapSurv) / (kTrapPrior * kTrapSurv + (1.0 - kTrapPrior) * kGoodSurv);

double u01(uint64_t& s) {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

bool prove_telescoping(double* out_err) {
    constexpr uint32_t kN = 16;
    esmc_twisted_smc_t* st = nullptr;
    if (esmc_twisted_smc_create(kN, 0.3, 0.7, 1337ULL, &st) != ESMC_OK) return false;
    std::vector<double> expected(kN, 0.0), lz(kN), lp(kN), got(kN);
    uint64_t rng = 0xCAFEBABE1234ULL;
    for (int t = 0; t < 8; ++t) {
        for (uint32_t i = 0; i < kN; ++i) {
            lz[i] = -3.0 * u01(rng);
            lp[i] = (u01(rng) - 0.5) * 8.0;
            expected[i] += lz[i];
        }
        if (esmc_twisted_smc_step(st, lz.data(), lp.data(), kN, nullptr, nullptr) != ESMC_OK) return false;
    }
    if (esmc_twisted_smc_finalize(st) != ESMC_OK) return false;
    if (esmc_twisted_smc_get_log_weights(st, got.data(), kN) != ESMC_OK) return false;
    double merr = 0.0;
    for (uint32_t i = 0; i < kN; ++i) merr = std::max(merr, std::fabs(got[i] - expected[i]));
    *out_err = merr;
    esmc_twisted_smc_destroy(st);
    return merr <= 1e-12;
}

double bench_untwisted(uint32_t n, int trials) {
    esmc_smc_state_t* st = nullptr;
    esmc_smc_create(n, 0.5, 1ULL, &st);
    std::vector<uint8_t> x(n), xn(n);
    std::vector<double> lz(n), w(n);
    std::vector<uint32_t> anc(n);
    double sum_tvd = 0.0;
    for (int t = 0; t < trials; ++t) {
        const uint64_t seed = 0x10000ULL + static_cast<uint64_t>(n * 2000u + t);
        esmc_smc_reset(st, seed);
        uint64_t rng = seed ^ 0xA5A5A5A5A5A5ULL;
        for (uint32_t i = 0; i < n; ++i) {
            x[i] = (u01(rng) < kTrapPrior) ? 0u : 1u;
            lz[i] = std::log(x[i] == 0u ? kTrapSurv : kGoodSurv);
        }
        esmc_smc_update_weights(st, lz.data(), n, nullptr);
        uint8_t did = 0;
        esmc_smc_maybe_resample(st, &did, anc.data());
        if (did) {
            for (uint32_t i = 0; i < n; ++i) xn[i] = x[anc[i]];
            x.swap(xn);
        }
        esmc_smc_get_norm_weights(st, w.data(), n);
        double ph0 = 0.0;
        for (uint32_t i = 0; i < n; ++i) if (x[i] == 0u) ph0 += w[i];
        sum_tvd += std::fabs(ph0 - kTruePostTrap);
    }
    esmc_smc_destroy(st);
    return sum_tvd / trials;
}

double bench_twisted(uint32_t n, int trials) {
    // Lookahead potential psi_0(x0) = sqrt(p_surv(x0)) steers particles into surviving branches
    // while exact telescoping un-twisting guarantees zero asymptotic bias.
    const double psi0 = std::sqrt(kTrapSurv);
    const double psi1 = std::sqrt(kGoodSurv);
    const double z_twist = kTrapPrior * psi0 + (1.0 - kTrapPrior) * psi1;
    const double q_trap = (kTrapPrior * psi0) / z_twist;
    const double log_z_twist = std::log(z_twist);
    const double lpsi0 = std::log(psi0);
    const double lpsi1 = std::log(psi1);

    esmc_twisted_smc_t* st = nullptr;
    esmc_twisted_smc_create(n, 0.3, 0.8, 1ULL, &st);
    std::vector<uint8_t> x(n), xn(n);
    std::vector<double> lz(n), lp(n), w(n);
    std::vector<uint32_t> anc(n);
    double sum_tvd = 0.0;
    for (int t = 0; t < trials; ++t) {
        const uint64_t seed = 0x20000ULL + static_cast<uint64_t>(n * 2000u + t);
        esmc_twisted_smc_reset(st, seed);
        uint64_t rng = seed ^ 0x5A5A5A5A5A5AULL;
        // Stratified initial draw under q_twist for minimal trap variance.
        for (uint32_t i = 0; i < n; ++i) {
            const double u = (static_cast<double>(i) + u01(rng)) / static_cast<double>(n);
            x[i] = (u < q_trap) ? 0u : 1u;
            const double p_i = (x[i] == 0u) ? lpsi0 : lpsi1;
            lz[i] = log_z_twist - p_i;
            lp[i] = p_i;
        }
        esmc_twisted_smc_step(st, lz.data(), lp.data(), n, nullptr, nullptr);
        uint8_t did = 0;
        esmc_twisted_smc_maybe_resample_stratified(st, &did, anc.data());
        if (did) {
            for (uint32_t i = 0; i < n; ++i) xn[i] = x[anc[i]];
            x.swap(xn);
        }
        for (uint32_t i = 0; i < n; ++i) {
            lz[i] = std::log(x[i] == 0u ? kTrapSurv : kGoodSurv);
            lp[i] = 0.0;
        }
        esmc_twisted_smc_step(st, lz.data(), lp.data(), n, nullptr, nullptr);
        esmc_twisted_smc_finalize(st);
        esmc_twisted_smc_get_norm_weights(st, w.data(), n);
        double ph0 = 0.0;
        for (uint32_t i = 0; i < n; ++i) if (x[i] == 0u) ph0 += w[i];
        sum_tvd += std::fabs(ph0 - kTruePostTrap);
    }
    esmc_twisted_smc_destroy(st);
    return sum_tvd / trials;
}

bool prove_adversarial_stability() {
    constexpr uint32_t kN = 16;
    esmc_twisted_smc_t* st = nullptr;
    if (esmc_twisted_smc_create(kN, 0.25, 0.85, 777ULL, &st) != ESMC_OK) return false;
    std::vector<double> lz(kN), lp(kN), w(kN);
    std::vector<uint32_t> anc(kN);
    uint64_t rng = 0xFEEDFACEULL;
    for (int r = 0; r < 2000; ++r) {
        esmc_twisted_smc_reset(st, static_cast<uint64_t>(r + 1));
        for (uint32_t i = 0; i < kN; ++i) {
            lz[i] = (r % 20 == 0 && i > 0) ? -INFINITY : (u01(rng) - 0.5) * 2000.0;
            lp[i] = (u01(rng) - 0.5) * 500.0;
        }
        const esmc_status_t rc = esmc_twisted_smc_step(st, lz.data(), lp.data(), kN, nullptr, nullptr);
        if (rc != ESMC_OK) { esmc_twisted_smc_destroy(st); return false; }
        uint8_t did = 0;
        if (esmc_twisted_smc_maybe_resample_stratified(st, &did, anc.data()) != ESMC_OK) {
            esmc_twisted_smc_destroy(st); return false;
        }
        if (esmc_twisted_smc_finalize(st) != ESMC_OK) { esmc_twisted_smc_destroy(st); return false; }
        if (esmc_twisted_smc_get_norm_weights(st, w.data(), kN) != ESMC_OK) {
            esmc_twisted_smc_destroy(st); return false;
        }
        double sum = 0.0;
        for (double v : w) {
            if (!std::isfinite(v) || v < 0.0) { esmc_twisted_smc_destroy(st); return false; }
            sum += v;
        }
        if (std::fabs(sum - 1.0) > 1e-9) { esmc_twisted_smc_destroy(st); return false; }
    }
    // All-dead-end edge case must return ESMC_ERR_NUMERICAL cleanly without NaN.
    std::fill(lz.begin(), lz.end(), -INFINITY);
    std::fill(lp.begin(), lp.end(), 0.0);
    esmc_twisted_smc_reset(st, 999ULL);
    if (esmc_twisted_smc_step(st, lz.data(), lp.data(), kN, nullptr, nullptr) != ESMC_ERR_NUMERICAL) {
        esmc_twisted_smc_destroy(st); return false;
    }
    if (std::isnan(esmc_twisted_smc_get_ess(st))) { esmc_twisted_smc_destroy(st); return false; }
    esmc_twisted_smc_destroy(st);
    return true;
}

}

int test_twisted_smc() {
    double tele_err = 0.0;
    if (!prove_telescoping(&tele_err)) {
        std::fprintf(stderr, "FAIL: telescoping err=%.3e\n", tele_err);
        return 1;
    }
    const double tvd_local = std::fabs(kTrapPrior - kTruePostTrap);
    const double u16 = bench_untwisted(16u, 512);
    const double t16 = bench_twisted(16u, 512);
    const double u64 = bench_untwisted(64u, 512);
    const double t64 = bench_twisted(64u, 512);
    if (!(t16 < u16) || !(t64 < u64) || !(tvd_local / t64 > 15.0)) {
        std::fprintf(stderr, "FAIL: TVD local=%.4f u16=%.4f t16=%.4f u64=%.4f t64=%.4f\n",
                     tvd_local, u16, t16, u64, t64);
        return 2;
    }
    if (!prove_adversarial_stability()) {
        std::fprintf(stderr, "FAIL: adversarial stability failed\n");
        return 3;
    }
    std::printf("  TwistedSMC tele=%.2e local=%.4f N16(u=%.4f t=%.4f) N64(u=%.4f t=%.4f) gain=%.1fx\n",
                tele_err, tvd_local, u16, t16, u64, t64, tvd_local / t64);
    return 0;
}
