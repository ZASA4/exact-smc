#include "exact_smc_memory.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

inline uint64_t splitmix64(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

}

int test_memory() {
    constexpr uint32_t kDim = 16;
    constexpr int kSteps = 10000;

    esmc_mem_state_t* m_scalar = nullptr;
    esmc_mem_state_t* m_simd = nullptr;
    if (esmc_mem_create(kDim, 0.99, 0.6, &m_scalar) != ESMC_OK ||
        esmc_mem_create(kDim, 0.99, 0.6, &m_simd) != ESMC_OK) {
        if (m_scalar) esmc_mem_destroy(m_scalar);
        if (m_simd) esmc_mem_destroy(m_simd);
        return 1;
    }

    // Reject unstable Lyapunov parameters.
    esmc_mem_state_t* bad = nullptr;
    if (esmc_mem_create(kDim, 1.0, 0.5, &bad) != ESMC_ERR_INVALID_ARG ||
        esmc_mem_create(kDim, 0.99, 2.0, &bad) != ESMC_ERR_INVALID_ARG) {
        esmc_mem_destroy(m_scalar); esmc_mem_destroy(m_simd);
        return 1;
    }

    // Tier 1 lossless symbolic recall check.
    if (esmc_mem_put_fact(m_simd, "invariant_0", "zero_copy_kv") != ESMC_OK ||
        esmc_mem_put_fact(m_simd, "contract", "exact_smc_v2") != ESMC_OK) {
        esmc_mem_destroy(m_scalar); esmc_mem_destroy(m_simd);
        return 1;
    }

    uint64_t rng = 0x517CC1B727220A95ULL;
    std::vector<float> k(kDim), v(kDim), q_s(kDim), q_v(kDim);
    double max_norm = 0.0;
    double max_err = 0.0;

    for (int t = 0; t < kSteps; ++t) {
        for (uint32_t i = 0; i < kDim; ++i) {
            const float rk = static_cast<float>(static_cast<int32_t>(splitmix64(rng) & 0xFFu) - 128) / 64.0f;
            const float rv = static_cast<float>(static_cast<int32_t>(splitmix64(rng) & 0xFFu) - 128) / 64.0f;
            k[i] = rk;
            v[i] = rv;
        }
        if (esmc_mem_delta_update_scalar(m_scalar, k.data(), v.data()) != ESMC_OK ||
            esmc_mem_delta_update_simd(m_simd, k.data(), v.data()) != ESMC_OK) {
            esmc_mem_destroy(m_scalar); esmc_mem_destroy(m_simd);
            return 1;
        }
        if ((t % 100) == 0 || t == kSteps - 1) {
            const double norm = esmc_mem_frobenius_norm(m_simd);
            if (!std::isfinite(norm)) {
                esmc_mem_destroy(m_scalar); esmc_mem_destroy(m_simd);
                return 1;
            }
            if (norm > max_norm) max_norm = norm;
        }
        if (t == kSteps - 1) {
            esmc_mem_delta_query_scalar(m_scalar, k.data(), q_s.data());
            esmc_mem_delta_query_simd(m_simd, k.data(), q_v.data());
            for (uint32_t i = 0; i < kDim; ++i) {
                const double e = std::fabs(static_cast<double>(q_s[i]) - static_cast<double>(q_v[i]));
                if (e > max_err) max_err = e;
            }
        }
    }

    // Active adaptation check after m >> 10 * d updates: repeated writes move query toward v.
    std::vector<float> probe_k(kDim, 0.0f), probe_v(kDim, 0.0f);
    probe_k[0] = 1.0f;
    probe_v[0] = 2.0f;
    for (int r = 0; r < 12; ++r) {
        esmc_mem_delta_update_simd(m_simd, probe_k.data(), probe_v.data());
    }
    esmc_mem_delta_query_simd(m_simd, probe_k.data(), q_v.data());
    const bool adapted = std::fabs(q_v[0] - 2.0f) < 0.25f;

    char fact[64] = {0};
    const bool tier1_ok =
        esmc_mem_get_fact(m_simd, "invariant_0", fact, sizeof(fact)) == ESMC_OK &&
        std::strcmp(fact, "zero_copy_kv") == 0;

    const bool ok = tier1_ok && adapted && (max_norm < 50.0) && (max_err <= 1e-5) &&
                    (esmc_mem_step_count(m_simd) == static_cast<uint64_t>(kSteps + 12));

    esmc_mem_destroy(m_scalar);
    esmc_mem_destroy(m_simd);
    if (!ok) {
        std::fprintf(stderr, "FAIL: mem tier1=%d adapted=%d max_norm=%g max_err=%g\n",
                     tier1_ok ? 1 : 0, adapted ? 1 : 0, max_norm, max_err);
        return 1;
    }
    return 0;
}
