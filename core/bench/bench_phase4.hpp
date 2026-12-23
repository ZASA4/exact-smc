#ifndef EXACT_SMC_BENCH_PHASE4_HPP
#define EXACT_SMC_BENCH_PHASE4_HPP

#include "exact_smc_flash.h"
#include "exact_smc_kv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace bench {

struct FlashBenchMetrics {
    double flash_decode_32p_speedup = 0.0;
    double flash_prefix_page_read_reduction_pct = 0.0;
    double flash_max_abs_err = 0.0;
};

inline FlashBenchMetrics measure_flash_decode() {
    FlashBenchMetrics out;
    constexpr uint32_t kDim = 64;
    constexpr uint32_t kTpp = 16;
    constexpr uint32_t kParticles = 32;
    constexpr uint32_t kPrefix = 496;
    constexpr uint32_t kTail = 16;
    constexpr int kIters = 25;

    esmc_kv_pool_t* pool = nullptr;
    if (esmc_kv_pool_create(kDim, kTpp, 1024, &pool) != ESMC_OK) return out;
    uint32_t root = 0;
    esmc_kv_create_sequence(pool, &root);
    std::vector<float> k(kDim), v(kDim);
    for (uint32_t t = 0; t < kPrefix; ++t) {
        for (uint32_t d = 0; d < kDim; ++d) {
            k[d] = std::sin(static_cast<float>(t * 17u + d * 5u) * 0.03f);
            v[d] = std::cos(static_cast<float>(t * 13u + d * 7u) * 0.05f);
        }
        esmc_kv_append_token(pool, root, k.data(), v.data());
    }
    std::vector<uint32_t> seqs(kParticles, 0);
    seqs[0] = root;
    for (uint32_t i = 1; i < kParticles; ++i) esmc_kv_fork_sequence(pool, root, &seqs[i]);
    for (uint32_t i = 0; i < kParticles; ++i) {
        for (uint32_t t = 0; t < kTail; ++t) {
            for (uint32_t d = 0; d < kDim; ++d) {
                k[d] = std::sin(static_cast<float>((i + 1u) * 31u + t * 11u + d) * 0.04f);
                v[d] = std::cos(static_cast<float>((i + 1u) * 19u + t * 3u + d) * 0.06f);
            }
            esmc_kv_append_token(pool, seqs[i], k.data(), v.data());
        }
    }
    std::vector<float> q(static_cast<size_t>(kParticles) * kDim);
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(static_cast<float>(i) * 0.07f);
    std::vector<float> y_flash(q.size()), y_ref(q.size());
    esmc_flash_telemetry_t tel{};
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kDim));

    esmc_flash_decode_batched(pool, seqs.data(), kParticles, q.data(), inv_sqrt_d, y_flash.data(), &tel);
    esmc_flash_decode_reference(pool, seqs.data(), kParticles, q.data(), inv_sqrt_d, y_ref.data());
    double merr = 0.0;
    for (size_t i = 0; i < y_flash.size(); ++i) {
        merr = std::max(merr, std::fabs(static_cast<double>(y_flash[i] - y_ref[i])));
    }
    out.flash_max_abs_err = merr;
    out.flash_prefix_page_read_reduction_pct = tel.prefix_page_read_reduction_pct;

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        esmc_flash_decode_reference(pool, seqs.data(), kParticles, q.data(), inv_sqrt_d, y_ref.data());
    }
    auto t1 = std::chrono::steady_clock::now();
    const double ref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        esmc_flash_decode_batched(pool, seqs.data(), kParticles, q.data(), inv_sqrt_d, y_flash.data(), nullptr);
    }
    t1 = std::chrono::steady_clock::now();
    const double flash_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.flash_decode_32p_speedup = (flash_ms > 0.0) ? (ref_ms / flash_ms) : 0.0;

    for (uint32_t sid : seqs) esmc_kv_release_sequence(pool, sid);
    esmc_kv_pool_destroy(pool);
    return out;
}

}

#endif
