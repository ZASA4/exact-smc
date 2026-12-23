#include "exact_smc_flash.h"
#include "exact_smc_kv.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int run_case(uint32_t n_particles, uint32_t prefix_len, uint32_t tail_len, double* out_err, double* out_red) {
    constexpr uint32_t kDim = 64;
    constexpr uint32_t kTpp = 16;
    esmc_kv_pool_t* pool = nullptr;
    if (esmc_kv_pool_create(kDim, kTpp, 1024, &pool) != ESMC_OK) return 1;

    uint32_t root = 0;
    if (esmc_kv_create_sequence(pool, &root) != ESMC_OK) return 2;
    std::vector<float> k(kDim), v(kDim);
    for (uint32_t t = 0; t < prefix_len; ++t) {
        for (uint32_t d = 0; d < kDim; ++d) {
            k[d] = std::sin(static_cast<float>(t * 17u + d * 5u) * 0.03f);
            v[d] = std::cos(static_cast<float>(t * 13u + d * 7u) * 0.05f);
        }
        if (esmc_kv_append_token(pool, root, k.data(), v.data()) != ESMC_OK) return 3;
    }

    std::vector<uint32_t> seqs(n_particles, 0);
    seqs[0] = root;
    for (uint32_t i = 1; i < n_particles; ++i) {
        if (esmc_kv_fork_sequence(pool, root, &seqs[i]) != ESMC_OK) return 4;
    }
    for (uint32_t i = 0; i < n_particles; ++i) {
        for (uint32_t t = 0; t < tail_len; ++t) {
            for (uint32_t d = 0; d < kDim; ++d) {
                k[d] = std::sin(static_cast<float>((i + 1u) * 31u + t * 11u + d) * 0.04f);
                v[d] = std::cos(static_cast<float>((i + 1u) * 19u + t * 3u + d) * 0.06f);
            }
            if (esmc_kv_append_token(pool, seqs[i], k.data(), v.data()) != ESMC_OK) return 5;
        }
    }

    std::vector<float> queries(static_cast<size_t>(n_particles) * kDim);
    for (uint32_t i = 0; i < n_particles; ++i) {
        for (uint32_t d = 0; d < kDim; ++d) {
            queries[i * kDim + d] = std::sin(static_cast<float>(i * 7u + d * 3u) * 0.09f);
        }
    }

    std::vector<float> out_flash(queries.size()), out_ref(queries.size());
    esmc_flash_telemetry_t tel{};
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kDim));
    if (esmc_flash_decode_batched(pool, seqs.data(), n_particles, queries.data(), inv_sqrt_d, out_flash.data(), &tel) != ESMC_OK) {
        return 6;
    }
    if (esmc_flash_decode_reference(pool, seqs.data(), n_particles, queries.data(), inv_sqrt_d, out_ref.data()) != ESMC_OK) {
        return 7;
    }
    double max_err = 0.0;
    for (size_t i = 0; i < out_flash.size(); ++i) {
        max_err = std::max(max_err, std::fabs(static_cast<double>(out_flash[i] - out_ref[i])));
    }
    *out_err = max_err;
    *out_red = tel.prefix_page_read_reduction_pct;

    for (uint32_t sid : seqs) esmc_kv_release_sequence(pool, sid);
    esmc_kv_pool_destroy(pool);
    return 0;
}

}

int test_flash_decode() {
    double err16 = 0.0, red16 = 0.0;
    if (run_case(16u, 496u, 16u, &err16, &red16) != 0) return 1;
    if (err16 > 1e-5 || red16 < 85.0) {
        std::fprintf(stderr, "FAIL: flash N=16 err=%.3e red=%.2f%%\n", err16, red16);
        return 2;
    }

    double err32 = 0.0, red32 = 0.0;
    if (run_case(32u, 496u, 16u, &err32, &red32) != 0) return 3;
    if (err32 > 1e-5 || red32 < 85.0) {
        std::fprintf(stderr, "FAIL: flash N=32 err=%.3e red=%.2f%%\n", err32, red32);
        return 4;
    }

    double err1 = 0.0, red1 = 0.0;
    if (run_case(1u, 32u, 7u, &err1, &red1) != 0 || err1 > 1e-5 || red1 != 0.0) {
        std::fprintf(stderr, "FAIL: flash N=1 err=%.3e red=%.2f%%\n", err1, red1);
        return 5;
    }

    if (esmc_flash_decode_batched(nullptr, nullptr, 0u, nullptr, 1.0f, nullptr, nullptr) == ESMC_OK) {
        return 6;
    }

    std::printf("  FlashDecode N16(err=%.2e red=%.2f%%) N32(err=%.2e red=%.2f%%)\n",
                err16, red16, err32, red32);
    return 0;
}
