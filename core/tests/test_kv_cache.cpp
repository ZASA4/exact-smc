#include "exact_smc_kv.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

int test_simd_dot_parity() {
    const size_t dims[] = {1, 15, 64, 128, 256};
    for (size_t d : dims) {
        std::vector<float> q(d, 0.0f);
        std::vector<float> k(d, 0.0f);
        for (size_t i = 0; i < d; ++i) {
            q[i] = std::sin(static_cast<float>(i) * 0.13f);
            k[i] = std::cos(static_cast<float>(i) * 0.07f);
        }
        const float ref = esmc_dot_score_scalar(q.data(), k.data(), d);
        const float got = esmc_dot_score_simd(q.data(), k.data(), d);
        const float err = std::fabs(ref - got);
        if (err > 1e-5f) {
            std::fprintf(stderr, "FAIL: dot parity dim=%zu err=%g > 1e-5\n", d, err);
            return 1;
        }
    }
    return 0;
}

int test_zero_copy_fork_and_resampling() {
    constexpr uint32_t kDim = 64;
    constexpr uint32_t kTokPerPage = 4;
    constexpr uint32_t kPrefix = 16;
    constexpr uint32_t kParticles = 32;

    esmc_kv_pool_t* pool = nullptr;
    if (esmc_kv_pool_create(kDim, kTokPerPage, 128, &pool) != ESMC_OK) {
        return 1;
    }

    uint32_t root = 0;
    if (esmc_kv_create_sequence(pool, &root) != ESMC_OK) {
        esmc_kv_pool_destroy(pool);
        return 1;
    }

    std::vector<float> k(kDim, 0.0f);
    std::vector<float> v(kDim, 0.0f);
    for (uint32_t t = 0; t < kPrefix; ++t) {
        for (uint32_t d = 0; d < kDim; ++d) {
            k[d] = static_cast<float>(t * 100 + d);
            v[d] = -static_cast<float>(t * 100 + d);
        }
        if (esmc_kv_append_token(pool, root, k.data(), v.data()) != ESMC_OK) {
            esmc_kv_pool_destroy(pool);
            return 1;
        }
    }

    std::vector<uint32_t> seqs(kParticles, 0);
    seqs[0] = root;
    for (uint32_t i = 1; i < kParticles; ++i) {
        if (esmc_kv_fork_sequence(pool, root, &seqs[i]) != ESMC_OK) {
            esmc_kv_pool_destroy(pool);
            return 1;
        }
    }

    for (uint32_t i = 0; i < kParticles; ++i) {
        std::fill(k.begin(), k.end(), static_cast<float>(i + 1));
        std::fill(v.begin(), v.end(), static_cast<float>(-(static_cast<int>(i) + 1)));
        if (esmc_kv_append_token(pool, seqs[i], k.data(), v.data()) != ESMC_OK) {
            esmc_kv_pool_destroy(pool);
            return 1;
        }
    }

    std::vector<uint32_t> ancestors(kParticles, 0);
    for (uint32_t i = 0; i < kParticles; ++i) {
        ancestors[i] = (i % 4 == 0) ? 0u : 7u;
    }
    if (esmc_kv_apply_resampling(pool, seqs.data(), ancestors.data(), kParticles) != ESMC_OK) {
        esmc_kv_pool_destroy(pool);
        return 1;
    }

    esmc_kv_stats_t st;
    if (esmc_kv_get_stats(pool, &st) != ESMC_OK || st.zero_copy_bytes_copied != 0) {
        std::fprintf(stderr, "FAIL: zero_copy_bytes_copied=%llu\n",
                     static_cast<unsigned long long>(st.zero_copy_bytes_copied));
        esmc_kv_pool_destroy(pool);
        return 1;
    }

    std::vector<float> rk(kDim, 0.0f);
    std::vector<float> rv(kDim, 0.0f);
    for (uint32_t i = 0; i < kParticles; ++i) {
        if (esmc_kv_read_token(pool, seqs[i], kPrefix, rk.data(), rv.data()) != ESMC_OK) {
            esmc_kv_pool_destroy(pool);
            return 1;
        }
        const float expected = static_cast<float>(ancestors[i] + 1);
        if (std::fabs(rk[0] - expected) > 1e-6f || std::fabs(rv[0] + expected) > 1e-6f) {
            std::fprintf(stderr, "FAIL: resampled KV mismatch at particle %u\n", i);
            esmc_kv_pool_destroy(pool);
            return 1;
        }
    }

    for (uint32_t sid : seqs) {
        if (esmc_kv_release_sequence(pool, sid) != ESMC_OK) {
            esmc_kv_pool_destroy(pool);
            return 1;
        }
    }
    if (esmc_kv_get_stats(pool, &st) != ESMC_OK ||
        st.active_pages != 0 ||
        st.active_sequences != 0 ||
        st.total_reclaimed_pages != st.total_allocated_pages) {
        std::fprintf(stderr, "FAIL: page leak active=%llu alloc=%llu recl=%llu\n",
                     static_cast<unsigned long long>(st.active_pages),
                     static_cast<unsigned long long>(st.total_allocated_pages),
                     static_cast<unsigned long long>(st.total_reclaimed_pages));
        esmc_kv_pool_destroy(pool);
        return 1;
    }
    esmc_kv_pool_destroy(pool);
    return 0;
}

int test_cow_split_isolation() {
    constexpr uint32_t kDim = 16;
    esmc_kv_pool_t* pool = nullptr;
    if (esmc_kv_pool_create(kDim, 4, 16, &pool) != ESMC_OK) {
        return 1;
    }
    uint32_t a = 0;
    uint32_t b = 0;
    std::vector<float> k1(kDim, 1.0f), v1(kDim, 2.0f);
    std::vector<float> k2(kDim, 3.0f), v2(kDim, 4.0f);
    std::vector<float> k3(kDim, 5.0f), v3(kDim, 6.0f);
    std::vector<float> rk(kDim, 0.0f), rv(kDim, 0.0f);

    bool ok = (esmc_kv_create_sequence(pool, &a) == ESMC_OK) &&
              (esmc_kv_append_token(pool, a, k1.data(), v1.data()) == ESMC_OK) &&
              (esmc_kv_fork_sequence(pool, a, &b) == ESMC_OK) &&
              (esmc_kv_append_token(pool, a, k2.data(), v2.data()) == ESMC_OK) &&
              (esmc_kv_append_token(pool, b, k3.data(), v3.data()) == ESMC_OK) &&
              (esmc_kv_read_token(pool, a, 1, rk.data(), rv.data()) == ESMC_OK) &&
              (rk[0] == 3.0f) &&
              (esmc_kv_read_token(pool, b, 1, rk.data(), rv.data()) == ESMC_OK) &&
              (rk[0] == 5.0f);

    esmc_kv_stats_t st;
    ok = ok && (esmc_kv_get_stats(pool, &st) == ESMC_OK) && (st.cow_bytes_copied > 0);
    esmc_kv_release_sequence(pool, a);
    esmc_kv_release_sequence(pool, b);
    esmc_kv_pool_destroy(pool);
    return ok ? 0 : 1;
}

int test_multithreaded_stress() {
    constexpr uint32_t kDim = 32;
    esmc_kv_pool_t* pool = nullptr;
    if (esmc_kv_pool_create(kDim, 4, 256, &pool) != ESMC_OK) {
        return 1;
    }
    uint32_t root = 0;
    std::vector<float> k(kDim, 1.5f), v(kDim, -2.5f);
    if (esmc_kv_create_sequence(pool, &root) != ESMC_OK ||
        esmc_kv_append_token(pool, root, k.data(), v.data()) != ESMC_OK) {
        esmc_kv_pool_destroy(pool);
        return 1;
    }

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t]() {
            std::vector<float> rk(kDim, 0.0f), rv(kDim, 0.0f);
            std::vector<float> tk(kDim, static_cast<float>(t)), tv(kDim, -static_cast<float>(t));
            for (int i = 0; i < 100; ++i) {
                uint32_t cid = 0;
                if (esmc_kv_fork_sequence(pool, root, &cid) != ESMC_OK) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (esmc_kv_append_token(pool, cid, tk.data(), tv.data()) != ESMC_OK ||
                    esmc_kv_read_token(pool, cid, 0, rk.data(), rv.data()) != ESMC_OK ||
                    rk[0] != 1.5f ||
                    esmc_kv_release_sequence(pool, cid) != ESMC_OK) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    esmc_kv_release_sequence(pool, root);
    esmc_kv_stats_t st;
    const bool clean = (esmc_kv_get_stats(pool, &st) == ESMC_OK) &&
                       (st.active_pages == 0) &&
                       (st.active_sequences == 0) &&
                       (st.total_allocated_pages == st.total_reclaimed_pages);
    esmc_kv_pool_destroy(pool);
    return (failures.load() == 0 && clean) ? 0 : 1;
}

}

int test_kv_cache() {
    if (test_simd_dot_parity() != 0) {
        return 1;
    }
    if (test_zero_copy_fork_and_resampling() != 0) {
        return 1;
    }
    if (test_cow_split_isolation() != 0) {
        return 1;
    }
    if (test_multithreaded_stress() != 0) {
        return 1;
    }
    return 0;
}
