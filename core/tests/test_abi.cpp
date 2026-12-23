#include "exact_smc_abi.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

int test_abi_introspection() {
    if (esmc_query_hw_caps(nullptr) != ESMC_ERR_INVALID_ARG) {
        std::fprintf(stderr, "FAIL: null out_caps did not return ESMC_ERR_INVALID_ARG\n");
        return 1;
    }

    esmc_hw_caps_t baseline;
    std::memset(&baseline, 0, sizeof(baseline));
    if (esmc_query_hw_caps(&baseline) != ESMC_OK) {
        std::fprintf(stderr, "FAIL: baseline esmc_query_hw_caps failed\n");
        return 1;
    }

    if (baseline.abi_version != esmc_abi_version()) {
        std::fprintf(stderr, "FAIL: abi_version mismatch\n");
        return 1;
    }
    if (baseline.logical_cores < 1) {
        std::fprintf(stderr, "FAIL: logical_cores < 1\n");
        return 1;
    }
    if (baseline.cache_line_bytes < 32) {
        std::fprintf(stderr, "FAIL: cache_line_bytes < 32\n");
        return 1;
    }
    if (baseline.unified_mem_bytes == 0) {
        std::fprintf(stderr, "FAIL: unified_mem_bytes == 0\n");
        return 1;
    }
    if (baseline.arch_name[0] == '\0') {
        std::fprintf(stderr, "FAIL: arch_name is empty\n");
        return 1;
    }

    std::atomic<int> failures{0};
    constexpr int kThreads = 8;
    constexpr int kIters = 200;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&]() {
            for (int i = 0; i < kIters; ++i) {
                esmc_hw_caps_t cur;
                std::memset(&cur, 0, sizeof(cur));
                if (esmc_query_hw_caps(&cur) != ESMC_OK ||
                    std::memcmp(&cur, &baseline, sizeof(cur)) != 0) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }

    if (failures.load() != 0) {
        std::fprintf(stderr, "FAIL: %d concurrent hw_caps mismatches\n", failures.load());
        return 1;
    }
    return 0;
}
