#include "exact_smc_gguf.h"
#include "exact_smc_pool.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

int check_shape(size_t rows, size_t cols) {
    const size_t blocks = cols / 32u;
    std::vector<uint8_t> q8(rows * blocks * 34u);
    std::vector<uint8_t> q4(rows * blocks * 18u);
    std::vector<float> x(cols), y_ref(rows), y_mt(rows);
    for (size_t i = 0; i < cols; ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.037f) * 0.5f;
    }
    const uint16_t d = esmc_fp32_to_fp16(0.015625f);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < blocks; ++b) {
            uint8_t* p8 = q8.data() + (r * blocks + b) * 34u;
            std::memcpy(p8, &d, 2);
            const size_t seed = (r * 31u + b * 7u);
            for (size_t j = 0; j < 32u; ++j) {
                const int8_t q = static_cast<int8_t>(((seed + j) % 19u) - 9);
                p8[2 + j] = static_cast<uint8_t>(q);
            }
            uint8_t* p4 = q4.data() + (r * blocks + b) * 18u;
            std::memcpy(p4, &d, 2);
            for (size_t j = 0; j < 16u; ++j) {
                const uint8_t lo = static_cast<uint8_t>((seed + j) & 0x0Fu);
                const uint8_t hi = static_cast<uint8_t>((seed + j * 3u + 5u) & 0x0Fu);
                p4[2 + j] = static_cast<uint8_t>((hi << 4) | lo);
            }
        }
    }

    if (esmc_gemv_q8_0_scalar(q8.data(), x.data(), y_ref.data(), rows, cols) != ESMC_OK) return 1;
    if (esmc_gemv_q8_0_mt(q8.data(), x.data(), y_mt.data(), rows, cols) != ESMC_OK) return 2;
    double err_q8 = 0.0;
    for (size_t r = 0; r < rows; ++r) {
        err_q8 = std::max(err_q8, std::fabs(static_cast<double>(y_ref[r] - y_mt[r])));
    }
    if (err_q8 > 1e-4) {
        std::fprintf(stderr, "FAIL: Q8_0 mt (%zux%zu) max_abs_err=%.6g > 1e-4\n", rows, cols, err_q8);
        return 3;
    }

    if (esmc_gemv_q4_0_scalar(q4.data(), x.data(), y_ref.data(), rows, cols) != ESMC_OK) return 4;
    if (esmc_gemv_q4_0_mt(q4.data(), x.data(), y_mt.data(), rows, cols) != ESMC_OK) return 5;
    double err_q4 = 0.0;
    for (size_t r = 0; r < rows; ++r) {
        err_q4 = std::max(err_q4, std::fabs(static_cast<double>(y_ref[r] - y_mt[r])));
    }
    if (err_q4 > 1e-4) {
        std::fprintf(stderr, "FAIL: Q4_0 mt (%zux%zu) max_abs_err=%.6g > 1e-4\n", rows, cols, err_q4);
        return 6;
    }
    return 0;
}

struct SumCtx {
    std::atomic<uint64_t>* acc;
};

void sum_worker(size_t start, size_t end, void* raw) {
    auto* ctx = static_cast<SumCtx*>(raw);
    uint64_t local = 0;
    for (size_t i = start; i < end; ++i) local += static_cast<uint64_t>(i + 1u);
    ctx->acc->fetch_add(local, std::memory_order_relaxed);
}

}

int test_gemv_mt() {
    if (esmc_pool_num_threads() < 1u) return 10;

    // Concurrent parallel_for dispatch check for TSan safety.
    std::atomic<uint64_t> s1{0}, s2{0};
    SumCtx c1{&s1}, c2{&s2};
    std::thread t1([&]() { esmc_parallel_for(2048, 32, sum_worker, &c1); });
    std::thread t2([&]() { esmc_parallel_for(2048, 32, sum_worker, &c2); });
    t1.join();
    t2.join();
    const uint64_t expected = 2048ULL * 2049ULL / 2ULL;
    if (s1.load() != expected || s2.load() != expected) {
        std::fprintf(stderr, "FAIL: parallel_for sum mismatch\n");
        return 11;
    }

    const size_t shapes[][2] = {
        {1, 32},
        {3, 64},
        {7, 96},
        {13, 128},
        {4096, 4096},
        {4096, 11008},
    };
    for (const auto& sh : shapes) {
        const int rc = check_shape(sh[0], sh[1]);
        if (rc != 0) return rc;
    }
    return 0;
}
