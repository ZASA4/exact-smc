#include "bench_helpers.hpp"
#include "bench_json.hpp"
#include "exact_smc_abi.h"

#include <chrono>
#include <vector>

namespace {

bool measure_kv_resample(double* out_us, uint64_t* out_zero_copy_bytes) {
    constexpr uint32_t kDim = 128, kParticles = 32, kPrefix = 64;
    constexpr int kIters = 1000;
    esmc_kv_pool_t* pool = nullptr;
    if (esmc_kv_pool_create(kDim, 16, 256, &pool) != ESMC_OK) return false;
    uint32_t root = 0;
    esmc_kv_create_sequence(pool, &root);
    std::vector<float> k(kDim, 0.5f), v(kDim, -0.5f);
    for (uint32_t t = 0; t < kPrefix; ++t) esmc_kv_append_token(pool, root, k.data(), v.data());
    std::vector<uint32_t> seqs(kParticles, 0), anc(kParticles, 0);
    seqs[0] = root;
    for (uint32_t i = 1; i < kParticles; ++i) esmc_kv_fork_sequence(pool, root, &seqs[i]);
    for (uint32_t i = 0; i < kParticles; ++i) anc[i] = (i * 3u) % kParticles;

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        esmc_kv_apply_resampling(pool, seqs.data(), anc.data(), kParticles);
    }
    const auto t1 = std::chrono::steady_clock::now();
    *out_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    esmc_kv_stats_t st{};
    esmc_kv_get_stats(pool, &st);
    *out_zero_copy_bytes = st.zero_copy_bytes_copied;
    for (uint32_t sid : seqs) esmc_kv_release_sequence(pool, sid);
    esmc_kv_pool_destroy(pool);
    return true;
}

}

int main(int argc, char** argv) {
    const char* out_path = (argc > 1) ? argv[1] : "benchmarks/latest.json";
    esmc_hw_caps_t caps{};
    if (esmc_query_hw_caps(&caps) != ESMC_OK) return 1;

    double sem_fork_ns = 0.0, sem_mask_us = 0.0, sem_viol = 1.0;
    bench::measure_semantic(&sem_fork_ns, &sem_mask_us, &sem_viol);

    double kv_us = 0.0;
    uint64_t zc_bytes = 1;
    if (!measure_kv_resample(&kv_us, &zc_bytes)) return 1;

    double lyap_max = 0.0;
    bool lyap_ok = false;
    bench::measure_lyapunov(&lyap_max, &lyap_ok);

    const bench::Phase3Metrics p3 = bench::measure_phase3();
    const bench::Phase5Metrics p5 = bench::measure_phase5();
    const bench::Phase6Metrics p6 = bench::measure_phase6();
    const bench::Phase7Metrics p7 = bench::measure_phase7();
    const bench::Phase8Metrics p8 = bench::measure_phase8();
    const bench::Phase9Metrics p9 = bench::measure_phase9();

    return bench::write_bench_json(
               out_path, caps, p3, p5, p6, p7, p8, p9,
               sem_fork_ns, sem_mask_us, sem_viol,
               kv_us, zc_bytes, lyap_max, lyap_ok)
               ? 0
               : 1;
}
