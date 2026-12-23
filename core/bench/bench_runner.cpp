#include "bench_helpers.hpp"
#include "bench_phase3.hpp"
#include "bench_phase4.hpp"
#include "exact_smc_abi.h"
#include "exact_smc_engine.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <vector>

namespace {

constexpr double kP0 = 0.8;
constexpr double kP1Given0 = 0.05;
constexpr double kP1Given1 = 0.90;
constexpr double kTruePost0 = (kP0 * kP1Given0) / (kP0 * kP1Given0 + (1.0 - kP0) * kP1Given1);

double measure_smc_tvd(uint32_t n_particles, int trials) {
    esmc_smc_state_t* st = nullptr;
    if (esmc_smc_create(n_particles, 0.5, 1ULL, &st) != ESMC_OK) return -1.0;
    std::vector<uint8_t> x0(n_particles), x0_next(n_particles);
    std::vector<double> log_z(n_particles), weights(n_particles);
    std::vector<uint32_t> ancestors(n_particles);

    double sum_tvd = 0.0;
    for (int t = 0; t < trials; ++t) {
        const uint64_t seed = 0xDEADBEEFULL + static_cast<uint64_t>(n_particles * 1000u + t);
        esmc_smc_reset(st, seed);
        uint64_t rng = seed ^ 0x123456789ABCDEF0ULL;
        for (uint32_t i = 0; i < n_particles; ++i) {
            x0[i] = (bench::splitmix_u01(rng) < kP0) ? 0 : 1;
            log_z[i] = std::log(x0[i] == 0 ? kP1Given0 : kP1Given1);
        }
        double ess = 0.0;
        esmc_smc_update_weights(st, log_z.data(), n_particles, &ess);
        uint8_t did = 0;
        esmc_smc_maybe_resample(st, &did, ancestors.data());
        if (did != 0) {
            for (uint32_t i = 0; i < n_particles; ++i) x0_next[i] = x0[ancestors[i]];
            x0.swap(x0_next);
        }
        esmc_smc_get_norm_weights(st, weights.data(), n_particles);
        double p_hat0 = 0.0;
        for (uint32_t i = 0; i < n_particles; ++i) if (x0[i] == 0) p_hat0 += weights[i];
        sum_tvd += std::fabs(p_hat0 - kTruePost0);
    }
    esmc_smc_destroy(st);
    return sum_tvd / static_cast<double>(trials);
}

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

void measure_simd_dot(double* out_gflops, double* out_max_err) {
    constexpr size_t kDim = 256;
    constexpr int kIters = 200000;
    std::vector<float> q(kDim), k(kDim);
    for (size_t i = 0; i < kDim; ++i) {
        q[i] = std::sin(static_cast<float>(i) * 0.13f);
        k[i] = std::cos(static_cast<float>(i) * 0.07f);
    }
    double max_err = 0.0;
    for (size_t d : {size_t{1}, size_t{15}, size_t{64}, size_t{128}, size_t{256}}) {
        const double err = std::fabs(
            static_cast<double>(esmc_dot_score_scalar(q.data(), k.data(), d)) -
            static_cast<double>(esmc_dot_score_simd(q.data(), k.data(), d)));
        if (err > max_err) max_err = err;
    }
    *out_max_err = max_err;
    volatile float sink = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) sink = sink + esmc_dot_score_simd(q.data(), k.data(), kDim);
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    *out_gflops = secs > 0.0 ? (static_cast<double>(kIters) * kDim * 2.0 / secs / 1e9) : 0.0;
    (void)sink;
}

}

int main(int argc, char** argv) {
    const char* out_path = (argc > 1) ? argv[1] : "benchmarks/latest.json";
    esmc_hw_caps_t caps{};
    if (esmc_query_hw_caps(&caps) != ESMC_OK) return 1;

    const double tvd_local = std::fabs(kP0 - kTruePost0);
    const double tvd_n64 = measure_smc_tvd(64, 128);
    const double tvd_n1024 = measure_smc_tvd(1024, 128);

    double sem_fork_ns = 0.0, sem_mask_us = 0.0, sem_viol = 1.0;
    bench::measure_semantic(&sem_fork_ns, &sem_mask_us, &sem_viol);

    double q8_gbs = 0.0, q4_gbs = 0.0, q_err = 0.0;
    bench::measure_quant_gemv(&q8_gbs, &q4_gbs, &q_err);

    double kv_us = 0.0;
    uint64_t zc_bytes = 1;
    if (!measure_kv_resample(&kv_us, &zc_bytes)) return 1;

    double gflops = 0.0, dot_err = 0.0;
    measure_simd_dot(&gflops, &dot_err);

    const double tf_step_us = bench::measure_transformer_step_us();
    double lyap_max = 0.0;
    bool lyap_ok = false;
    bench::measure_lyapunov(&lyap_max, &lyap_ok);
    const bench::Phase3Metrics p3 = bench::measure_phase3();
    const bench::FlashBenchMetrics p4 = bench::measure_flash_decode();

    const double mem_gb = static_cast<double>(caps.unified_mem_bytes) / (1024.0 * 1024.0 * 1024.0);
    std::ofstream out(out_path);
    if (!out.is_open()) return 1;
    out << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"tvd_local_masking\": " << tvd_local << ",\n"
        << "  \"tvd_exact_smc_n64\": " << tvd_n64 << ",\n"
        << "  \"tvd_exact_smc_n1024\": " << tvd_n1024 << ",\n"
        << "  \"semantic_o1_fork_ns\": " << sem_fork_ns << ",\n"
        << "  \"semantic_128k_mask_p50_us\": " << sem_mask_us << ",\n"
        << "  \"semantic_adversarial_violation_rate\": " << sem_viol << ",\n"
        << "  \"gguf_q8_0_gemv_gbs\": " << q8_gbs << ",\n"
        << "  \"gguf_q4_0_gemv_gbs\": " << q4_gbs << ",\n"
        << "  \"gguf_quant_max_abs_err\": " << std::scientific << q_err << std::fixed << ",\n"
        << "  \"cpu_mt_q8_0_gemv_gbs\": " << p3.cpu_mt_q8_0_gbs << ",\n"
        << "  \"cpu_mt_q4_0_gemv_gbs\": " << p3.cpu_mt_q4_0_gbs << ",\n"
        << "  \"cpu_mt_q4_k_gemv_gbs\": " << p3.cpu_mt_q4_k_gbs << ",\n"
        << "  \"cpu_mt_q6_k_gemv_gbs\": " << p3.cpu_mt_q6_k_gbs << ",\n"
        << "  \"kquant_max_abs_err\": " << std::scientific << p3.kquant_max_abs_err << std::fixed << ",\n"
        << "  \"metal_available\": " << (p3.metal_available ? "true" : "false") << ",\n"
        << "  \"metal_device\": \"" << p3.metal_device << "\",\n"
        << "  \"metal_q8_0_gemv_gbs\": " << p3.metal_q8_0_gbs << ",\n"
        << "  \"metal_q4_0_gemv_gbs\": " << p3.metal_q4_0_gbs << ",\n"
        << "  \"metal_q4_k_gemv_gbs\": " << p3.metal_q4_k_gbs << ",\n"
        << "  \"metal_q6_k_gemv_gbs\": " << p3.metal_q6_k_gbs << ",\n"
        << "  \"metal_cpu_max_abs_err\": " << std::scientific << p3.metal_cpu_max_abs_err << std::fixed << ",\n"
        << "  \"flash_decode_32p_speedup\": " << p4.flash_decode_32p_speedup << ",\n"
        << "  \"flash_prefix_page_read_reduction_pct\": " << p4.flash_prefix_page_read_reduction_pct << ",\n"
        << "  \"flash_max_abs_err\": " << std::scientific << p4.flash_max_abs_err << std::fixed << ",\n"
        << "  \"pcec_verify_latency_us\": " << p3.pcec_verify_latency_us << ",\n"
        << "  \"pcec_tamper_detection_rate\": " << p3.pcec_tamper_detection_rate << ",\n"
        << "  \"kv_resample_32_particles_us\": " << kv_us << ",\n"
        << "  \"kv_zero_copy_bytes_copied\": " << zc_bytes << ",\n"
        << "  \"simd_attention_gflops\": " << gflops << ",\n"
        << "  \"transformer_e2e_step_us\": " << tf_step_us << ",\n"
        << "  \"lyapunov_10k_steps_max_norm\": " << lyap_max << ",\n"
        << "  \"lyapunov_bounded\": " << (lyap_ok ? "true" : "false") << ",\n"
        << "  \"hw_arch\": \"" << caps.arch_name << "\",\n"
        << "  \"neon_enabled\": " << (caps.has_neon ? "true" : "false") << ",\n"
        << "  \"unified_mem_gb\": " << std::setprecision(2) << mem_gb << "\n"
        << "}\n";
    return 0;
}
