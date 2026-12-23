#include "bench_helpers.hpp"
#include "bench_phase3.hpp"
#include "bench_phase5.hpp"
#include "exact_smc_abi.h"

#include <chrono>
#include <fstream>
#include <iomanip>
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
    const double mem_gb = static_cast<double>(caps.unified_mem_bytes) / (1024.0 * 1024.0 * 1024.0);

    std::ofstream out(out_path);
    if (!out.is_open()) return 1;
    out << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"tvd_local_masking\": " << p5.tvd_local_masking << ",\n"
        << "  \"tvd_exact_smc_n16\": " << p5.tvd_exact_smc_n16 << ",\n"
        << "  \"tvd_twisted_smc_n16\": " << p5.tvd_twisted_smc_n16 << ",\n"
        << "  \"tvd_exact_smc_n64\": " << p5.tvd_exact_smc_n64 << ",\n"
        << "  \"tvd_twisted_smc_n64\": " << p5.tvd_twisted_smc_n64 << ",\n"
        << "  \"tvd_exact_smc_n1024\": " << p5.tvd_exact_smc_n1024 << ",\n"
        << "  \"metal_available\": " << (p3.metal_available ? "true" : "false") << ",\n"
        << "  \"metal_device\": \"" << p3.metal_device << "\",\n"
        << "  \"metal_q4_0_gemv_gbs\": " << p3.metal_q4_0_gbs << ",\n"
        << "  \"metal_q8_0_gemv_gbs\": " << p3.metal_q8_0_gbs << ",\n"
        << "  \"metal_q4_k_gemv_gbs\": " << p3.metal_q4_k_gbs << ",\n"
        << "  \"metal_q6_k_gemv_gbs\": " << p3.metal_q6_k_gbs << ",\n"
        << "  \"metal_gemm_16p_q4_k_effective_gbs\": " << p5.metal_gemm_16p_q4_k_effective_gbs << ",\n"
        << "  \"cpu_gemm_16p_q4_k_speedup_vs_seq\": " << p5.cpu_gemm_16p_q4_k_speedup_vs_seq << ",\n"
        << "  \"gemm_max_abs_err\": " << std::scientific << p5.gemm_max_abs_err << std::fixed << ",\n"
        << "  \"flash_decode_32p_speedup\": " << p5.flash_decode_32p_speedup << ",\n"
        << "  \"flash_tiled_gflops\": " << p5.flash_tiled_gflops << ",\n"
        << "  \"flash_metal_gflops\": " << p5.flash_metal_gflops << ",\n"
        << "  \"flash_prefix_page_read_reduction_pct\": " << p5.flash_prefix_page_read_reduction_pct << ",\n"
        << "  \"flash_max_abs_err\": " << std::scientific << p5.flash_max_abs_err << std::fixed << ",\n"
        << "  \"batched_model_16p_speedup_vs_seq\": " << p5.batched_model_16p_speedup_vs_seq << ",\n"
        << "  \"batched_model_max_abs_err\": " << std::scientific << p5.batched_model_max_abs_err << std::fixed << ",\n"
        << "  \"semantic_o1_fork_ns\": " << sem_fork_ns << ",\n"
        << "  \"semantic_128k_mask_p50_us\": " << sem_mask_us << ",\n"
        << "  \"semantic_adversarial_violation_rate\": " << sem_viol << ",\n"
        << "  \"kv_resample_32_particles_us\": " << kv_us << ",\n"
        << "  \"kv_zero_copy_bytes_copied\": " << zc_bytes << ",\n"
        << "  \"pcec_verify_latency_us\": " << p3.pcec_verify_latency_us << ",\n"
        << "  \"pcec_tamper_detection_rate\": " << p3.pcec_tamper_detection_rate << ",\n"
        << "  \"lyapunov_10k_steps_max_norm\": " << lyap_max << ",\n"
        << "  \"lyapunov_bounded\": " << (lyap_ok ? "true" : "false") << ",\n"
        << "  \"hw_arch\": \"" << caps.arch_name << "\",\n"
        << "  \"neon_enabled\": " << (caps.has_neon ? "true" : "false") << ",\n"
        << "  \"unified_mem_gb\": " << std::setprecision(2) << mem_gb << "\n"
        << "}\n";
    return 0;
}
