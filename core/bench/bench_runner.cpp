#include "exact_smc_abi.h"
#include "exact_smc_engine.h"
#include "exact_smc_kv.h"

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

inline double splitmix_u01(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

double measure_smc_tvd(uint32_t n_particles, int trials) {
    esmc_smc_state_t* st = nullptr;
    if (esmc_smc_create(n_particles, 0.5, 1ULL, &st) != ESMC_OK) {
        return -1.0;
    }
    std::vector<uint8_t> x0(n_particles), x0_next(n_particles);
    std::vector<double> log_z(n_particles), weights(n_particles);
    std::vector<uint32_t> ancestors(n_particles);

    double sum_tvd = 0.0;
    for (int t = 0; t < trials; ++t) {
        const uint64_t seed = 0xDEADBEEFULL + static_cast<uint64_t>(n_particles * 1000u + t);
        esmc_smc_reset(st, seed);
        uint64_t rng = seed ^ 0x123456789ABCDEF0ULL;
        for (uint32_t i = 0; i < n_particles; ++i) {
            x0[i] = (splitmix_u01(rng) < kP0) ? 0 : 1;
            log_z[i] = std::log(x0[i] == 0 ? kP1Given0 : kP1Given1);
        }
        double ess = 0.0;
        esmc_smc_update_weights(st, log_z.data(), n_particles, &ess);
        uint8_t did = 0;
        esmc_smc_maybe_resample(st, &did, ancestors.data());
        if (did != 0) {
            for (uint32_t i = 0; i < n_particles; ++i) {
                x0_next[i] = x0[ancestors[i]];
            }
            x0.swap(x0_next);
        }
        esmc_smc_get_norm_weights(st, weights.data(), n_particles);
        double p_hat0 = 0.0;
        for (uint32_t i = 0; i < n_particles; ++i) {
            if (x0[i] == 0) {
                p_hat0 += weights[i];
            }
        }
        sum_tvd += std::fabs(p_hat0 - kTruePost0);
    }
    esmc_smc_destroy(st);
    return sum_tvd / static_cast<double>(trials);
}

bool measure_kv_resample(double* out_us, uint64_t* out_zero_copy_bytes) {
    constexpr uint32_t kDim = 128;
    constexpr uint32_t kParticles = 32;
    constexpr uint32_t kPrefix = 64;
    constexpr int kIters = 1000;

    esmc_kv_pool_t* pool = nullptr;
    if (esmc_kv_pool_create(kDim, 16, 256, &pool) != ESMC_OK) {
        return false;
    }
    uint32_t root = 0;
    esmc_kv_create_sequence(pool, &root);
    std::vector<float> k(kDim, 0.5f), v(kDim, -0.5f);
    for (uint32_t t = 0; t < kPrefix; ++t) {
        esmc_kv_append_token(pool, root, k.data(), v.data());
    }
    std::vector<uint32_t> seqs(kParticles, 0);
    seqs[0] = root;
    for (uint32_t i = 1; i < kParticles; ++i) {
        esmc_kv_fork_sequence(pool, root, &seqs[i]);
    }
    std::vector<uint32_t> anc(kParticles, 0);
    for (uint32_t i = 0; i < kParticles; ++i) {
        anc[i] = (i * 3u) % kParticles;
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        esmc_kv_apply_resampling(pool, seqs.data(), anc.data(), kParticles);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double total_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    *out_us = total_us / static_cast<double>(kIters);

    esmc_kv_stats_t st;
    esmc_kv_get_stats(pool, &st);
    *out_zero_copy_bytes = st.zero_copy_bytes_copied;

    for (uint32_t sid : seqs) {
        esmc_kv_release_sequence(pool, sid);
    }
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
    const size_t dims[] = {1, 15, 64, 128, 256};
    for (size_t d : dims) {
        const double err = std::fabs(
            static_cast<double>(esmc_dot_score_scalar(q.data(), k.data(), d)) -
            static_cast<double>(esmc_dot_score_simd(q.data(), k.data(), d)));
        if (err > max_err) {
            max_err = err;
        }
    }
    *out_max_err = max_err;

    volatile float sink = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        sink = sink + esmc_dot_score_simd(q.data(), k.data(), kDim);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double flops = static_cast<double>(kIters) * static_cast<double>(kDim) * 2.0;
    *out_gflops = (secs > 0.0) ? (flops / secs / 1e9) : 0.0;
    (void)sink;
}

}

int main(int argc, char** argv) {
    const char* out_path = (argc > 1) ? argv[1] : "benchmarks/latest.json";

    esmc_hw_caps_t caps;
    if (esmc_query_hw_caps(&caps) != ESMC_OK) {
        std::fprintf(stderr, "ERROR: esmc_query_hw_caps failed\n");
        return 1;
    }

    const double tvd_local = std::fabs(kP0 - kTruePost0);
    const double tvd_n64 = measure_smc_tvd(64, 128);
    const double tvd_n1024 = measure_smc_tvd(1024, 128);

    double kv_us = 0.0;
    uint64_t zero_copy_bytes = 1;
    if (!measure_kv_resample(&kv_us, &zero_copy_bytes)) {
        std::fprintf(stderr, "ERROR: KV benchmark failed\n");
        return 1;
    }

    double gflops = 0.0;
    double max_err = 0.0;
    measure_simd_dot(&gflops, &max_err);

    const double unified_mem_gb =
        static_cast<double>(caps.unified_mem_bytes) / (1024.0 * 1024.0 * 1024.0);

    std::ofstream out(out_path);
    if (!out.is_open()) {
        std::fprintf(stderr, "ERROR: cannot open %s for writing\n", out_path);
        return 1;
    }
    out << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"tvd_local_masking\": " << tvd_local << ",\n"
        << "  \"tvd_exact_smc_n64\": " << tvd_n64 << ",\n"
        << "  \"tvd_exact_smc_n1024\": " << tvd_n1024 << ",\n"
        << "  \"kv_resample_32_particles_us\": " << kv_us << ",\n"
        << "  \"kv_zero_copy_bytes_copied\": " << zero_copy_bytes << ",\n"
        << "  \"simd_attention_gflops\": " << gflops << ",\n"
        << "  \"simd_scalar_max_abs_err\": " << std::scientific << max_err << std::fixed << ",\n"
        << "  \"hw_arch\": \"" << caps.arch_name << "\",\n"
        << "  \"neon_enabled\": " << (caps.has_neon ? "true" : "false") << ",\n"
        << "  \"unified_mem_gb\": " << std::setprecision(2) << unified_mem_gb << "\n"
        << "}\n";
    return 0;
}
