#include "exact_smc_flash.h"
#include "exact_smc_kv.h"
#include "exact_smc_metal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int run_single_head(uint32_t n_particles, uint32_t prefix_len, uint32_t tail_len,
                    double* out_err, double* out_merr, double* out_red) {
    if (n_particles == 0u || !out_err || !out_merr || !out_red) return 1;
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
    std::vector<float> q(static_cast<size_t>(n_particles) * kDim);
    for (uint32_t i = 0; i < n_particles; ++i) {
        for (uint32_t d = 0; d < kDim; ++d) q[i * kDim + d] = std::sin(static_cast<float>(i * 7u + d * 3u) * 0.09f);
    }
    std::vector<float> out_f(q.size()), out_m(q.size()), out_ref(q.size());
    esmc_flash_telemetry_t tel{};
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kDim));
    if (esmc_flash_decode_batched(pool, seqs.data(), n_particles, q.data(), inv_sqrt_d, out_f.data(), &tel) != ESMC_OK) return 6;
    if (esmc_flash_decode_metal_batched(pool, seqs.data(), n_particles, q.data(), inv_sqrt_d, out_m.data(), nullptr) != ESMC_OK) return 7;
    if (esmc_flash_decode_reference(pool, seqs.data(), n_particles, q.data(), inv_sqrt_d, out_ref.data()) != ESMC_OK) return 8;
    double e_cpu = 0.0, e_gpu = 0.0;
    for (size_t i = 0; i < q.size(); ++i) {
        e_cpu = std::max(e_cpu, std::fabs(double(out_f[i] - out_ref[i])));
        e_gpu = std::max(e_gpu, std::fabs(double(out_m[i] - out_ref[i])));
    }
    *out_err = e_cpu;
    *out_merr = e_gpu;
    *out_red = tel.prefix_page_read_reduction_pct;
    for (uint32_t sid : seqs) esmc_kv_release_sequence(pool, sid);
    esmc_kv_pool_destroy(pool);
    return 0;
}

int run_gqa_case(uint32_t prefix_len, double* out_err, double* out_merr, double* out_red, double* out_gflops) {
    constexpr uint32_t kN = 32, kH = 8, kKVH = 2, kHD = 128, kTpp = 16;
    constexpr uint32_t kTail = 16;
    const uint32_t total = prefix_len + kTail;
    constexpr uint32_t kKVDim = kKVH * kHD;
    esmc_kv_pool_t* pool = nullptr;
    if (esmc_kv_pool_create(kKVDim, kTpp, 4096, &pool) != ESMC_OK) return 1;
    uint32_t root = 0;
    if (esmc_kv_create_sequence(pool, &root) != ESMC_OK) return 2;
    std::vector<float> k(kKVDim), v(kKVDim);
    for (uint32_t t = 0; t < prefix_len; ++t) {
        for (uint32_t d = 0; d < kKVDim; ++d) {
            k[d] = std::sin(static_cast<float>(t * 13u + d * 3u) * 0.017f);
            v[d] = std::cos(static_cast<float>(t * 11u + d * 5u) * 0.023f);
        }
        if (esmc_kv_append_token(pool, root, k.data(), v.data()) != ESMC_OK) return 3;
    }
    std::vector<uint32_t> seqs(kN, 0);
    seqs[0] = root;
    for (uint32_t i = 1; i < kN; ++i) {
        if (esmc_kv_fork_sequence(pool, root, &seqs[i]) != ESMC_OK) return 4;
    }
    for (uint32_t i = 0; i < kN; ++i) {
        for (uint32_t t = 0; t < kTail; ++t) {
            for (uint32_t d = 0; d < kKVDim; ++d) {
                k[d] = std::sin(static_cast<float>((i + 1u) * 19u + t * 7u + d) * 0.029f);
                v[d] = std::cos(static_cast<float>((i + 1u) * 23u + t * 5u + d) * 0.031f);
            }
            if (esmc_kv_append_token(pool, seqs[i], k.data(), v.data()) != ESMC_OK) return 5;
        }
    }
    std::vector<float> q(static_cast<size_t>(kN) * kH * kHD);
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(static_cast<float>(i) * 0.019f);
    std::vector<float> out_c(q.size()), out_m(q.size()), out_ref(q.size(), 0.0f);
    esmc_flash_telemetry_t tel{};
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kHD));
    if (esmc_flash_decode_gqa_batched(pool, seqs.data(), kN, kH, kKVH, kHD, q.data(), inv_sqrt_d, out_c.data(), &tel) != ESMC_OK) return 6;
    if (esmc_flash_decode_metal_gqa_batched(pool, seqs.data(), kN, kH, kKVH, kHD, q.data(), inv_sqrt_d, out_m.data(), nullptr) != ESMC_OK) return 7;
    if (out_gflops) {
        if (esmc_flash_decode_metal_mma_bench(pool, seqs.data(), kN, kH, kKVH, kHD, q.data(), inv_sqrt_d, 4u, 16u, out_m.data(), out_gflops) != ESMC_OK) return 7;
    }

    std::vector<float> kb(kKVDim), vb(kKVDim), scores(total);
    const uint32_t group = kH / kKVH;
    for (uint32_t p = 0; p < kN; ++p) {
        for (uint32_t h = 0; h < kH; ++h) {
            const float* qh = q.data() + (size_t(p) * kH + h) * kHD;
            const size_t kv_off = size_t(h / group) * kHD;
            float max_s = -std::numeric_limits<float>::infinity();
            for (uint32_t t = 0; t < total; ++t) {
                esmc_kv_read_token(pool, seqs[p], t, kb.data(), vb.data());
                float s = 0.0f;
                for (uint32_t d = 0; d < kHD; ++d) s += qh[d] * kb[kv_off + d];
                scores[t] = s * inv_sqrt_d;
                if (scores[t] > max_s) max_s = scores[t];
            }
            double denom = 0.0;
            for (uint32_t t = 0; t < total; ++t) {
                scores[t] = static_cast<float>(std::exp(double(scores[t] - max_s)));
                denom += scores[t];
            }
            float* dst = out_ref.data() + (size_t(p) * kH + h) * kHD;
            for (uint32_t t = 0; t < total; ++t) {
                esmc_kv_read_token(pool, seqs[p], t, kb.data(), vb.data());
                const float w = static_cast<float>(double(scores[t]) / denom);
                for (uint32_t d = 0; d < kHD; ++d) dst[d] += w * vb[kv_off + d];
            }
        }
    }
    double ec = 0.0, em = 0.0;
    for (size_t i = 0; i < q.size(); ++i) {
        ec = std::max(ec, std::fabs(double(out_c[i] - out_ref[i])));
        em = std::max(em, std::fabs(double(out_m[i] - out_ref[i])));
    }
    *out_err = ec;
    *out_merr = em;
    *out_red = tel.prefix_page_read_reduction_pct;
    for (uint32_t sid : seqs) esmc_kv_release_sequence(pool, sid);
    esmc_kv_pool_destroy(pool);
    return 0;
}

}

int test_flash_decode() {
    double e16 = 0.0, m16 = 0.0, r16 = 0.0;
    if (run_single_head(16u, 496u, 16u, &e16, &m16, &r16) != 0) return 1;
    if (e16 > 1e-5 || m16 > 2e-4 || r16 < 85.0) return 2;

    double e32 = 0.0, m32 = 0.0, r32 = 0.0;
    if (run_single_head(32u, 496u, 16u, &e32, &m32, &r32) != 0) return 3;
    if (e32 > 1e-5 || m32 > 2e-4 || r32 < 90.0) return 4;

    double e2k = 0.0, m2k = 0.0, r2k = 0.0;
    if (run_single_head(32u, 2032u, 16u, &e2k, &m2k, &r2k) != 0) return 4;
    if (e2k > 1e-5 || m2k > 2e-4 || r2k < 95.0) return 4;

    double e1 = 0.0, m1 = 0.0, r1 = 0.0;
    if (run_single_head(1u, 32u, 7u, &e1, &m1, &r1) != 0 || e1 > 1e-5 || m1 > 2e-4 || r1 != 0.0) return 5;

    double eg = 0.0, mg = 0.0, rg = 0.0, gf1k = 0.0;
    if (run_gqa_case(1008u, &eg, &mg, &rg, &gf1k) != 0) return 6;
    if (eg > 1e-5 || mg > 1e-3 || rg < 90.0) {
        std::fprintf(stderr, "FAIL: GQA-1k flash cpu=%.3e metal=%.3e red=%.2f%%\n", eg, mg, rg);
        return 7;
    }
    double eg2 = 0.0, mg2 = 0.0, rg2 = 0.0, gf2k = 0.0;
    if (run_gqa_case(2032u, &eg2, &mg2, &rg2, &gf2k) != 0) return 7;
    if (eg2 > 1e-5 || mg2 > 1e-3 || rg2 < 95.0) {
        std::fprintf(stderr, "FAIL: GQA-2k flash cpu=%.3e metal=%.3e red=%.2f%%\n", eg2, mg2, rg2);
        return 7;
    }
    if (esmc_flash_decode_batched(nullptr, nullptr, 0u, nullptr, 1.0f, nullptr, nullptr) == ESMC_OK) return 8;
    std::printf("  FlashDecode N32(cpu=%.2e metal=%.2e red=%.2f%%) GQA8:2-MMA(1k=%.1f GF/s err=%.2e | 2k=%.1f GF/s err=%.2e metal=%d)\n",
                e32, m32, r32, gf1k, mg, gf2k, mg2, esmc_metal_available());
    return 0;
}
