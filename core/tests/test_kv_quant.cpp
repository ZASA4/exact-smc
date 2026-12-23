#include "exact_smc_kv_quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return den > 0.0 ? (dot / den) : 0.0;
}

int test_mode(esmc_kv_quant_mode_t mode, double min_ratio, double min_cos, double* out_ratio, double* out_cos) {
    constexpr uint32_t kDim = 128, kTpp = 16, kSinks = 4, kSeqLen = 256, kParticles = 32;
    esmc_kv_quant_pool_t* pool = nullptr;
    if (esmc_kv_quant_pool_create(mode, kDim, kTpp, kSinks, 1024, &pool) != ESMC_OK) return 1;
    uint32_t root = 0;
    if (esmc_kv_quant_create_sequence(pool, &root) != ESMC_OK) return 2;

    std::vector<float> all_k(static_cast<size_t>(kSeqLen) * kDim);
    std::vector<float> all_v(static_cast<size_t>(kSeqLen) * kDim);
    std::vector<float> q(kDim, 0.0f);
    for (uint32_t d = 0; d < kDim; ++d) q[d] = std::cos(float(d) * 0.13f);

    for (uint32_t t = 0; t < kSeqLen; ++t) {
        float* k = all_k.data() + size_t(t) * kDim;
        float* v = all_v.data() + size_t(t) * kDim;
        for (uint32_t d = 0; d < kDim; ++d) {
            k[d] = std::sin(float(t * 7u + d * 3u) * 0.041f);
            v[d] = std::cos(float(t * 5u + d * 11u) * 0.037f);
            if (t == 0u) k[d] = q[d] * 15.0f;
        }
        if (esmc_kv_quant_append_token(pool, root, k, v) != ESMC_OK) return 3;
    }

    std::vector<uint32_t> seqs(kParticles, 0), anc(kParticles, 0);
    seqs[0] = root;
    for (uint32_t i = 1; i < kParticles; ++i) {
        if (esmc_kv_quant_fork_sequence(pool, root, &seqs[i]) != ESMC_OK) return 4;
    }
    for (uint32_t i = 0; i < kParticles; ++i) anc[i] = (i * 5u) % kParticles;
    if (esmc_kv_quant_apply_resampling(pool, seqs.data(), anc.data(), kParticles) != ESMC_OK) return 5;

    esmc_kv_quant_stats_t st{};
    if (esmc_kv_quant_get_stats(pool, &st) != ESMC_OK) return 6;
    if (st.zero_copy_bytes_copied != 0u || st.cow_bytes_copied != 0u) return 7;
    if (st.compression_ratio < min_ratio) {
        std::fprintf(stderr, "FAIL: kv quant mode=%d ratio=%.3f < %.3f\n", int(mode), st.compression_ratio, min_ratio);
        return 8;
    }

    const float inv_sqrt_d = 1.0f / std::sqrt(float(kDim));
    std::vector<float> qb(kParticles * kDim), out_q(kParticles * kDim);
    for (uint32_t p = 0; p < kParticles; ++p) std::copy(q.begin(), q.end(), qb.begin() + p * kDim);
    if (esmc_flash_decode_quant_kv(pool, seqs.data(), kParticles, qb.data(), inv_sqrt_d, out_q.data()) != ESMC_OK) return 9;

    std::vector<float> ref(kDim, 0.0f), scores(kSeqLen, 0.0f);
    float max_s = -std::numeric_limits<float>::infinity();
    for (uint32_t t = 0; t < kSeqLen; ++t) {
        float s = 0.0f;
        for (uint32_t d = 0; d < kDim; ++d) s += q[d] * all_k[size_t(t) * kDim + d];
        scores[t] = s * inv_sqrt_d;
        max_s = std::max(max_s, scores[t]);
    }
    double denom = 0.0;
    for (uint32_t t = 0; t < kSeqLen; ++t) { scores[t] = std::exp(scores[t] - max_s); denom += scores[t]; }
    for (uint32_t t = 0; t < kSeqLen; ++t) {
        const float w = float(double(scores[t]) / denom);
        for (uint32_t d = 0; d < kDim; ++d) ref[d] += w * all_v[size_t(t) * kDim + d];
    }

    std::vector<float> p0(out_q.begin(), out_q.begin() + kDim);
    const double cos = cosine_sim(ref, p0);
    if (cos < min_cos) {
        std::fprintf(stderr, "FAIL: kv quant mode=%d cosine=%.6f < %.6f\n", int(mode), cos, min_cos);
        return 10;
    }
    *out_ratio = st.compression_ratio;
    *out_cos = cos;

    for (uint32_t sid : seqs) esmc_kv_quant_release_sequence(pool, sid);
    esmc_kv_quant_pool_destroy(pool);
    return 0;
}

}

int test_kv_quant() {
    double r8 = 0.0, c8 = 0.0, r4 = 0.0, c4 = 0.0;
    if (test_mode(ESMC_KV_Q8_0, 3.5, 0.999, &r8, &c8) != 0) return 1;
    if (test_mode(ESMC_KV_Q4_0, 6.0, 0.99, &r4, &c4) != 0) return 2;
    std::printf("  QuantKV Q8_0(ratio=%.2fx cos=%.6f) Q4_0(ratio=%.2fx cos=%.6f) zero_copy=0B\n", r8, c8, r4, c4);
    return 0;
}
