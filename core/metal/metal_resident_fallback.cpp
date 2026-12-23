#include "exact_smc_metal.h"
#include "exact_smc_gguf.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

void rmsnorm_cpu(const float* x, const float* w, float* y, size_t dim, float eps) {
    float ss = 0.0f;
    for (size_t i = 0; i < dim; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / float(dim) + eps);
    for (size_t i = 0; i < dim; ++i) y[i] = x[i] * inv * w[i];
}

}

struct esmc_metal_resident_layer_t {
    size_t dim = 0, kv_dim = 0, ffn_dim = 0;
    float eps = 1e-5f;
    std::vector<float> r1, r2;
    std::vector<uint8_t> wq, wk, wv, wg, wu, wd;
};

extern "C" esmc_status_t esmc_metal_resident_layer_create(
    size_t dim, size_t kv_dim, size_t ffn_dim, float rms_eps,
    const float* rms1_w, const float* rms2_w,
    const void* wq, const void* wk, const void* wv,
    const void* wg, const void* wu, const void* wd,
    esmc_metal_resident_layer_t** out_layer) {
    if (!out_layer || dim == 0 || kv_dim == 0 || ffn_dim == 0 ||
        (dim % 32u) != 0 || (ffn_dim % 32u) != 0 ||
        !rms1_w || !rms2_w || !wq || !wk || !wv || !wg || !wu || !wd) {
        return ESMC_ERR_INVALID_ARG;
    }
    const size_t qb = dim * (dim / 32u) * 34u;
    const size_t kvb = kv_dim * (dim / 32u) * 34u;
    const size_t fgb = ffn_dim * (dim / 32u) * 34u;
    const size_t fdb = dim * (ffn_dim / 32u) * 34u;
    auto* l = new esmc_metal_resident_layer_t();
    l->dim = dim; l->kv_dim = kv_dim; l->ffn_dim = ffn_dim; l->eps = rms_eps;
    l->r1.assign(rms1_w, rms1_w + dim); l->r2.assign(rms2_w, rms2_w + dim);
    l->wq.assign(static_cast<const uint8_t*>(wq), static_cast<const uint8_t*>(wq) + qb);
    l->wk.assign(static_cast<const uint8_t*>(wk), static_cast<const uint8_t*>(wk) + kvb);
    l->wv.assign(static_cast<const uint8_t*>(wv), static_cast<const uint8_t*>(wv) + kvb);
    l->wg.assign(static_cast<const uint8_t*>(wg), static_cast<const uint8_t*>(wg) + fgb);
    l->wu.assign(static_cast<const uint8_t*>(wu), static_cast<const uint8_t*>(wu) + fgb);
    l->wd.assign(static_cast<const uint8_t*>(wd), static_cast<const uint8_t*>(wd) + fdb);
    *out_layer = l;
    return ESMC_OK;
}

extern "C" void esmc_metal_resident_layer_destroy(esmc_metal_resident_layer_t* l) { delete l; }

extern "C" esmc_status_t esmc_metal_resident_layer_step(
    esmc_metal_resident_layer_t* l, const float* x, float* out_y, float* out_k, float* out_v) {
    if (!l || !x || !out_y) return ESMC_ERR_INVALID_ARG;
    std::vector<float> xn(l->dim), q(l->dim), k(l->kv_dim), v(l->kv_dim);
    std::vector<float> h1(l->dim), g(l->ffn_dim), u(l->ffn_dim), ffn(l->ffn_dim), dn(l->dim);
    rmsnorm_cpu(x, l->r1.data(), xn.data(), l->dim, l->eps);
    esmc_gemv_q8_0_mt(l->wq.data(), xn.data(), q.data(), l->dim, l->dim);
    esmc_gemv_q8_0_mt(l->wk.data(), xn.data(), k.data(), l->kv_dim, l->dim);
    esmc_gemv_q8_0_mt(l->wv.data(), xn.data(), v.data(), l->kv_dim, l->dim);
    for (size_t i = 0; i < l->dim; ++i) h1[i] = x[i] + q[i];
    rmsnorm_cpu(h1.data(), l->r2.data(), xn.data(), l->dim, l->eps);
    esmc_gemv_q8_0_mt(l->wg.data(), xn.data(), g.data(), l->ffn_dim, l->dim);
    esmc_gemv_q8_0_mt(l->wu.data(), xn.data(), u.data(), l->ffn_dim, l->dim);
    for (size_t i = 0; i < l->ffn_dim; ++i) ffn[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
    esmc_gemv_q8_0_mt(l->wd.data(), ffn.data(), dn.data(), l->dim, l->ffn_dim);
    for (size_t i = 0; i < l->dim; ++i) out_y[i] = h1[i] + dn[i];
    if (out_k) std::memcpy(out_k, k.data(), l->kv_dim * sizeof(float));
    if (out_v) std::memcpy(out_v, v.data(), l->kv_dim * sizeof(float));
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_metal_resident_layer_bench(
    esmc_metal_resident_layer_t* l, const float* x, float* out_y,
    uint32_t wu, uint32_t bi, double* out_avg_us) {
    if (!l || !x || !out_y || !out_avg_us || bi == 0) return ESMC_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < wu; ++i) esmc_metal_resident_layer_step(l, x, out_y, nullptr, nullptr);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < bi; ++i) esmc_metal_resident_layer_step(l, x, out_y, nullptr, nullptr);
    const auto t1 = std::chrono::steady_clock::now();
    *out_avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / bi;
    return ESMC_OK;
}
