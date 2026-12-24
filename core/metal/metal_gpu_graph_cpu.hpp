#ifndef EXACT_SMC_METAL_GPU_GRAPH_CPU_HPP
#define EXACT_SMC_METAL_GPU_GRAPH_CPU_HPP

#include "exact_smc_gguf.h"
#include "exact_smc_gpu_graph.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace esmc_gpu_graph_cpu {

struct CpuLayer {
    std::vector<float> rms_attn, rms_ffn;
    std::vector<uint8_t> wq, wk, wv, wo, wg, wu, wd;
    std::vector<float> k_cache, v_cache;
};

struct CpuGraph {
    esmc_gpu_graph_cfg_t cfg{};
    std::vector<CpuLayer> layers;
    std::vector<float> rms_final;
    std::vector<uint8_t> lm_head;
};

inline void rmsnorm(const float* x, const float* w, float* y, size_t dim, float eps) {
    float ss = 0.0f;
    for (size_t i = 0; i < dim; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / float(dim) + eps);
    for (size_t i = 0; i < dim; ++i) y[i] = x[i] * inv * w[i];
}

inline void rope(float* vec, uint32_t n_heads, uint32_t head_dim, uint32_t pos, float theta) {
    const uint32_t half_d = head_dim / 2u;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float* vh = vec + size_t(h) * head_dim;
        for (uint32_t i = 0; i < half_d; ++i) {
            const float ang = float(pos) * std::pow(theta, -float(2u * i) / float(head_dim));
            const float c = std::cos(ang), s = std::sin(ang);
            const float v0 = vh[2u * i], v1 = vh[2u * i + 1u];
            vh[2u * i] = v0 * c - v1 * s;
            vh[2u * i + 1u] = v0 * s + v1 * c;
        }
    }
}

inline void init(CpuGraph& g, const esmc_gpu_graph_cfg_t& cfg,
                 const esmc_gpu_graph_layer_t* layers,
                 const float* rms_final, const void* lm_head_q8) {
    const size_t qb = size_t(cfg.dim) * (cfg.dim / 32u) * 34u;
    const size_t kvb = size_t(cfg.kv_dim) * (cfg.dim / 32u) * 34u;
    const size_t fgb = size_t(cfg.ffn_dim) * (cfg.dim / 32u) * 34u;
    const size_t fdb = size_t(cfg.dim) * (cfg.ffn_dim / 32u) * 34u;
    const size_t lmb = size_t(cfg.vocab_size) * (cfg.dim / 32u) * 34u;
    g.cfg = cfg;
    g.layers.resize(cfg.n_layers);
    auto cp = [](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        return std::vector<uint8_t>(b, b + n);
    };
    for (uint32_t l = 0; l < cfg.n_layers; ++l) {
        const auto& s = layers[l];
        auto& d = g.layers[l];
        d.rms_attn.assign(s.rms_attn, s.rms_attn + cfg.dim);
        d.rms_ffn.assign(s.rms_ffn, s.rms_ffn + cfg.dim);
        d.wq = cp(s.w_q_q8, qb); d.wk = cp(s.w_k_q8, kvb);
        d.wv = cp(s.w_v_q8, kvb); d.wo = cp(s.w_o_q8, qb);
        d.wg = cp(s.w_gate_q8, fgb); d.wu = cp(s.w_up_q8, fgb);
        d.wd = cp(s.w_down_q8, fdb);
        d.k_cache.assign(size_t(cfg.max_seq_len) * cfg.kv_dim, 0.0f);
        d.v_cache.assign(size_t(cfg.max_seq_len) * cfg.kv_dim, 0.0f);
    }
    g.rms_final.assign(rms_final, rms_final + cfg.dim);
    g.lm_head = cp(lm_head_q8, lmb);
}

inline void reset_kv(CpuGraph& g) {
    for (auto& l : g.layers) {
        std::fill(l.k_cache.begin(), l.k_cache.end(), 0.0f);
        std::fill(l.v_cache.begin(), l.v_cache.end(), 0.0f);
    }
}

inline esmc_status_t step(CpuGraph& g, const float* x, uint32_t pos,
                          const uint64_t* mask_words, float* out_logits, double* out_log_z) {
    const auto& c = g.cfg;
    if (!x || !out_logits || pos >= c.max_seq_len) return ESMC_ERR_INVALID_ARG;
    std::vector<float> h(x, x + c.dim), xn(c.dim), q(c.dim), k(c.kv_dim), v(c.kv_dim);
    std::vector<float> attn(c.dim), o(c.dim), h1(c.dim), gate(c.ffn_dim), up(c.ffn_dim), ffn(c.ffn_dim), dn(c.dim);
    const float inv_sd = 1.0f / std::sqrt(float(c.head_dim));
    const uint32_t group = c.n_heads / c.n_kv_heads;
    for (uint32_t l = 0; l < c.n_layers; ++l) {
        auto& ly = g.layers[l];
        rmsnorm(h.data(), ly.rms_attn.data(), xn.data(), c.dim, c.rms_eps);
        esmc_gemv_q8_0_mt(ly.wq.data(), xn.data(), q.data(), c.dim, c.dim);
        esmc_gemv_q8_0_mt(ly.wk.data(), xn.data(), k.data(), c.kv_dim, c.dim);
        esmc_gemv_q8_0_mt(ly.wv.data(), xn.data(), v.data(), c.kv_dim, c.dim);
        rope(q.data(), c.n_heads, c.head_dim, pos, c.rope_theta);
        rope(k.data(), c.n_kv_heads, c.head_dim, pos, c.rope_theta);
        std::memcpy(ly.k_cache.data() + size_t(pos) * c.kv_dim, k.data(), c.kv_dim * sizeof(float));
        std::memcpy(ly.v_cache.data() + size_t(pos) * c.kv_dim, v.data(), c.kv_dim * sizeof(float));
        for (uint32_t hd = 0; hd < c.n_heads; ++hd) {
            const uint32_t kvh = hd / group;
            const float* qh = q.data() + size_t(hd) * c.head_dim;
            float* oa = attn.data() + size_t(hd) * c.head_dim;
            std::vector<float> sc(pos + 1u);
            float mx = -std::numeric_limits<float>::infinity();
            for (uint32_t t = 0; t <= pos; ++t) {
                const float* kh = ly.k_cache.data() + size_t(t) * c.kv_dim + size_t(kvh) * c.head_dim;
                float s = 0.0f;
                for (uint32_t d = 0; d < c.head_dim; ++d) s += qh[d] * kh[d];
                sc[t] = s * inv_sd; mx = std::max(mx, sc[t]);
            }
            double den = 0.0;
            for (uint32_t t = 0; t <= pos; ++t) { sc[t] = std::exp(sc[t] - mx); den += sc[t]; }
            std::fill(oa, oa + c.head_dim, 0.0f);
            for (uint32_t t = 0; t <= pos; ++t) {
                const float w = float(double(sc[t]) / den);
                const float* vh = ly.v_cache.data() + size_t(t) * c.kv_dim + size_t(kvh) * c.head_dim;
                for (uint32_t d = 0; d < c.head_dim; ++d) oa[d] += w * vh[d];
            }
        }
        esmc_gemv_q8_0_mt(ly.wo.data(), attn.data(), o.data(), c.dim, c.dim);
        for (uint32_t i = 0; i < c.dim; ++i) h1[i] = h[i] + o[i];
        rmsnorm(h1.data(), ly.rms_ffn.data(), xn.data(), c.dim, c.rms_eps);
        esmc_gemv_q8_0_mt(ly.wg.data(), xn.data(), gate.data(), c.ffn_dim, c.dim);
        esmc_gemv_q8_0_mt(ly.wu.data(), xn.data(), up.data(), c.ffn_dim, c.dim);
        for (uint32_t i = 0; i < c.ffn_dim; ++i) ffn[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
        esmc_gemv_q8_0_mt(ly.wd.data(), ffn.data(), dn.data(), c.dim, c.ffn_dim);
        for (uint32_t i = 0; i < c.dim; ++i) h[i] = h1[i] + dn[i];
    }
    rmsnorm(h.data(), g.rms_final.data(), xn.data(), c.dim, c.rms_eps);
    esmc_gemv_q8_0_mt(g.lm_head.data(), xn.data(), out_logits, c.vocab_size, c.dim);
    double mx = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < c.vocab_size; ++i) {
        const bool ok = !mask_words || (((mask_words[i >> 6] >> (i & 63u)) & 1ULL) != 0ULL);
        out_logits[i] = ok ? out_logits[i] : -std::numeric_limits<float>::infinity();
        if (ok) mx = std::max(mx, double(out_logits[i]));
    }
    double se = 0.0;
    for (uint32_t i = 0; i < c.vocab_size; ++i) {
        if (std::isfinite(out_logits[i])) se += std::exp(double(out_logits[i]) - mx);
    }
    if (out_log_z) *out_log_z = (std::isfinite(mx) && se > 0.0) ? (mx + std::log(se)) : -std::numeric_limits<double>::infinity();
    return ESMC_OK;
}

inline esmc_status_t bench(CpuGraph& g, const float* x, uint32_t pos, const uint64_t* mask_words,
                           uint32_t warmup, uint32_t iters, float* out_logits, double* out_lz, double* out_us) {
    if (!out_us || iters == 0) return ESMC_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < warmup; ++i) {
        const esmc_status_t rc = step(g, x, pos, mask_words, out_logits, out_lz);
        if (rc != ESMC_OK) return rc;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        const esmc_status_t rc = step(g, x, pos, mask_words, out_logits, out_lz);
        if (rc != ESMC_OK) return rc;
    }
    const auto t1 = std::chrono::steady_clock::now();
    *out_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
    return ESMC_OK;
}

}

#endif
