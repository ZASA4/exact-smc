#ifndef EXACT_SMC_METAL_SMC_GRAPH_CPU_HPP
#define EXACT_SMC_METAL_SMC_GRAPH_CPU_HPP

#include "exact_smc_gguf.h"
#include "exact_smc_gpu_graph.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace esmc_smc_graph_cpu {

struct Layer {
    std::vector<float> r1, r2;
    std::vector<uint8_t> wq, wk, wv, wo, wg, wu, wd;
    std::vector<float> k_pool, v_pool;
};

struct State {
    esmc_smc_graph_cfg_t cfg{};
    std::vector<Layer> layers;
    std::vector<float> rms_final;
    std::vector<uint8_t> lm_head;
    std::vector<uint32_t> page_table;
    std::vector<uint32_t> pt_tmp;
    uint32_t prefix_pages_written = 0;
};

inline bool valid_cfg(const esmc_smc_graph_cfg_t* c) {
    return c && c->n_layers > 0 && c->max_particles > 0 && c->max_particles <= 32u &&
           c->dim > 0 && c->kv_dim > 0 && c->ffn_dim > 0 && c->vocab_size > 0 &&
           c->page_size > 0 && c->max_seq_pages > 0 && (c->dim % 32u) == 0 &&
           (c->ffn_dim % 32u) == 0 && c->head_dim > 0 && c->head_dim <= 128u &&
           c->n_heads > 0 && c->n_kv_heads > 0 && (c->n_heads % c->n_kv_heads) == 0 &&
           c->head_dim * c->n_heads == c->dim && c->head_dim * c->n_kv_heads == c->kv_dim;
}

inline void init(State& s, const esmc_smc_graph_cfg_t& c,
                 const esmc_gpu_graph_layer_t* layers,
                 const float* rms_final, const void* lm_head_q8) {
    s.cfg = c;
    const size_t qb = size_t(c.dim) * (c.dim / 32u) * 34u;
    const size_t kvb = size_t(c.kv_dim) * (c.dim / 32u) * 34u;
    const size_t fgb = size_t(c.ffn_dim) * (c.dim / 32u) * 34u;
    const size_t fdb = size_t(c.dim) * (c.ffn_dim / 32u) * 34u;
    const size_t lmb = size_t(c.vocab_size) * (c.dim / 32u) * 34u;
    const size_t pool_elems = size_t(c.max_particles) * c.max_seq_pages * c.page_size * c.kv_dim;
    auto cp = [](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        return std::vector<uint8_t>(b, b + n);
    };
    s.layers.resize(c.n_layers);
    for (uint32_t l = 0; l < c.n_layers; ++l) {
        const auto& src = layers[l]; auto& dst = s.layers[l];
        dst.r1.assign(src.rms_attn, src.rms_attn + c.dim);
        dst.r2.assign(src.rms_ffn, src.rms_ffn + c.dim);
        dst.wq = cp(src.w_q_q8, qb); dst.wk = cp(src.w_k_q8, kvb); dst.wv = cp(src.w_v_q8, kvb);
        dst.wo = cp(src.w_o_q8, qb); dst.wg = cp(src.w_gate_q8, fgb);
        dst.wu = cp(src.w_up_q8, fgb); dst.wd = cp(src.w_down_q8, fdb);
        dst.k_pool.assign(pool_elems, 0.0f); dst.v_pool.assign(pool_elems, 0.0f);
    }
    s.rms_final.assign(rms_final, rms_final + c.dim);
    s.lm_head = cp(lm_head_q8, lmb);
    s.page_table.resize(size_t(c.max_particles) * c.max_seq_pages);
    s.pt_tmp.resize(s.page_table.size());
    for (uint32_t p = 0; p < c.max_particles; ++p) {
        for (uint32_t pg = 0; pg < c.max_seq_pages; ++pg) {
            s.page_table[size_t(p) * c.max_seq_pages + pg] = p * c.max_seq_pages + pg;
        }
    }
}

inline void rmsnorm(const float* x, const float* w, float* y, size_t dim, float eps) {
    float ss = 0.0f;
    for (size_t i = 0; i < dim; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / float(dim) + eps);
    for (size_t i = 0; i < dim; ++i) y[i] = x[i] * inv * w[i];
}

inline void rope(float* vec, uint32_t nh, uint32_t hd, uint32_t pos, float theta) {
    const uint32_t half_d = hd / 2u;
    for (uint32_t h = 0; h < nh; ++h) {
        float* vh = vec + size_t(h) * hd;
        for (uint32_t i = 0; i < half_d; ++i) {
            const float ang = float(pos) * std::pow(theta, -float(2u * i) / float(hd));
            const float cs = std::cos(ang), sn = std::sin(ang);
            const float v0 = vh[2u * i], v1 = vh[2u * i + 1u];
            vh[2u * i] = v0 * cs - v1 * sn;
            vh[2u * i + 1u] = v0 * sn + v1 * cs;
        }
    }
}

inline esmc_status_t step_batch(
    State& s, const float* x_batch, uint32_t n_p, uint32_t pos,
    const uint64_t* mask_words, float* out_logits, float* out_logz) {
    const auto& c = s.cfg;
    if (!x_batch || !out_logits || n_p == 0 || n_p > c.max_particles ||
        pos >= c.max_seq_pages * c.page_size) return ESMC_ERR_INVALID_ARG;
    const uint32_t grp = c.n_heads / c.n_kv_heads;
    const float isd = 1.0f / std::sqrt(float(c.head_dim));
    std::vector<float> h(c.dim), xn(c.dim), q(c.dim), k(c.kv_dim), v(c.kv_dim);
    std::vector<float> attn(c.dim), o(c.dim), h1(c.dim), gate(c.ffn_dim), up(c.ffn_dim), ffn(c.ffn_dim), dn(c.dim);
    for (uint32_t p = 0; p < n_p; ++p) {
        std::memcpy(h.data(), x_batch + size_t(p) * c.dim, c.dim * sizeof(float));
        for (uint32_t l = 0; l < c.n_layers; ++l) {
            auto& ly = s.layers[l];
            rmsnorm(h.data(), ly.r1.data(), xn.data(), c.dim, c.rms_eps);
            esmc_gemv_q8_0_scalar(ly.wq.data(), xn.data(), q.data(), c.dim, c.dim);
            esmc_gemv_q8_0_scalar(ly.wk.data(), xn.data(), k.data(), c.kv_dim, c.dim);
            esmc_gemv_q8_0_scalar(ly.wv.data(), xn.data(), v.data(), c.kv_dim, c.dim);
            rope(q.data(), c.n_heads, c.head_dim, pos, c.rope_theta);
            rope(k.data(), c.n_kv_heads, c.head_dim, pos, c.rope_theta);
            const uint32_t pp = s.page_table[size_t(p) * c.max_seq_pages + (pos / c.page_size)];
            const size_t poff = (size_t(pp) * c.page_size + (pos % c.page_size)) * c.kv_dim;
            std::memcpy(ly.k_pool.data() + poff, k.data(), c.kv_dim * sizeof(float));
            std::memcpy(ly.v_pool.data() + poff, v.data(), c.kv_dim * sizeof(float));
            for (uint32_t hd = 0; hd < c.n_heads; ++hd) {
                const uint32_t kvh = hd / grp;
                const float* qh = q.data() + size_t(hd) * c.head_dim;
                float* oa = attn.data() + size_t(hd) * c.head_dim;
                std::vector<float> sc(pos + 1u);
                float mx = -std::numeric_limits<float>::infinity();
                for (uint32_t t = 0; t <= pos; ++t) {
                    const uint32_t tp = s.page_table[size_t(p) * c.max_seq_pages + (t / c.page_size)];
                    const float* kh = ly.k_pool.data() + (size_t(tp) * c.page_size + (t % c.page_size)) * c.kv_dim + size_t(kvh) * c.head_dim;
                    float sv = 0.0f;
                    for (uint32_t d = 0; d < c.head_dim; ++d) sv += qh[d] * kh[d];
                    sc[t] = sv * isd; mx = std::max(mx, sc[t]);
                }
                double den = 0.0;
                for (uint32_t t = 0; t <= pos; ++t) { sc[t] = std::exp(sc[t] - mx); den += sc[t]; }
                std::fill(oa, oa + c.head_dim, 0.0f);
                for (uint32_t t = 0; t <= pos; ++t) {
                    const uint32_t tp = s.page_table[size_t(p) * c.max_seq_pages + (t / c.page_size)];
                    const float* vh = ly.v_pool.data() + (size_t(tp) * c.page_size + (t % c.page_size)) * c.kv_dim + size_t(kvh) * c.head_dim;
                    const float w = float(double(sc[t]) / den);
                    for (uint32_t d = 0; d < c.head_dim; ++d) oa[d] += w * vh[d];
                }
            }
            esmc_gemv_q8_0_scalar(ly.wo.data(), attn.data(), o.data(), c.dim, c.dim);
            for (uint32_t i = 0; i < c.dim; ++i) h1[i] = h[i] + o[i];
            rmsnorm(h1.data(), ly.r2.data(), xn.data(), c.dim, c.rms_eps);
            esmc_gemv_q8_0_scalar(ly.wg.data(), xn.data(), gate.data(), c.ffn_dim, c.dim);
            esmc_gemv_q8_0_scalar(ly.wu.data(), xn.data(), up.data(), c.ffn_dim, c.dim);
            for (uint32_t i = 0; i < c.ffn_dim; ++i) ffn[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
            esmc_gemv_q8_0_scalar(ly.wd.data(), ffn.data(), dn.data(), c.dim, c.ffn_dim);
            for (uint32_t i = 0; i < c.dim; ++i) h[i] = h1[i] + dn[i];
        }
        rmsnorm(h.data(), s.rms_final.data(), xn.data(), c.dim, c.rms_eps);
        float* row = out_logits + size_t(p) * c.vocab_size;
        esmc_gemv_q8_0_scalar(s.lm_head.data(), xn.data(), row, c.vocab_size, c.dim);
        double mx = -std::numeric_limits<double>::infinity();
        for (uint32_t i = 0; i < c.vocab_size; ++i) {
            const bool ok = !mask_words || (((mask_words[i >> 6] >> (i & 63u)) & 1ULL) != 0ULL);
            row[i] = ok ? row[i] : -std::numeric_limits<float>::infinity();
            if (ok) mx = std::max(mx, double(row[i]));
        }
        double se = 0.0;
        for (uint32_t i = 0; i < c.vocab_size; ++i) if (std::isfinite(row[i])) se += std::exp(double(row[i]) - mx);
        if (out_logz) out_logz[p] = (std::isfinite(mx) && se > 0.0) ? float(mx + std::log(se)) : -std::numeric_limits<float>::infinity();
    }
    if (pos / c.page_size + 1u > s.prefix_pages_written) s.prefix_pages_written = pos / c.page_size + 1u;
    return ESMC_OK;
}

inline esmc_status_t resample(State& s, const uint32_t* anc, uint32_t n_p, uint64_t* out_bytes) {
    if (!anc || n_p == 0 || n_p > s.cfg.max_particles) return ESMC_ERR_INVALID_ARG;
    for (uint32_t p = 0; p < n_p; ++p) if (anc[p] >= n_p) return ESMC_ERR_INVALID_ARG;
    const uint32_t mp = s.cfg.max_seq_pages;
    const uint32_t pref = std::min(mp, s.prefix_pages_written);
    for (uint32_t p = 0; p < n_p; ++p) {
        for (uint32_t pg = 0; pg < pref; ++pg) {
            s.pt_tmp[size_t(p) * mp + pg] = s.page_table[size_t(anc[p]) * mp + pg];
        }
        for (uint32_t pg = pref; pg < mp; ++pg) {
            s.pt_tmp[size_t(p) * mp + pg] = p * mp + pg;
        }
    }
    std::memcpy(s.page_table.data(), s.pt_tmp.data(), size_t(n_p) * mp * sizeof(uint32_t));
    if (out_bytes) *out_bytes = 0u;
    return ESMC_OK;
}

}

#endif
