#include "exact_smc_gguf.h"
#include "exact_smc_gpu_graph.h"
#include "exact_smc_metal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

std::vector<uint8_t> make_q8_mat(size_t rows, size_t cols, uint32_t seed) {
    const size_t blocks = cols / 32u;
    std::vector<uint8_t> buf(rows * blocks * 34u, 0u);
    const uint16_t d = esmc_fp32_to_fp16(0.015625f);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < blocks; ++b) {
            uint8_t* p = buf.data() + (r * blocks + b) * 34u;
            std::memcpy(p, &d, 2);
            for (size_t i = 0; i < 32u; ++i) {
                const int v = static_cast<int>((seed * 131u + r * 37u + b * 17u + i * 7u) % 21u) - 10;
                p[2u + i] = static_cast<uint8_t>(static_cast<int8_t>(v));
            }
        }
    }
    return buf;
}

void ref_rmsnorm(const float* x, const float* w, float* y, size_t dim, float eps) {
    float ss = 0.0f;
    for (size_t i = 0; i < dim; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / float(dim) + eps);
    for (size_t i = 0; i < dim; ++i) y[i] = x[i] * inv * w[i];
}

void ref_rope(float* vec, uint32_t n_heads, uint32_t head_dim, uint32_t pos, float theta) {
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

struct RefLayer {
    std::vector<float> r1, r2, kc, vc;
    std::vector<uint8_t> wq, wk, wv, wo, wg, wu, wd;
};

void ref_step(const esmc_gpu_graph_cfg_t& c, std::vector<RefLayer>& layers,
              const std::vector<float>& rms_f, const std::vector<uint8_t>& lm,
              const float* x, uint32_t pos, const uint64_t* mask_words,
              float* out_logits, double* out_lz) {
    if (c.dim == 0u || c.kv_dim == 0u || c.head_dim == 0u || c.n_kv_heads == 0u) return;
    std::vector<float> h(x, x + c.dim), xn(c.dim), q(c.dim), k(c.kv_dim), v(c.kv_dim);
    std::vector<float> attn(c.dim), o(c.dim), h1(c.dim), gate(c.ffn_dim), up(c.ffn_dim), ffn(c.ffn_dim), dn(c.dim);
    const float isd = 1.0f / std::sqrt(float(c.head_dim));
    const uint32_t grp = c.n_heads / c.n_kv_heads;
    for (uint32_t l = 0; l < c.n_layers; ++l) {
        auto& ly = layers[l];
        ref_rmsnorm(h.data(), ly.r1.data(), xn.data(), c.dim, c.rms_eps);
        esmc_gemv_q8_0_scalar(ly.wq.data(), xn.data(), q.data(), c.dim, c.dim);
        esmc_gemv_q8_0_scalar(ly.wk.data(), xn.data(), k.data(), c.kv_dim, c.dim);
        esmc_gemv_q8_0_scalar(ly.wv.data(), xn.data(), v.data(), c.kv_dim, c.dim);
        ref_rope(q.data(), c.n_heads, c.head_dim, pos, c.rope_theta);
        ref_rope(k.data(), c.n_kv_heads, c.head_dim, pos, c.rope_theta);
        std::memcpy(ly.kc.data() + size_t(pos) * c.kv_dim, k.data(), c.kv_dim * sizeof(float));
        std::memcpy(ly.vc.data() + size_t(pos) * c.kv_dim, v.data(), c.kv_dim * sizeof(float));
        for (uint32_t hd = 0; hd < c.n_heads; ++hd) {
            const uint32_t kvh = hd / grp;
            const float* qh = q.data() + size_t(hd) * c.head_dim;
            float* oa = attn.data() + size_t(hd) * c.head_dim;
            std::vector<float> sc(pos + 1u);
            float mx = -std::numeric_limits<float>::infinity();
            for (uint32_t t = 0; t <= pos; ++t) {
                const float* kh = ly.kc.data() + size_t(t) * c.kv_dim + size_t(kvh) * c.head_dim;
                float s = 0.0f;
                for (uint32_t d = 0; d < c.head_dim; ++d) s += qh[d] * kh[d];
                sc[t] = s * isd;
                mx = std::max(mx, sc[t]);
            }
            double den = 0.0;
            for (uint32_t t = 0; t <= pos; ++t) { sc[t] = std::exp(sc[t] - mx); den += sc[t]; }
            std::fill(oa, oa + c.head_dim, 0.0f);
            for (uint32_t t = 0; t <= pos; ++t) {
                const float w = float(double(sc[t]) / den);
                const float* vh = ly.vc.data() + size_t(t) * c.kv_dim + size_t(kvh) * c.head_dim;
                for (uint32_t d = 0; d < c.head_dim; ++d) oa[d] += w * vh[d];
            }
        }
        esmc_gemv_q8_0_scalar(ly.wo.data(), attn.data(), o.data(), c.dim, c.dim);
        for (uint32_t i = 0; i < c.dim; ++i) h1[i] = h[i] + o[i];
        ref_rmsnorm(h1.data(), ly.r2.data(), xn.data(), c.dim, c.rms_eps);
        esmc_gemv_q8_0_scalar(ly.wg.data(), xn.data(), gate.data(), c.ffn_dim, c.dim);
        esmc_gemv_q8_0_scalar(ly.wu.data(), xn.data(), up.data(), c.ffn_dim, c.dim);
        for (uint32_t i = 0; i < c.ffn_dim; ++i) ffn[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
        esmc_gemv_q8_0_scalar(ly.wd.data(), ffn.data(), dn.data(), c.dim, c.ffn_dim);
        for (uint32_t i = 0; i < c.dim; ++i) h[i] = h1[i] + dn[i];
    }
    ref_rmsnorm(h.data(), rms_f.data(), xn.data(), c.dim, c.rms_eps);
    esmc_gemv_q8_0_scalar(lm.data(), xn.data(), out_logits, c.vocab_size, c.dim);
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
    *out_lz = mx + std::log(se);
}

}

int test_gpu_graph() {
    esmc_gpu_graph_cfg_t c{};
    c.n_layers = 4; c.dim = 128; c.kv_dim = 64; c.ffn_dim = 256;
    c.n_heads = 4; c.n_kv_heads = 2; c.head_dim = 32;
    c.vocab_size = 512; c.max_seq_len = 16; c.rms_eps = 1e-5f; c.rope_theta = 10000.0f;

    std::vector<RefLayer> ref_layers(c.n_layers);
    std::vector<esmc_gpu_graph_layer_t> gl(c.n_layers);
    for (uint32_t l = 0; l < c.n_layers; ++l) {
        auto& rl = ref_layers[l];
        rl.r1.assign(c.dim, 1.0f); rl.r2.assign(c.dim, 1.0f);
        for (uint32_t i = 0; i < c.dim; ++i) {
            rl.r1[i] = 0.85f + 0.002f * float((i + l) % 32u);
            rl.r2[i] = 0.90f + 0.002f * float((i + l * 3u) % 32u);
        }
        rl.wq = make_q8_mat(c.dim, c.dim, 1u + l * 7u);
        rl.wk = make_q8_mat(c.kv_dim, c.dim, 2u + l * 7u);
        rl.wv = make_q8_mat(c.kv_dim, c.dim, 3u + l * 7u);
        rl.wo = make_q8_mat(c.dim, c.dim, 4u + l * 7u);
        rl.wg = make_q8_mat(c.ffn_dim, c.dim, 5u + l * 7u);
        rl.wu = make_q8_mat(c.ffn_dim, c.dim, 6u + l * 7u);
        rl.wd = make_q8_mat(c.dim, c.ffn_dim, 7u + l * 7u);
        rl.kc.assign(size_t(c.max_seq_len) * c.kv_dim, 0.0f);
        rl.vc.assign(size_t(c.max_seq_len) * c.kv_dim, 0.0f);
        gl[l] = {rl.r1.data(), rl.r2.data(), rl.wq.data(), rl.wk.data(), rl.wv.data(),
                 rl.wo.data(), rl.wg.data(), rl.wu.data(), rl.wd.data()};
    }
    std::vector<float> rms_f(c.dim, 1.0f);
    std::vector<uint8_t> lm = make_q8_mat(c.vocab_size, c.dim, 99u);
    std::vector<uint64_t> mask(c.vocab_size / 64u, 0x55AA55AA55AA55AAULL);

    esmc_gpu_graph_t* g = nullptr;
    if (esmc_gpu_graph_create(&c, gl.data(), rms_f.data(), lm.data(), &g) != ESMC_OK) return 1;

    std::vector<float> x(c.dim), logits_g(c.vocab_size), logits_r(c.vocab_size);
    double max_err = 0.0, max_lz_err = 0.0;
    for (uint32_t pos = 0; pos < 4u; ++pos) {
        for (uint32_t i = 0; i < c.dim; ++i) x[i] = 0.1f * std::sin(float(pos * 19u + i) * 0.13f);
        double lz_g = 0.0, lz_r = 0.0;
        if (esmc_gpu_graph_step(g, x.data(), pos, mask.data(), logits_g.data(), &lz_g) != ESMC_OK) {
            esmc_gpu_graph_destroy(g); return 2;
        }
        ref_step(c, ref_layers, rms_f, lm, x.data(), pos, mask.data(), logits_r.data(), &lz_r);
        for (uint32_t i = 0; i < c.vocab_size; ++i) {
            const bool ok = ((mask[i >> 6] >> (i & 63u)) & 1ULL) != 0ULL;
            if (!ok) {
                if (std::isfinite(logits_g[i]) || logits_g[i] > 0.0f) { esmc_gpu_graph_destroy(g); return 3; }
                continue;
            }
            max_err = std::max(max_err, std::fabs(double(logits_g[i] - logits_r[i])));
        }
        max_lz_err = std::max(max_lz_err, std::fabs(lz_g - lz_r));
    }
    double gpu_us = 1.0, lz_b = 0.0;
    if (esmc_gpu_graph_bench(g, x.data(), 3u, mask.data(), 2u, 10u, logits_g.data(), &lz_b, &gpu_us) != ESMC_OK) {
        esmc_gpu_graph_destroy(g); return 4;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 4; ++i) ref_step(c, ref_layers, rms_f, lm, x.data(), 3u, mask.data(), logits_r.data(), &lz_b);
    const auto t1 = std::chrono::steady_clock::now();
    const double cpu_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 4.0;
    esmc_gpu_graph_destroy(g);

    if (max_err > 5e-4 || max_lz_err > 5e-4) {
        std::fprintf(stderr, "FAIL: GpuGraph4L logit_err=%.3e logz_err=%.3e\n", max_err, max_lz_err);
        return 5;
    }

    // N=16 particle GPU-resident paged KV + ancestor resampling parity test.
    esmc_smc_graph_cfg_t sc{c.n_layers, 16u, c.dim, c.kv_dim, c.ffn_dim, c.n_heads, c.n_kv_heads,
                            c.head_dim, c.vocab_size, 1u, 4u, c.rms_eps, c.rope_theta};
    esmc_smc_graph_t* sg = nullptr;
    if (esmc_smc_graph_create(&sc, gl.data(), rms_f.data(), lm.data(), &sg) != ESMC_OK) return 6;
    std::vector<float> xb(16u * c.dim), lg_b(16u * c.vocab_size), lz_b_vec(16u);
    for (uint32_t p = 0; p < 16u; ++p) {
        for (uint32_t i = 0; i < c.dim; ++i) xb[size_t(p) * c.dim + i] = 0.08f * std::sin(float(p * 11u + i) * 0.17f);
    }
    if (esmc_smc_graph_step_batch(sg, xb.data(), 16u, 0u, mask.data(), lg_b.data(), lz_b_vec.data()) != ESMC_OK) {
        esmc_smc_graph_destroy(sg); return 7;
    }
    uint32_t anc[16];
    for (uint32_t p = 0; p < 16u; ++p) anc[p] = p % 4u;
    uint64_t kv_copied = 999u;
    if (esmc_smc_graph_resample_ancestors(sg, anc, 16u, &kv_copied) != ESMC_OK || kv_copied != 0u) {
        esmc_smc_graph_destroy(sg); return 8;
    }
    // Particles p=0 and p=4 share ancestor 0 at pos=0 and get private page at pos=1.
    std::vector<float> xb_eq(16u * c.dim);
    for (uint32_t p = 0; p < 16u; ++p) std::memcpy(xb_eq.data() + size_t(p) * c.dim, xb.data(), c.dim * sizeof(float));
    if (esmc_smc_graph_step_batch(sg, xb_eq.data(), 16u, 1u, mask.data(), lg_b.data(), lz_b_vec.data()) != ESMC_OK) {
        esmc_smc_graph_destroy(sg); return 9;
    }
    double batch_err = 0.0;
    for (uint32_t i = 0; i < c.vocab_size; ++i) {
        if (std::isfinite(lg_b[i])) batch_err = std::max(batch_err, std::fabs(double(lg_b[i] - lg_b[4u * c.vocab_size + i])));
    }
    // Verify particle 0 against independent CPU reference at pos=0,1.
    for (auto& rl : ref_layers) {
        std::fill(rl.kc.begin(), rl.kc.end(), 0.0f);
        std::fill(rl.vc.begin(), rl.vc.end(), 0.0f);
    }
    double lz_r0 = 0.0;
    ref_step(c, ref_layers, rms_f, lm, xb.data(), 0u, mask.data(), logits_r.data(), &lz_r0);
    ref_step(c, ref_layers, rms_f, lm, xb_eq.data(), 1u, mask.data(), logits_r.data(), &lz_r0);
    for (uint32_t i = 0; i < c.vocab_size; ++i) {
        if (std::isfinite(logits_r[i])) batch_err = std::max(batch_err, std::fabs(double(lg_b[i] - logits_r[i])));
    }
    esmc_smc_graph_destroy(sg);
    if (batch_err > 5e-4) {
        std::fprintf(stderr, "FAIL: SMC16p batch_err=%.3e\n", batch_err);
        return 11;
    }

    std::printf("  GpuGraph4L(1-CmdBuf+Mask+logZ): err=%.2e logz_err=%.2e speedup=%.2fx (gpu=%.1fus cpu=%.1fus metal=%d) SMC16p(err=%.2e zc=0B)\n",
                max_err, max_lz_err, (gpu_us > 0.0 ? cpu_us / gpu_us : 1.0), gpu_us, cpu_us, esmc_metal_available(), batch_err);
    return 0;
}
