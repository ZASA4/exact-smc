#include "exact_smc_gpu_graph.h"
#include "metal_gpu_graph_cpu.hpp"
#include "metal_gpu_graph_shaders.h"
#include "metal_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

struct GraphPsos {
    bool ready = false;
    id<MTLComputePipelineState> rms = nil, gemv = nil, rope_kv = nil;
    id<MTLComputePipelineState> attn = nil, add = nil, swiglu = nil, logit_lz = nil;
};

GraphPsos& get_graph_psos() {
    static GraphPsos ps;
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto& rt = esmc_metal_internal::get_runtime();
        if (!rt.available) return;
        @autoreleasepool {
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:esmc_metal_shaders::kGpuGraphMslSource];
            id<MTLLibrary> lib = [rt.device newLibraryWithSource:src options:nil error:&err];
            if (!lib || err) return;
            auto load = [&](NSString* n, __strong id<MTLComputePipelineState>& out) {
                id<MTLFunction> fn = [lib newFunctionWithName:n];
                if (!fn) return false;
                out = [rt.device newComputePipelineStateWithFunction:fn error:&err];
                return out != nil && err == nil;
            };
            ps.ready = load(@"graph_rmsnorm", ps.rms) && load(@"graph_q8_gemv", ps.gemv) &&
                       load(@"graph_rope_kv_append", ps.rope_kv) && load(@"graph_gqa_attn", ps.attn) &&
                       load(@"graph_residual_add", ps.add) && load(@"graph_swiglu_mul", ps.swiglu) &&
                       load(@"graph_logit_mask_logz", ps.logit_lz);
        }
    });
    return ps;
}

struct GpuLayer {
    id<MTLBuffer> rms_attn = nil, rms_ffn = nil;
    id<MTLBuffer> wq = nil, wk = nil, wv = nil, wo = nil, wg = nil, wu = nil, wd = nil;
    id<MTLBuffer> k_cache = nil, v_cache = nil;
};

}

struct esmc_gpu_graph_t {
    esmc_gpu_graph_cfg_t cfg{};
    bool use_gpu = false;
    esmc_gpu_graph_cpu::CpuGraph cpu;
    std::vector<GpuLayer> layers;
    id<MTLBuffer> rms_final = nil, lm_head = nil;
    id<MTLBuffer> b_h[2]{nil, nil};
    id<MTLBuffer> b_xn = nil, b_q = nil, b_k = nil, b_v = nil, b_attn = nil, b_o = nil;
    id<MTLBuffer> b_h1 = nil, b_gate = nil, b_up = nil, b_ffn = nil, b_dn = nil;
    id<MTLBuffer> b_logits = nil, b_mask = nil, b_logz = nil;
    size_t mask_words_cap = 0;
};

extern "C" esmc_status_t esmc_gpu_graph_create(
    const esmc_gpu_graph_cfg_t* cfg, const esmc_gpu_graph_layer_t* layers,
    const float* rms_final, const void* lm_head_q8, esmc_gpu_graph_t** out_graph) {
    if (!cfg || !layers || !rms_final || !lm_head_q8 || !out_graph) return ESMC_ERR_INVALID_ARG;
    if (cfg->n_layers == 0 || cfg->dim == 0 || cfg->kv_dim == 0 || cfg->ffn_dim == 0 ||
        cfg->vocab_size == 0 || cfg->max_seq_len == 0 || (cfg->dim % 32u) != 0 ||
        (cfg->ffn_dim % 32u) != 0 || cfg->head_dim > 128u || cfg->n_heads == 0 ||
        cfg->n_kv_heads == 0 || (cfg->n_heads % cfg->n_kv_heads) != 0 ||
        cfg->head_dim * cfg->n_heads != cfg->dim || cfg->head_dim * cfg->n_kv_heads != cfg->kv_dim) {
        return ESMC_ERR_INVALID_ARG;
    }
    auto* g = new esmc_gpu_graph_t();
    g->cfg = *cfg;
    auto& rt = esmc_metal_internal::get_runtime();
    auto& ps = get_graph_psos();
    if (!rt.available || !ps.ready) {
        esmc_gpu_graph_cpu::init(g->cpu, *cfg, layers, rms_final, lm_head_q8);
        *out_graph = g;
        return ESMC_OK;
    }

    const size_t qb = size_t(cfg->dim) * (cfg->dim / 32u) * 34u;
    const size_t kvb = size_t(cfg->kv_dim) * (cfg->dim / 32u) * 34u;
    const size_t fgb = size_t(cfg->ffn_dim) * (cfg->dim / 32u) * 34u;
    const size_t fdb = size_t(cfg->dim) * (cfg->ffn_dim / 32u) * 34u;
    const size_t lmb = size_t(cfg->vocab_size) * (cfg->dim / 32u) * 34u;
    const size_t cache_bytes = size_t(cfg->max_seq_len) * cfg->kv_dim * sizeof(float);
    const size_t mwords = (size_t(cfg->vocab_size) + 63u) / 64u;

    g->mask_words_cap = mwords;
    g->layers.resize(cfg->n_layers);

    @autoreleasepool {
        const MTLResourceOptions o = MTLResourceStorageModeShared;
        auto mk = [&](size_t n, const void* src) -> id<MTLBuffer> {
            id<MTLBuffer> b = [rt.device newBufferWithLength:std::max<size_t>(64, n) options:o];
            if (b && src && n > 0) std::memcpy([b contents], src, n);
            else if (b) std::memset([b contents], 0, std::max<size_t>(64, n));
            return b;
        };
        for (uint32_t l = 0; l < cfg->n_layers; ++l) {
            const auto& s = layers[l];
            auto& d = g->layers[l];
            d.rms_attn = mk(cfg->dim * 4u, s.rms_attn); d.rms_ffn = mk(cfg->dim * 4u, s.rms_ffn);
            d.wq = mk(qb, s.w_q_q8); d.wk = mk(kvb, s.w_k_q8); d.wv = mk(kvb, s.w_v_q8);
            d.wo = mk(qb, s.w_o_q8); d.wg = mk(fgb, s.w_gate_q8); d.wu = mk(fgb, s.w_up_q8);
            d.wd = mk(fdb, s.w_down_q8);
            d.k_cache = mk(cache_bytes, nullptr); d.v_cache = mk(cache_bytes, nullptr);
            if (!d.rms_attn || !d.rms_ffn || !d.wq || !d.wk || !d.wv || !d.wo ||
                !d.wg || !d.wu || !d.wd || !d.k_cache || !d.v_cache) {
                delete g; return ESMC_ERR_OUT_OF_MEMORY;
            }
        }
        g->rms_final = mk(cfg->dim * 4u, rms_final);
        g->lm_head = mk(lmb, lm_head_q8);
        g->b_h[0] = mk(cfg->dim * 4u, nullptr); g->b_h[1] = mk(cfg->dim * 4u, nullptr);
        g->b_xn = mk(cfg->dim * 4u, nullptr); g->b_q = mk(cfg->dim * 4u, nullptr);
        g->b_k = mk(cfg->kv_dim * 4u, nullptr); g->b_v = mk(cfg->kv_dim * 4u, nullptr);
        g->b_attn = mk(cfg->dim * 4u, nullptr); g->b_o = mk(cfg->dim * 4u, nullptr);
        g->b_h1 = mk(cfg->dim * 4u, nullptr); g->b_gate = mk(cfg->ffn_dim * 4u, nullptr);
        g->b_up = mk(cfg->ffn_dim * 4u, nullptr); g->b_ffn = mk(cfg->ffn_dim * 4u, nullptr);
        g->b_dn = mk(cfg->dim * 4u, nullptr);
        g->b_logits = mk(size_t(cfg->vocab_size) * 4u, nullptr);
        g->b_mask = mk(mwords * 8u, nullptr);
        g->b_logz = mk(64u, nullptr);
        g->use_gpu = true;
    }
    *out_graph = g;
    return ESMC_OK;
}

extern "C" void esmc_gpu_graph_destroy(esmc_gpu_graph_t* g) { delete g; }

extern "C" esmc_status_t esmc_gpu_graph_reset_kv(esmc_gpu_graph_t* g) {
    if (!g) return ESMC_ERR_INVALID_ARG;
    if (!g->use_gpu) { esmc_gpu_graph_cpu::reset_kv(g->cpu); return ESMC_OK; }
    const size_t n = size_t(g->cfg.max_seq_len) * g->cfg.kv_dim * sizeof(float);
    for (auto& l : g->layers) {
        std::memset([l.k_cache contents], 0, n);
        std::memset([l.v_cache contents], 0, n);
    }
    return ESMC_OK;
}

namespace {
esmc_status_t run_graph_impl(
    esmc_gpu_graph_t* g, const float* x, uint32_t pos, const uint64_t* mask_words,
    uint32_t iters, float* out_logits, double* out_log_z, double* out_gpu_secs) {
    if (!g || !x || !out_logits || pos >= g->cfg.max_seq_len || iters == 0) return ESMC_ERR_INVALID_ARG;
    const auto& c = g->cfg;
    std::memcpy([g->b_h[0] contents], x, c.dim * sizeof(float));
    if (mask_words) std::memcpy([g->b_mask contents], mask_words, g->mask_words_cap * sizeof(uint64_t));

    auto& rt = esmc_metal_internal::get_runtime();
    auto& ps = get_graph_psos();
    std::lock_guard<std::mutex> lk(rt.mu);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        const struct { uint32_t dim; float eps; } np{c.dim, c.rms_eps};
        const struct { uint32_t rows, blocks; } gp_q{c.dim, c.dim / 32u};
        const struct { uint32_t rows, blocks; } gp_kv{c.kv_dim, c.dim / 32u};
        const struct { uint32_t rows, blocks; } gp_fg{c.ffn_dim, c.dim / 32u};
        const struct { uint32_t rows, blocks; } gp_fd{c.dim, c.ffn_dim / 32u};
        const struct { uint32_t rows, blocks; } gp_lm{c.vocab_size, c.dim / 32u};
        const struct { uint32_t nh, nkvh, hd, pos; float theta; } rp{c.n_heads, c.n_kv_heads, c.head_dim, pos, c.rope_theta};
        const struct { uint32_t nh, nkvh, hd, sl; float isd; } ap{c.n_heads, c.n_kv_heads, c.head_dim, pos + 1u, 1.0f / std::sqrt(float(c.head_dim))};
        const struct { uint32_t vs, um; } lp{c.vocab_size, mask_words ? 1u : 0u};
        const uint32_t dim_u = c.dim, ffn_u = c.ffn_dim;
        const uint32_t rope_thr = std::max(c.n_heads, c.n_kv_heads) * (c.head_dim / 2u);
        const NSUInteger tg_d = std::min<NSUInteger>(64, dim_u), tg_f = std::min<NSUInteger>(64, ffn_u);

        auto gemv = [&](id<MTLBuffer> w, id<MTLBuffer> bx, id<MTLBuffer> by, const void* gp, uint32_t rows) {
            [enc setComputePipelineState:ps.gemv];
            [enc setBuffer:w offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
            [enc setBuffer:by offset:0 atIndex:2]; [enc setBytes:gp length:8 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        for (uint32_t it = 0; it < iters; ++it) {
            uint32_t cur = 0;
            for (uint32_t l = 0; l < c.n_layers; ++l) {
                auto& ly = g->layers[l];
                id<MTLBuffer> bh_in = g->b_h[cur];
                id<MTLBuffer> bh_out = g->b_h[cur ^ 1u];
                [enc setComputePipelineState:ps.rms];
                [enc setBuffer:bh_in offset:0 atIndex:0]; [enc setBuffer:ly.rms_attn offset:0 atIndex:1];
                [enc setBuffer:g->b_xn offset:0 atIndex:2]; [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                gemv(ly.wq, g->b_xn, g->b_q, &gp_q, c.dim);
                gemv(ly.wk, g->b_xn, g->b_k, &gp_kv, c.kv_dim);
                gemv(ly.wv, g->b_xn, g->b_v, &gp_kv, c.kv_dim);
                [enc setComputePipelineState:ps.rope_kv];
                [enc setBuffer:g->b_q offset:0 atIndex:0]; [enc setBuffer:g->b_k offset:0 atIndex:1];
                [enc setBuffer:g->b_v offset:0 atIndex:2]; [enc setBuffer:ly.k_cache offset:0 atIndex:3];
                [enc setBuffer:ly.v_cache offset:0 atIndex:4]; [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(rope_thr, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, rope_thr), 1, 1)];
                [enc setComputePipelineState:ps.attn];
                [enc setBuffer:g->b_q offset:0 atIndex:0]; [enc setBuffer:ly.k_cache offset:0 atIndex:1];
                [enc setBuffer:ly.v_cache offset:0 atIndex:2]; [enc setBuffer:g->b_attn offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(c.n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                gemv(ly.wo, g->b_attn, g->b_o, &gp_q, c.dim);
                [enc setComputePipelineState:ps.add];
                [enc setBuffer:bh_in offset:0 atIndex:0]; [enc setBuffer:g->b_o offset:0 atIndex:1];
                [enc setBuffer:g->b_h1 offset:0 atIndex:2]; [enc setBytes:&dim_u length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(dim_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_d, 1, 1)];
                [enc setComputePipelineState:ps.rms];
                [enc setBuffer:g->b_h1 offset:0 atIndex:0]; [enc setBuffer:ly.rms_ffn offset:0 atIndex:1];
                [enc setBuffer:g->b_xn offset:0 atIndex:2]; [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                gemv(ly.wg, g->b_xn, g->b_gate, &gp_fg, c.ffn_dim);
                gemv(ly.wu, g->b_xn, g->b_up, &gp_fg, c.ffn_dim);
                [enc setComputePipelineState:ps.swiglu];
                [enc setBuffer:g->b_gate offset:0 atIndex:0]; [enc setBuffer:g->b_up offset:0 atIndex:1];
                [enc setBuffer:g->b_ffn offset:0 atIndex:2]; [enc setBytes:&ffn_u length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(ffn_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_f, 1, 1)];
                gemv(ly.wd, g->b_ffn, g->b_dn, &gp_fd, c.dim);
                [enc setComputePipelineState:ps.add];
                [enc setBuffer:g->b_h1 offset:0 atIndex:0]; [enc setBuffer:g->b_dn offset:0 atIndex:1];
                [enc setBuffer:bh_out offset:0 atIndex:2]; [enc setBytes:&dim_u length:4 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(dim_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_d, 1, 1)];
                cur ^= 1u;
            }
            [enc setComputePipelineState:ps.rms];
            [enc setBuffer:g->b_h[cur] offset:0 atIndex:0]; [enc setBuffer:g->rms_final offset:0 atIndex:1];
            [enc setBuffer:g->b_xn offset:0 atIndex:2]; [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            gemv(g->lm_head, g->b_xn, g->b_logits, &gp_lm, c.vocab_size);
            [enc setComputePipelineState:ps.logit_lz];
            [enc setBuffer:g->b_logits offset:0 atIndex:0]; [enc setBuffer:g->b_mask offset:0 atIndex:1];
            [enc setBuffer:g->b_logz offset:0 atIndex:2]; [enc setBytes:&lp length:sizeof(lp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        const auto t0 = std::chrono::steady_clock::now();
        [cmd commit];
        [cmd waitUntilCompleted];
        const auto t1 = std::chrono::steady_clock::now();
        if ([cmd status] != MTLCommandBufferStatusCompleted) return ESMC_ERR_NUMERICAL;
        if (out_gpu_secs) {
            const double gdt = [cmd GPUEndTime] - [cmd GPUStartTime];
            *out_gpu_secs = (gdt > 0.0) ? gdt : std::chrono::duration<double>(t1 - t0).count();
        }
    }
    std::memcpy(out_logits, [g->b_logits contents], size_t(c.vocab_size) * sizeof(float));
    if (out_log_z) *out_log_z = double(*static_cast<const float*>([g->b_logz contents]));
    return ESMC_OK;
}
}

extern "C" esmc_status_t esmc_gpu_graph_step(
    esmc_gpu_graph_t* g, const float* x, uint32_t pos,
    const uint64_t* mask_words, float* out_logits, double* out_log_z) {
    if (!g) return ESMC_ERR_INVALID_ARG;
    if (!g->use_gpu) return esmc_gpu_graph_cpu::step(g->cpu, x, pos, mask_words, out_logits, out_log_z);
    return run_graph_impl(g, x, pos, mask_words, 1u, out_logits, out_log_z, nullptr);
}

extern "C" esmc_status_t esmc_gpu_graph_bench(
    esmc_gpu_graph_t* g, const float* x, uint32_t pos, const uint64_t* mask_words,
    uint32_t warmup_iters, uint32_t bench_iters, float* out_logits, double* out_log_z, double* out_avg_us) {
    if (!g || !out_avg_us || bench_iters == 0) return ESMC_ERR_INVALID_ARG;
    if (!g->use_gpu) return esmc_gpu_graph_cpu::bench(g->cpu, x, pos, mask_words, warmup_iters, bench_iters, out_logits, out_log_z, out_avg_us);
    if (warmup_iters > 0 && run_graph_impl(g, x, pos, mask_words, warmup_iters, out_logits, out_log_z, nullptr) != ESMC_OK) {
        return ESMC_ERR_NUMERICAL;
    }
    double secs = 0.0;
    const esmc_status_t rc = run_graph_impl(g, x, pos, mask_words, bench_iters, out_logits, out_log_z, &secs);
    if (rc == ESMC_OK) *out_avg_us = (secs * 1e6) / double(bench_iters);
    return rc;
}
