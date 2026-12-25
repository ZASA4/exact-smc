#include "exact_smc_gpu_graph.h"
#include "metal_internal.hpp"
#include "metal_smc_graph_cpu.hpp"
#include "metal_smc_graph_shaders.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

struct SmcGraphPsos {
    bool ready = false;
    id<MTLComputePipelineState> rms = nil, gemm = nil, rope_kv = nil;
    id<MTLComputePipelineState> attn = nil, add = nil, swiglu = nil, logit_lz = nil, remap = nil;
};

SmcGraphPsos& get_smc_psos() {
    static SmcGraphPsos ps;
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto& rt = esmc_metal_internal::get_runtime();
        if (!rt.available) return;
        @autoreleasepool {
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:esmc_metal_shaders::kSmcGraphMslSource];
            id<MTLLibrary> lib = [rt.device newLibraryWithSource:src options:nil error:&err];
            if (!lib || err) return;
            auto load = [&](NSString* n, __strong id<MTLComputePipelineState>& out) {
                id<MTLFunction> fn = [lib newFunctionWithName:n];
                if (!fn) return false;
                out = [rt.device newComputePipelineStateWithFunction:fn error:&err];
                return out != nil && err == nil;
            };
            ps.ready = load(@"smc_rmsnorm_batch", ps.rms) && load(@"smc_q8_gemm_batch", ps.gemm) &&
                       load(@"smc_rope_paged_kv_append", ps.rope_kv) && load(@"smc_paged_gqa_attn", ps.attn) &&
                       load(@"smc_residual_add", ps.add) && load(@"smc_swiglu_mul", ps.swiglu) &&
                       load(@"smc_logit_mask_logz_batch", ps.logit_lz) && load(@"smc_ancestor_page_remap", ps.remap);
        }
    });
    return ps;
}

struct GpuSmcLayer {
    id<MTLBuffer> rms_attn = nil, rms_ffn = nil;
    id<MTLBuffer> wq = nil, wk = nil, wv = nil, wo = nil, wg = nil, wu = nil, wd = nil;
    id<MTLBuffer> k_pool = nil, v_pool = nil;
};

}

struct esmc_smc_graph_t {
    esmc_smc_graph_cfg_t cfg{};
    bool use_gpu = false;
    esmc_smc_graph_cpu::State cpu;
    std::vector<GpuSmcLayer> layers;
    id<MTLBuffer> rms_final = nil, lm_head = nil;
    id<MTLBuffer> b_pt[2]{nil, nil}, b_anc = nil;
    uint32_t pt_cur = 0;
    uint32_t prefix_pages_written = 0;
    id<MTLBuffer> b_h[2]{nil, nil}, b_xn = nil, b_q = nil, b_k = nil, b_v = nil;
    id<MTLBuffer> b_attn = nil, b_o = nil, b_h1 = nil, b_gate = nil, b_up = nil, b_ffn = nil, b_dn = nil;
    id<MTLBuffer> b_logits = nil, b_mask = nil, b_logz = nil;
    size_t mask_words_cap = 0;
};

extern "C" esmc_status_t esmc_smc_graph_create(
    const esmc_smc_graph_cfg_t* cfg, const esmc_gpu_graph_layer_t* layers,
    const float* rms_final, const void* lm_head_q8, esmc_smc_graph_t** out_graph) {
    if (!esmc_smc_graph_cpu::valid_cfg(cfg) || !layers || !rms_final || !lm_head_q8 || !out_graph) {
        return ESMC_ERR_INVALID_ARG;
    }
    auto* g = new esmc_smc_graph_t();
    g->cfg = *cfg;
    auto& rt = esmc_metal_internal::get_runtime();
    auto& ps = get_smc_psos();
    if (!rt.available || !ps.ready) {
        esmc_smc_graph_cpu::init(g->cpu, *cfg, layers, rms_final, lm_head_q8);
        *out_graph = g;
        return ESMC_OK;
    }
    const size_t N = cfg->max_particles;
    const size_t qb = size_t(cfg->dim) * (cfg->dim / 32u) * 34u;
    const size_t kvb = size_t(cfg->kv_dim) * (cfg->dim / 32u) * 34u;
    const size_t fgb = size_t(cfg->ffn_dim) * (cfg->dim / 32u) * 34u;
    const size_t fdb = size_t(cfg->dim) * (cfg->ffn_dim / 32u) * 34u;
    const size_t lmb = size_t(cfg->vocab_size) * (cfg->dim / 32u) * 34u;
    const size_t pool_bytes = N * cfg->max_seq_pages * cfg->page_size * cfg->kv_dim * sizeof(float);
    const size_t pt_bytes = N * cfg->max_seq_pages * sizeof(uint32_t);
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
            const auto& s = layers[l]; auto& d = g->layers[l];
            d.rms_attn = mk(cfg->dim * 4u, s.rms_attn); d.rms_ffn = mk(cfg->dim * 4u, s.rms_ffn);
            d.wq = mk(qb, s.w_q_q8); d.wk = mk(kvb, s.w_k_q8); d.wv = mk(kvb, s.w_v_q8);
            d.wo = mk(qb, s.w_o_q8); d.wg = mk(fgb, s.w_gate_q8); d.wu = mk(fgb, s.w_up_q8); d.wd = mk(fdb, s.w_down_q8);
            d.k_pool = mk(pool_bytes, nullptr); d.v_pool = mk(pool_bytes, nullptr);
            if (!d.rms_attn || !d.rms_ffn || !d.wq || !d.wk || !d.wv || !d.wo ||
                !d.wg || !d.wu || !d.wd || !d.k_pool || !d.v_pool) { delete g; return ESMC_ERR_OUT_OF_MEMORY; }
        }
        g->rms_final = mk(cfg->dim * 4u, rms_final); g->lm_head = mk(lmb, lm_head_q8);
        g->b_pt[0] = mk(pt_bytes, nullptr); g->b_pt[1] = mk(pt_bytes, nullptr); g->b_anc = mk(N * 4u, nullptr);
        auto* pt = static_cast<uint32_t*>([g->b_pt[0] contents]);
        for (uint32_t i = 0; i < uint32_t(N * cfg->max_seq_pages); ++i) pt[i] = i;
        g->b_h[0] = mk(N * cfg->dim * 4u, nullptr); g->b_h[1] = mk(N * cfg->dim * 4u, nullptr);
        g->b_xn = mk(N * cfg->dim * 4u, nullptr); g->b_q = mk(N * cfg->dim * 4u, nullptr);
        g->b_k = mk(N * cfg->kv_dim * 4u, nullptr); g->b_v = mk(N * cfg->kv_dim * 4u, nullptr);
        g->b_attn = mk(N * cfg->dim * 4u, nullptr); g->b_o = mk(N * cfg->dim * 4u, nullptr);
        g->b_h1 = mk(N * cfg->dim * 4u, nullptr); g->b_gate = mk(N * cfg->ffn_dim * 4u, nullptr);
        g->b_up = mk(N * cfg->ffn_dim * 4u, nullptr); g->b_ffn = mk(N * cfg->ffn_dim * 4u, nullptr);
        g->b_dn = mk(N * cfg->dim * 4u, nullptr); g->b_logits = mk(N * cfg->vocab_size * 4u, nullptr);
        g->b_mask = mk(mwords * 8u, nullptr); g->b_logz = mk(N * 4u, nullptr);
        g->use_gpu = true;
    }
    *out_graph = g;
    return ESMC_OK;
}

extern "C" void esmc_smc_graph_destroy(esmc_smc_graph_t* g) { delete g; }

extern "C" esmc_status_t esmc_smc_graph_step_batch(
    esmc_smc_graph_t* g, const float* x_batch, uint32_t n_p, uint32_t pos,
    const uint64_t* mask_words, float* out_logits, float* out_logz) {
    if (!g) return ESMC_ERR_INVALID_ARG;
    if (!g->use_gpu) return esmc_smc_graph_cpu::step_batch(g->cpu, x_batch, n_p, pos, mask_words, out_logits, out_logz);
    const auto& c = g->cfg;
    if (!x_batch || !out_logits || n_p == 0 || n_p > c.max_particles ||
        pos >= c.max_seq_pages * c.page_size) return ESMC_ERR_INVALID_ARG;
    std::memcpy([g->b_h[0] contents], x_batch, size_t(n_p) * c.dim * sizeof(float));
    if (mask_words) std::memcpy([g->b_mask contents], mask_words, g->mask_words_cap * sizeof(uint64_t));
    auto& rt = esmc_metal_internal::get_runtime();
    auto& ps = get_smc_psos();
    std::lock_guard<std::mutex> lk(rt.mu);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        const struct { uint32_t dim; float eps; } np{c.dim, c.rms_eps};
        const struct { uint32_t rows, blocks, in_dim; } gq{c.dim, c.dim / 32u, c.dim};
        const struct { uint32_t rows, blocks, in_dim; } gkv{c.kv_dim, c.dim / 32u, c.dim};
        const struct { uint32_t rows, blocks, in_dim; } gfg{c.ffn_dim, c.dim / 32u, c.dim};
        const struct { uint32_t rows, blocks, in_dim; } gfd{c.dim, c.ffn_dim / 32u, c.ffn_dim};
        const struct { uint32_t rows, blocks, in_dim; } glm{c.vocab_size, c.dim / 32u, c.dim};
        const struct { uint32_t nh, nkvh, hd, pos; float th; uint32_t ps, msp, np; } rp{
            c.n_heads, c.n_kv_heads, c.head_dim, pos, c.rope_theta, c.page_size, c.max_seq_pages, n_p};
        const struct { uint32_t nh, nkvh, hd, sl; float isd; uint32_t ps, msp; } ap{
            c.n_heads, c.n_kv_heads, c.head_dim, pos + 1u, 1.0f / std::sqrt(float(c.head_dim)), c.page_size, c.max_seq_pages};
        const struct { uint32_t vs, um; } lp{c.vocab_size, mask_words ? 1u : 0u};
        const uint32_t tot_d = n_p * c.dim, tot_f = n_p * c.ffn_dim;
        const uint32_t rope_thr = std::max(c.n_heads, c.n_kv_heads) * (c.head_dim / 2u);
        id<MTLBuffer> pt_buf = g->b_pt[g->pt_cur];
        auto gemm = [&](id<MTLBuffer> w, id<MTLBuffer> bx, id<MTLBuffer> by, const void* gp, uint32_t rows) {
            [enc setComputePipelineState:ps.gemm];
            [enc setBuffer:w offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
            [enc setBuffer:by offset:0 atIndex:2]; [enc setBytes:gp length:12 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) / 4u, n_p, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        uint32_t cur = 0;
        for (uint32_t l = 0; l < c.n_layers; ++l) {
            auto& ly = g->layers[l];
            [enc setComputePipelineState:ps.rms];
            [enc setBuffer:g->b_h[cur] offset:0 atIndex:0]; [enc setBuffer:ly.rms_attn offset:0 atIndex:1];
            [enc setBuffer:g->b_xn offset:0 atIndex:2]; [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_p, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            gemm(ly.wq, g->b_xn, g->b_q, &gq, c.dim); gemm(ly.wk, g->b_xn, g->b_k, &gkv, c.kv_dim); gemm(ly.wv, g->b_xn, g->b_v, &gkv, c.kv_dim);
            [enc setComputePipelineState:ps.rope_kv];
            [enc setBuffer:g->b_q offset:0 atIndex:0]; [enc setBuffer:g->b_k offset:0 atIndex:1];
            [enc setBuffer:g->b_v offset:0 atIndex:2]; [enc setBuffer:ly.k_pool offset:0 atIndex:3];
            [enc setBuffer:ly.v_pool offset:0 atIndex:4]; [enc setBuffer:pt_buf offset:0 atIndex:5];
            [enc setBytes:&rp length:sizeof(rp) atIndex:6];
            [enc dispatchThreads:MTLSizeMake(rope_thr, n_p, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, rope_thr), 1, 1)];
            [enc setComputePipelineState:ps.attn];
            [enc setBuffer:g->b_q offset:0 atIndex:0]; [enc setBuffer:ly.k_pool offset:0 atIndex:1];
            [enc setBuffer:ly.v_pool offset:0 atIndex:2]; [enc setBuffer:pt_buf offset:0 atIndex:3];
            [enc setBuffer:g->b_attn offset:0 atIndex:4]; [enc setBytes:&ap length:sizeof(ap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(c.n_heads, n_p, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            gemm(ly.wo, g->b_attn, g->b_o, &gq, c.dim);
            [enc setComputePipelineState:ps.add];
            [enc setBuffer:g->b_h[cur] offset:0 atIndex:0]; [enc setBuffer:g->b_o offset:0 atIndex:1];
            [enc setBuffer:g->b_h1 offset:0 atIndex:2]; [enc setBytes:&tot_d length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(tot_d, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc setComputePipelineState:ps.rms];
            [enc setBuffer:g->b_h1 offset:0 atIndex:0]; [enc setBuffer:ly.rms_ffn offset:0 atIndex:1];
            [enc setBuffer:g->b_xn offset:0 atIndex:2]; [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_p, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            gemm(ly.wg, g->b_xn, g->b_gate, &gfg, c.ffn_dim); gemm(ly.wu, g->b_xn, g->b_up, &gfg, c.ffn_dim);
            [enc setComputePipelineState:ps.swiglu];
            [enc setBuffer:g->b_gate offset:0 atIndex:0]; [enc setBuffer:g->b_up offset:0 atIndex:1];
            [enc setBuffer:g->b_ffn offset:0 atIndex:2]; [enc setBytes:&tot_f length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(tot_f, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            gemm(ly.wd, g->b_ffn, g->b_dn, &gfd, c.dim);
            [enc setComputePipelineState:ps.add];
            [enc setBuffer:g->b_h1 offset:0 atIndex:0]; [enc setBuffer:g->b_dn offset:0 atIndex:1];
            [enc setBuffer:g->b_h[cur ^ 1u] offset:0 atIndex:2]; [enc setBytes:&tot_d length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(tot_d, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            cur ^= 1u;
        }
        [enc setComputePipelineState:ps.rms];
        [enc setBuffer:g->b_h[cur] offset:0 atIndex:0]; [enc setBuffer:g->rms_final offset:0 atIndex:1];
        [enc setBuffer:g->b_xn offset:0 atIndex:2]; [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_p, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        gemm(g->lm_head, g->b_xn, g->b_logits, &glm, c.vocab_size);
        [enc setComputePipelineState:ps.logit_lz];
        [enc setBuffer:g->b_logits offset:0 atIndex:0]; [enc setBuffer:g->b_mask offset:0 atIndex:1];
        [enc setBuffer:g->b_logz offset:0 atIndex:2]; [enc setBytes:&lp length:sizeof(lp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_p, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return ESMC_ERR_NUMERICAL;
    }
    if (pos / c.page_size + 1u > g->prefix_pages_written) g->prefix_pages_written = pos / c.page_size + 1u;
    std::memcpy(out_logits, [g->b_logits contents], size_t(n_p) * c.vocab_size * sizeof(float));
    if (out_logz) std::memcpy(out_logz, [g->b_logz contents], size_t(n_p) * sizeof(float));
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_smc_graph_resample_ancestors(
    esmc_smc_graph_t* g, const uint32_t* anc, uint32_t n_p, uint64_t* out_bytes) {
    if (!g || !anc || n_p == 0 || n_p > g->cfg.max_particles) return ESMC_ERR_INVALID_ARG;
    for (uint32_t p = 0; p < n_p; ++p) if (anc[p] >= n_p) return ESMC_ERR_INVALID_ARG;
    if (!g->use_gpu) return esmc_smc_graph_cpu::resample(g->cpu, anc, n_p, out_bytes);
    std::memcpy([g->b_anc contents], anc, size_t(n_p) * sizeof(uint32_t));
    auto& rt = esmc_metal_internal::get_runtime();
    auto& ps = get_smc_psos();
    std::lock_guard<std::mutex> lk(rt.mu);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        const uint32_t msp = g->cfg.max_seq_pages;
        const struct { uint32_t msp, pref; } rmp{msp, std::min(msp, g->prefix_pages_written)};
        [enc setComputePipelineState:ps.remap];
        [enc setBuffer:g->b_pt[g->pt_cur] offset:0 atIndex:0];
        [enc setBuffer:g->b_pt[g->pt_cur ^ 1u] offset:0 atIndex:1];
        [enc setBuffer:g->b_anc offset:0 atIndex:2];
        [enc setBytes:&rmp length:sizeof(rmp) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(msp, n_p, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(32, msp), 1, 1)];
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return ESMC_ERR_NUMERICAL;
        g->pt_cur ^= 1u;
    }
    if (out_bytes) *out_bytes = 0u;
    return ESMC_OK;
}
