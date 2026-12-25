#include "metal_internal.hpp"
#include "exact_smc_gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

constexpr const char* kResidentMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct NormParams { uint dim; float eps; };

kernel void res_rmsnorm_kernel(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]]) {
    float ss = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) ss += x[i] * x[i];
    const float inv = rsqrt(simd_sum(ss) / float(p.dim) + p.eps);
    for (uint i = lane; i < p.dim; i += 32u) y[i] = x[i] * inv * w[i];
}

kernel void res_add_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < dim) y[tid] = a[tid] + b[tid];
}
)MSL";

struct ResPsos {
    bool ready = false;
    id<MTLComputePipelineState> rms = nil;
    id<MTLComputePipelineState> add = nil;
};

ResPsos& get_res_psos() {
    static ResPsos psos;
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto& rt = esmc_metal_internal::get_runtime();
        if (!rt.available) return;
        @autoreleasepool {
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:kResidentMsl];
            id<MTLLibrary> lib = [rt.device newLibraryWithSource:src options:nil error:&err];
            if (!lib || err) return;
            id<MTLFunction> f1 = [lib newFunctionWithName:@"res_rmsnorm_kernel"];
            id<MTLFunction> f2 = [lib newFunctionWithName:@"res_add_kernel"];
            if (!f1 || !f2) return;
            psos.rms = [rt.device newComputePipelineStateWithFunction:f1 error:&err];
            if (!psos.rms || err) return;
            psos.add = [rt.device newComputePipelineStateWithFunction:f2 error:&err];
            if (!psos.add || err) return;
            psos.ready = true;
        }
    });
    return psos;
}

void cpu_rmsnorm(const float* x, const float* w, float* y, size_t dim, float eps) {
    float ss = 0.0f;
    for (size_t i = 0; i < dim; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / float(dim) + eps);
    for (size_t i = 0; i < dim; ++i) y[i] = x[i] * inv * w[i];
}

}

struct esmc_metal_resident_layer_t {
    size_t dim = 0, kv_dim = 0, ffn_dim = 0;
    float eps = 1e-5f;
    bool use_gpu = false;
    id<MTLBuffer> b_rms1 = nil, b_rms2 = nil;
    id<MTLBuffer> b_wq = nil, b_wk = nil, b_wv = nil;
    id<MTLBuffer> b_wg = nil, b_wu = nil, b_wd = nil;
    id<MTLBuffer> b_x = nil, b_xn = nil, b_q = nil, b_k = nil, b_v = nil;
    id<MTLBuffer> b_h1 = nil, b_ffn = nil, b_down = nil, b_out = nil;
    std::vector<float> c_r1, c_r2;
    std::vector<uint8_t> c_wq, c_wk, c_wv, c_wg, c_wu, c_wd;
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
    auto& rt = esmc_metal_internal::get_runtime();
    auto& rp = get_res_psos();
    if (rt.available && rp.ready) {
        @autoreleasepool {
            const MTLResourceOptions o = MTLResourceStorageModeShared;
            auto mk = [&](size_t n, const void* src) -> id<MTLBuffer> {
                id<MTLBuffer> b = [rt.device newBufferWithLength:std::max<size_t>(64, n) options:o];
                if (b && src) std::memcpy([b contents], src, n);
                return b;
            };
            l->b_rms1 = mk(dim * 4u, rms1_w); l->b_rms2 = mk(dim * 4u, rms2_w);
            l->b_wq = mk(qb, wq); l->b_wk = mk(kvb, wk); l->b_wv = mk(kvb, wv);
            l->b_wg = mk(fgb, wg); l->b_wu = mk(fgb, wu); l->b_wd = mk(fdb, wd);
            l->b_x = mk(dim * 4u, nullptr); l->b_xn = mk(dim * 4u, nullptr);
            l->b_q = mk(dim * 4u, nullptr); l->b_k = mk(kv_dim * 4u, nullptr); l->b_v = mk(kv_dim * 4u, nullptr);
            l->b_h1 = mk(dim * 4u, nullptr); l->b_ffn = mk(ffn_dim * 4u, nullptr);
            l->b_down = mk(dim * 4u, nullptr); l->b_out = mk(dim * 4u, nullptr);
            if (!l->b_rms1 || !l->b_rms2 || !l->b_wq || !l->b_wk || !l->b_wv ||
                !l->b_wg || !l->b_wu || !l->b_wd || !l->b_x || !l->b_xn || !l->b_q ||
                !l->b_k || !l->b_v || !l->b_h1 || !l->b_ffn || !l->b_down || !l->b_out) {
                delete l; return ESMC_ERR_OUT_OF_MEMORY;
            }
            l->use_gpu = true;
        }
    } else {
        l->c_r1.assign(rms1_w, rms1_w + dim); l->c_r2.assign(rms2_w, rms2_w + dim);
        l->c_wq.assign(static_cast<const uint8_t*>(wq), static_cast<const uint8_t*>(wq) + qb);
        l->c_wk.assign(static_cast<const uint8_t*>(wk), static_cast<const uint8_t*>(wk) + kvb);
        l->c_wv.assign(static_cast<const uint8_t*>(wv), static_cast<const uint8_t*>(wv) + kvb);
        l->c_wg.assign(static_cast<const uint8_t*>(wg), static_cast<const uint8_t*>(wg) + fgb);
        l->c_wu.assign(static_cast<const uint8_t*>(wu), static_cast<const uint8_t*>(wu) + fgb);
        l->c_wd.assign(static_cast<const uint8_t*>(wd), static_cast<const uint8_t*>(wd) + fdb);
    }
    *out_layer = l;
    return ESMC_OK;
}

extern "C" void esmc_metal_resident_layer_destroy(esmc_metal_resident_layer_t* l) { delete l; }

namespace {
esmc_status_t run_layer(
    esmc_metal_resident_layer_t* l, const float* x, float* out_y,
    float* out_k, float* out_v, uint32_t iters) {
    if (!l || !x || !out_y || iters == 0) return ESMC_ERR_INVALID_ARG;
    if (!l->use_gpu) {
        std::vector<float> xn(l->dim), q(l->dim), k(l->kv_dim), v(l->kv_dim), h1(l->dim), ffn(l->ffn_dim), dn(l->dim);
        for (uint32_t it = 0; it < iters; ++it) {
            cpu_rmsnorm(x, l->c_r1.data(), xn.data(), l->dim, l->eps);
            esmc_gemv_q8_0_mt(l->c_wq.data(), xn.data(), q.data(), l->dim, l->dim);
            esmc_gemv_q8_0_mt(l->c_wk.data(), xn.data(), k.data(), l->kv_dim, l->dim);
            esmc_gemv_q8_0_mt(l->c_wv.data(), xn.data(), v.data(), l->kv_dim, l->dim);
            for (size_t i = 0; i < l->dim; ++i) h1[i] = x[i] + q[i];
            cpu_rmsnorm(h1.data(), l->c_r2.data(), xn.data(), l->dim, l->eps);
            std::vector<float> g(l->ffn_dim), u(l->ffn_dim);
            esmc_gemv_q8_0_mt(l->c_wg.data(), xn.data(), g.data(), l->ffn_dim, l->dim);
            esmc_gemv_q8_0_mt(l->c_wu.data(), xn.data(), u.data(), l->ffn_dim, l->dim);
            for (size_t i = 0; i < l->ffn_dim; ++i) ffn[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
            esmc_gemv_q8_0_mt(l->c_wd.data(), ffn.data(), dn.data(), l->dim, l->ffn_dim);
            for (size_t i = 0; i < l->dim; ++i) out_y[i] = h1[i] + dn[i];
        }
        if (out_k) std::memcpy(out_k, k.data(), l->kv_dim * sizeof(float));
        if (out_v) std::memcpy(out_v, v.data(), l->kv_dim * sizeof(float));
        return ESMC_OK;
    }
    auto& rt = esmc_metal_internal::get_runtime();
    auto& rp = get_res_psos();
    std::memcpy([l->b_x contents], x, l->dim * sizeof(float));
    std::lock_guard<std::mutex> lk(rt.mu);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        const uint32_t dim_u = static_cast<uint32_t>(l->dim);
        const struct { uint32_t dim; float eps; } np{dim_u, l->eps};
        const esmc_metal_internal::FusedQkvParams qp{dim_u, uint32_t(l->kv_dim), uint32_t(l->dim / 32u)};
        const esmc_metal_internal::GemvParams sp{uint32_t(l->ffn_dim), uint32_t(l->dim / 32u)};
        const esmc_metal_internal::GemvParams dp{dim_u, uint32_t(l->ffn_dim / 32u)};
        for (uint32_t it = 0; it < iters; ++it) {
            [enc setComputePipelineState:rp.rms];
            [enc setBuffer:l->b_x offset:0 atIndex:0]; [enc setBuffer:l->b_rms1 offset:0 atIndex:1];
            [enc setBuffer:l->b_xn offset:0 atIndex:2]; [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc setComputePipelineState:rt.fused_qkv_q8_pso];
            [enc setBuffer:l->b_wq offset:0 atIndex:0]; [enc setBuffer:l->b_wk offset:0 atIndex:1];
            [enc setBuffer:l->b_wv offset:0 atIndex:2]; [enc setBuffer:l->b_xn offset:0 atIndex:3];
            [enc setBuffer:l->b_q offset:0 atIndex:4]; [enc setBuffer:l->b_k offset:0 atIndex:5];
            [enc setBuffer:l->b_v offset:0 atIndex:6]; [enc setBytes:&qp length:sizeof(qp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((l->dim + 1u) / 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc setComputePipelineState:rp.add];
            [enc setBuffer:l->b_x offset:0 atIndex:0]; [enc setBuffer:l->b_q offset:0 atIndex:1];
            [enc setBuffer:l->b_h1 offset:0 atIndex:2]; [enc setBytes:&dim_u length:sizeof(dim_u) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(dim_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, dim_u), 1, 1)];
            [enc setComputePipelineState:rp.rms];
            [enc setBuffer:l->b_h1 offset:0 atIndex:0]; [enc setBuffer:l->b_rms2 offset:0 atIndex:1];
            [enc setBuffer:l->b_xn offset:0 atIndex:2]; [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc setComputePipelineState:rt.fused_swiglu_q8_pso];
            [enc setBuffer:l->b_wg offset:0 atIndex:0]; [enc setBuffer:l->b_wu offset:0 atIndex:1];
            [enc setBuffer:l->b_xn offset:0 atIndex:2]; [enc setBuffer:l->b_ffn offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((l->ffn_dim + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:rt.gemv_pso[0]];
            [enc setBuffer:l->b_wd offset:0 atIndex:0]; [enc setBuffer:l->b_ffn offset:0 atIndex:1];
            [enc setBuffer:l->b_down offset:0 atIndex:2]; [enc setBytes:&dp length:sizeof(dp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((l->dim + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:rp.add];
            [enc setBuffer:l->b_h1 offset:0 atIndex:0]; [enc setBuffer:l->b_down offset:0 atIndex:1];
            [enc setBuffer:l->b_out offset:0 atIndex:2]; [enc setBytes:&dim_u length:sizeof(dim_u) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(dim_u, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, dim_u), 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return ESMC_ERR_NUMERICAL;
    }
    std::memcpy(out_y, [l->b_out contents], l->dim * sizeof(float));
    if (out_k) std::memcpy(out_k, [l->b_k contents], l->kv_dim * sizeof(float));
    if (out_v) std::memcpy(out_v, [l->b_v contents], l->kv_dim * sizeof(float));
    return ESMC_OK;
}
}

extern "C" esmc_status_t esmc_metal_resident_layer_step(
    esmc_metal_resident_layer_t* l, const float* x, float* out_y, float* out_k, float* out_v) {
    return run_layer(l, x, out_y, out_k, out_v, 1u);
}

extern "C" esmc_status_t esmc_metal_resident_layer_bench(
    esmc_metal_resident_layer_t* l, const float* x, float* out_y,
    uint32_t warmup_iters, uint32_t bench_iters, double* out_avg_us) {
    if (!out_avg_us || bench_iters == 0) return ESMC_ERR_INVALID_ARG;
    if (warmup_iters > 0 && run_layer(l, x, out_y, nullptr, nullptr, warmup_iters) != ESMC_OK) {
        return ESMC_ERR_NUMERICAL;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const esmc_status_t rc = run_layer(l, x, out_y, nullptr, nullptr, bench_iters);
    const auto t1 = std::chrono::steady_clock::now();
    if (rc == ESMC_OK) *out_avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / bench_iters;
    return rc;
}
