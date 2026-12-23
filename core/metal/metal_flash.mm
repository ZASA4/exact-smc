#include "exact_smc_flash.h"
#include "kv_internal.hpp"
#include "metal_internal.hpp"
#include "metal_shaders_flash.h"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

struct FlashParams {
    uint32_t n_particles, n_heads, n_kv_heads, head_dim, prefix_len, max_tail, n_splits;
    float inv_sqrt_d;
};

struct FlashPsos {
    id<MTLComputePipelineState> part = nil;
    id<MTLComputePipelineState> reduce = nil;
};

FlashPsos get_flash_psos() {
    static FlashPsos psos;
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto& rt = esmc_metal_internal::get_runtime();
        if (!rt.available) return;
        @autoreleasepool {
            NSError* err = nil;
            NSString* src = [NSString stringWithUTF8String:esmc_metal_shaders::kFlashMslSource];
            id<MTLLibrary> lib = [rt.device newLibraryWithSource:src options:nil error:&err];
            if (!lib || err) return;
            id<MTLFunction> fp = [lib newFunctionWithName:@"flash_decode_splitk_part_kernel"];
            id<MTLFunction> fr = [lib newFunctionWithName:@"flash_decode_splitk_reduce_kernel"];
            if (!fp || !fr) return;
            psos.part = [rt.device newComputePipelineStateWithFunction:fp error:&err];
            if (!psos.part || err) return;
            psos.reduce = [rt.device newComputePipelineStateWithFunction:fr error:&err];
        }
    });
    return psos;
}

}

extern "C" esmc_status_t esmc_flash_decode_metal_gqa_batched(
    const esmc_kv_pool_t* pool, const uint32_t* seq_ids, uint32_t n_particles,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    const float* queries, float inv_sqrt_d, float* out_attn, esmc_flash_telemetry_t* out_tel) {
    auto& rt = esmc_metal_internal::get_runtime();
    const FlashPsos psos = rt.available ? get_flash_psos() : FlashPsos{};
    if (!rt.available || !psos.part || !psos.reduce || head_dim > 128u || !pool || !seq_ids ||
        n_particles == 0 || !queries || !out_attn || n_heads == 0 || n_kv_heads == 0 ||
        (n_heads % n_kv_heads) != 0) {
        return esmc_flash_decode_gqa_batched(
            pool, seq_ids, n_particles, n_heads, n_kv_heads, head_dim,
            queries, inv_sqrt_d, out_attn, out_tel);
    }

    std::vector<std::vector<uint32_t>> pids(n_particles);
    std::vector<uint32_t> ntoks(n_particles);
    uint32_t kv_dim = 0, tpp = 0;
    {
        std::lock_guard<std::mutex> lk(pool->mu);
        kv_dim = pool->head_dim;
        tpp = pool->tokens_per_page;
        if (kv_dim != n_kv_heads * head_dim) return ESMC_ERR_INVALID_ARG;
        for (uint32_t i = 0; i < n_particles; ++i) {
            auto it = pool->seqs.find(seq_ids[i]);
            if (it == pool->seqs.end() || !it->second.alive || it->second.num_tokens == 0) {
                return ESMC_ERR_INVALID_ARG;
            }
            pids[i] = it->second.page_ids;
            ntoks[i] = it->second.num_tokens;
        }
    }

    size_t min_full = ntoks[0] / tpp;
    for (uint32_t i = 1; i < n_particles; ++i) min_full = std::min(min_full, size_t(ntoks[i] / tpp));
    size_t common_pages = 0;
    while (common_pages < min_full) {
        bool ok = true;
        for (uint32_t i = 1; i < n_particles; ++i) {
            if (pids[i][common_pages] != pids[0][common_pages]) { ok = false; break; }
        }
        if (!ok) break;
        ++common_pages;
    }
    const uint32_t prefix_len = static_cast<uint32_t>(common_pages * tpp);
    const uint32_t n_splits = (prefix_len >= 128u) ? std::min(16u, std::max(1u, prefix_len / 64u)) : 1u;
    uint32_t max_tail = 1u;
    std::vector<uint32_t> tail_len(n_particles, 0u);
    for (uint32_t i = 0; i < n_particles; ++i) {
        tail_len[i] = ntoks[i] - prefix_len;
        max_tail = std::max(max_tail, tail_len[i]);
    }

    const size_t q_bytes = static_cast<size_t>(n_particles) * n_heads * head_dim * sizeof(float);
    const size_t pk_bytes = std::max<size_t>(64u, static_cast<size_t>(prefix_len) * kv_dim * sizeof(float));
    const size_t tk_bytes = std::max<size_t>(64u, static_cast<size_t>(n_particles) * max_tail * kv_dim * sizeof(float));
    const size_t tl_bytes = std::max<size_t>(64u, static_cast<size_t>(n_particles) * sizeof(uint32_t));
    const size_t st_count = static_cast<size_t>(n_particles) * n_heads * n_splits;
    const size_t st_bytes = std::max<size_t>(64u, st_count * sizeof(float));
    const size_t po_bytes = std::max<size_t>(64u, st_count * head_dim * sizeof(float));

    @autoreleasepool {
        const MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> bq = [rt.device newBufferWithLength:q_bytes options:opts];
        id<MTLBuffer> bpk = [rt.device newBufferWithLength:pk_bytes options:opts];
        id<MTLBuffer> bpv = [rt.device newBufferWithLength:pk_bytes options:opts];
        id<MTLBuffer> btk = [rt.device newBufferWithLength:tk_bytes options:opts];
        id<MTLBuffer> btv = [rt.device newBufferWithLength:tk_bytes options:opts];
        id<MTLBuffer> btl = [rt.device newBufferWithLength:tl_bytes options:opts];
        id<MTLBuffer> bpm = [rt.device newBufferWithLength:st_bytes options:opts];
        id<MTLBuffer> bpl = [rt.device newBufferWithLength:st_bytes options:opts];
        id<MTLBuffer> bpo = [rt.device newBufferWithLength:po_bytes options:opts];
        id<MTLBuffer> bout = [rt.device newBufferWithLength:q_bytes options:opts];
        if (!bq || !bpk || !bpv || !btk || !btv || !btl || !bpm || !bpl || !bpo || !bout) {
            return ESMC_ERR_OUT_OF_MEMORY;
        }
        std::memcpy([bq contents], queries, q_bytes);
        std::memcpy([btl contents], tail_len.data(), static_cast<size_t>(n_particles) * sizeof(uint32_t));
        auto* pk = static_cast<float*>([bpk contents]);
        auto* pv = static_cast<float*>([bpv contents]);
        auto* tk = static_cast<float*>([btk contents]);
        auto* tv = static_cast<float*>([btv contents]);
        {
            std::lock_guard<std::mutex> lk(pool->mu);
            for (size_t p = 0; p < common_pages; ++p) {
                const uint32_t pid = pids[0][p];
                for (uint32_t s = 0; s < tpp; ++s) {
                    const size_t off = (p * tpp + s) * kv_dim;
                    std::memcpy(pk + off, pool->key_slot(pid, s), kv_dim * sizeof(float));
                    std::memcpy(pv + off, pool->val_slot(pid, s), kv_dim * sizeof(float));
                }
            }
            for (uint32_t i = 0; i < n_particles; ++i) {
                for (uint32_t t = 0; t < tail_len[i]; ++t) {
                    const uint32_t abs_t = prefix_len + t;
                    const uint32_t pid = pids[i][abs_t / tpp];
                    const uint32_t slot = abs_t % tpp;
                    const size_t off = (static_cast<size_t>(i) * max_tail + t) * kv_dim;
                    std::memcpy(tk + off, pool->key_slot(pid, slot), kv_dim * sizeof(float));
                    std::memcpy(tv + off, pool->val_slot(pid, slot), kv_dim * sizeof(float));
                }
            }
        }

        FlashParams params{n_particles, n_heads, n_kv_heads, head_dim, prefix_len, max_tail, n_splits, inv_sqrt_d};
        std::lock_guard<std::mutex> lk(rt.mu);
        id<MTLCommandBuffer> cmd = [rt.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:psos.part];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bpk offset:0 atIndex:1];
        [enc setBuffer:bpv offset:0 atIndex:2];
        [enc setBuffer:btk offset:0 atIndex:3];
        [enc setBuffer:btv offset:0 atIndex:4];
        [enc setBuffer:btl offset:0 atIndex:5];
        [enc setBuffer:bpm offset:0 atIndex:6];
        [enc setBuffer:bpl offset:0 atIndex:7];
        [enc setBuffer:bpo offset:0 atIndex:8];
        [enc setBytes:&params length:sizeof(params) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(n_particles, n_heads, n_splits)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc setComputePipelineState:psos.reduce];
        [enc setBuffer:bpm offset:0 atIndex:0];
        [enc setBuffer:bpl offset:0 atIndex:1];
        [enc setBuffer:bpo offset:0 atIndex:2];
        [enc setBuffer:bout offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_particles, n_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) return ESMC_ERR_NUMERICAL;
        std::memcpy(out_attn, [bout contents], q_bytes);
    }

    if (out_tel) {
        uint64_t unshared = 0, tail_loads = 0;
        for (uint32_t i = 0; i < n_particles; ++i) {
            unshared += pids[i].size();
            tail_loads += (pids[i].size() - common_pages);
        }
        const uint64_t total = static_cast<uint64_t>(common_pages) + tail_loads;
        out_tel->shared_prefix_pages = common_pages;
        out_tel->total_page_loads = total;
        out_tel->unshared_page_loads = unshared;
        out_tel->prefix_page_read_reduction_pct =
            unshared > 0 ? 100.0 * (1.0 - double(total) / double(unshared)) : 0.0;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_flash_decode_metal_batched(
    const esmc_kv_pool_t* pool, const uint32_t* seq_ids, uint32_t n_particles,
    const float* queries, float inv_sqrt_d, float* out_attn, esmc_flash_telemetry_t* out_tel) {
    if (!pool) return ESMC_ERR_INVALID_ARG;
    return esmc_flash_decode_metal_gqa_batched(
        pool, seq_ids, n_particles, 1u, 1u, pool->head_dim, queries, inv_sqrt_d, out_attn, out_tel);
}
