#include "exact_smc_arena.h"
#include "exact_smc_engine.h"
#include "exact_smc_semantic.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace {
std::atomic<uint64_t> g_heap_allocs{0};
std::atomic<bool> g_counting{false};
}

void* operator new(std::size_t n) {
    if (g_counting.load(std::memory_order_relaxed)) {
        g_heap_allocs.fetch_add(1u, std::memory_order_relaxed);
    }
    void* p = std::malloc(n == 0 ? 1 : n);
    if (!p) throw std::bad_alloc();
    return p;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    constexpr size_t kDim = 128, kVocab = 512, kParticles = 32;
    esmc_arena_t* arena = nullptr;
    if (esmc_arena_create(1024u * 1024u, &arena) != ESMC_OK) return 1;

    // Pre-warm arena & static model buffers outside hot loop.
    uint64_t mask_words[kVocab / 64u];
    for (size_t i = 0; i < kVocab / 64u; ++i) mask_words[i] = 0x55AA55AA55AA55AAULL;
    float* w_mat = static_cast<float*>(esmc_arena_alloc(arena, kVocab * kDim * sizeof(float), 64u));
    float* x_init = static_cast<float*>(esmc_arena_alloc(arena, kDim * sizeof(float), 64u));
    if (!w_mat || !x_init) { esmc_arena_destroy(arena); return 2; }
    for (size_t i = 0; i < kVocab * kDim; ++i) w_mat[i] = 0.01f * float((i % 17u) - 8);
    for (size_t i = 0; i < kDim; ++i) x_init[i] = 0.05f * std::sin(float(i) * 0.1f);
    const size_t hot_mark = esmc_arena_mark(arena);

    // Activate strict zero-malloc gate across 100 hot Transformer + Mask + SMC + Resample steps.
    g_heap_allocs.store(0u, std::memory_order_relaxed);
    g_counting.store(true, std::memory_order_relaxed);

    for (int step = 0; step < 100; ++step) {
        esmc_arena_reset_to(arena, hot_mark);
        float* logits = static_cast<float*>(esmc_arena_alloc(arena, kVocab * sizeof(float), 64u));
        float* probs = static_cast<float*>(esmc_arena_alloc(arena, kVocab * sizeof(float), 64u));
        float* weights = static_cast<float*>(esmc_arena_alloc(arena, kParticles * sizeof(float), 64u));
        uint32_t* anc = static_cast<uint32_t*>(esmc_arena_alloc(arena, kParticles * sizeof(uint32_t), 64u));
        if (!logits || !probs || !weights || !anc) { g_counting.store(false); return 3; }

        // Matvec projection
        for (size_t r = 0; r < kVocab; ++r) {
            float acc = 0.0f;
            const float* wr = w_mat + r * kDim;
            for (size_t c = 0; c < kDim; ++c) acc += wr[c] * x_init[c];
            logits[r] = acc;
        }
        // SIMD bit-parallel semantic mask
        esmc_apply_bitmask_simd(logits, mask_words, kVocab);
        // Log-softmax / SMC normalization
        double lse = 0.0;
        esmc_log_softmax_valid(logits, nullptr, kVocab, probs, &lse);
        for (size_t p = 0; p < kParticles; ++p) weights[p] = probs[p];
        // Low-variance systematic resampling
        double wsum = 0.0;
        for (size_t p = 0; p < kParticles; ++p) wsum += double(weights[p]);
        const double inv = (wsum > 0.0) ? (1.0 / wsum) : (1.0 / double(kParticles));
        double cdf = double(weights[0]) * inv;
        uint32_t j = 0;
        for (uint32_t p = 0; p < kParticles; ++p) {
            const double u = (double(p) + 0.37) / double(kParticles);
            while (cdf < u && j + 1u < kParticles) { ++j; cdf += double(weights[j]) * inv; }
            anc[p] = j;
        }
        if (anc[kParticles - 1u] >= kParticles || !std::isfinite(lse)) {
            g_counting.store(false); return 4;
        }
    }

    g_counting.store(false, std::memory_order_relaxed);
    const uint64_t allocs = g_heap_allocs.load(std::memory_order_relaxed);
    esmc_arena_stats_t st{};
    esmc_arena_get_stats(arena, &st);
    esmc_arena_destroy(arena);

    if (allocs != 0u) {
        std::fprintf(stderr, "FAIL: hot_decode_heap_allocs=%llu (expected 0)\n",
                     static_cast<unsigned long long>(allocs));
        return 5;
    }
    std::printf("[PASS] core/zero_malloc_hot_decode (100 steps, hot_decode_heap_allocs=0, hwm=%zu B)\n",
                st.high_watermark);
    return 0;
}
