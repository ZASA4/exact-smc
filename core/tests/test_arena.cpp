#include "exact_smc_arena.h"

#include <cstdint>
#include <cstdio>
#include <limits>

int test_arena() {
    esmc_arena_t* a = nullptr;
    if (esmc_arena_create(4096u, &a) != ESMC_OK) return 1;
    void* p1 = esmc_arena_alloc(a, 13u, 64u);
    if (!p1 || (reinterpret_cast<uintptr_t>(p1) % 64u) != 0) return 2;
    const size_t mark = esmc_arena_mark(a);
    void* p2 = esmc_arena_alloc(a, 128u, 64u);
    if (!p2 || (reinterpret_cast<uintptr_t>(p2) % 64u) != 0) return 3;
    if (esmc_arena_alloc(a, std::numeric_limits<size_t>::max(), 64u) != nullptr) return 4;
    if (esmc_arena_alloc(a, 4096u, 64u) != nullptr) return 5;
    if (esmc_arena_alloc(a, 16u, 3u) != nullptr) return 6;
    if (esmc_arena_reset_to(a, mark) != ESMC_OK) return 7;
    void* p3 = esmc_arena_alloc(a, 128u, 64u);
    if (p3 != p2) return 8;
    esmc_arena_stats_t st{};
    if (esmc_arena_get_stats(a, &st) != ESMC_OK) return 9;
    if (st.alloc_count != 3u || st.reset_count != 1u || st.high_watermark == 0u) return 10;
    esmc_arena_reset(a);
    if (esmc_arena_mark(a) != 0u) return 11;
    esmc_arena_destroy(a);
    std::printf("  DecodeArena(64B aligned, O(1) mark/reset, overflow-safe): PASS\n");
    return 0;
}
