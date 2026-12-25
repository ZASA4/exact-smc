#include "exact_smc_arena.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

struct esmc_arena_t {
    uint8_t* base = nullptr;
    size_t capacity = 0;
    size_t offset = 0;
    size_t high_watermark = 0;
    uint64_t alloc_count = 0;
    uint64_t reset_count = 0;
};

namespace {
bool is_power_of_two(size_t x) { return x > 0 && (x & (x - 1u)) == 0; }
size_t round_up(size_t n, size_t align) {
    const size_t mask = align - 1u;
    if (n > std::numeric_limits<size_t>::max() - mask) return std::numeric_limits<size_t>::max();
    return (n + mask) & ~mask;
}
}

extern "C" esmc_status_t esmc_arena_create(size_t capacity_bytes, esmc_arena_t** out_arena) {
    if (!out_arena || capacity_bytes == 0) return ESMC_ERR_INVALID_ARG;
    const size_t cap = round_up(capacity_bytes, ESMC_ARENA_ALIGN);
    if (cap == std::numeric_limits<size_t>::max()) return ESMC_ERR_INVALID_ARG;
    void* mem = nullptr;
    if (::posix_memalign(&mem, ESMC_ARENA_ALIGN, cap) != 0 || !mem) return ESMC_ERR_OUT_OF_MEMORY;
    std::memset(mem, 0, cap);
    auto* a = new (std::nothrow) esmc_arena_t();
    if (!a) { std::free(mem); return ESMC_ERR_OUT_OF_MEMORY; }
    a->base = static_cast<uint8_t*>(mem);
    a->capacity = cap;
    *out_arena = a;
    return ESMC_OK;
}

extern "C" void esmc_arena_destroy(esmc_arena_t* arena) {
    if (!arena) return;
    std::free(arena->base);
    delete arena;
}

extern "C" void* esmc_arena_alloc(esmc_arena_t* arena, size_t size_bytes, size_t align) {
    if (!arena || size_bytes == 0) return nullptr;
    const size_t a = (align == 0) ? ESMC_ARENA_ALIGN : align;
    if (!is_power_of_two(a) || a > 4096u) return nullptr;
    const size_t addr = reinterpret_cast<uintptr_t>(arena->base) + arena->offset;
    const size_t aligned_addr = round_up(addr, a);
    if (aligned_addr == std::numeric_limits<size_t>::max()) return nullptr;
    const size_t pad = aligned_addr - addr;
    if (pad > arena->capacity - arena->offset) return nullptr;
    if (size_bytes > arena->capacity - arena->offset - pad) return nullptr;
    void* ptr = arena->base + arena->offset + pad;
    arena->offset += pad + size_bytes;
    if (arena->offset > arena->high_watermark) arena->high_watermark = arena->offset;
    ++arena->alloc_count;
    return ptr;
}

extern "C" size_t esmc_arena_mark(const esmc_arena_t* arena) {
    return arena ? arena->offset : 0u;
}

extern "C" esmc_status_t esmc_arena_reset_to(esmc_arena_t* arena, size_t mark) {
    if (!arena || mark > arena->offset) return ESMC_ERR_INVALID_ARG;
    arena->offset = mark;
    ++arena->reset_count;
    return ESMC_OK;
}

extern "C" void esmc_arena_reset(esmc_arena_t* arena) {
    if (!arena) return;
    arena->offset = 0;
    ++arena->reset_count;
}

extern "C" esmc_status_t esmc_arena_get_stats(const esmc_arena_t* arena, esmc_arena_stats_t* out_stats) {
    if (!arena || !out_stats) return ESMC_ERR_INVALID_ARG;
    out_stats->capacity = arena->capacity;
    out_stats->used = arena->offset;
    out_stats->high_watermark = arena->high_watermark;
    out_stats->alloc_count = arena->alloc_count;
    out_stats->reset_count = arena->reset_count;
    return ESMC_OK;
}
