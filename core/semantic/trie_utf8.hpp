#ifndef EXACT_SMC_TRIE_UTF8_HPP
#define EXACT_SMC_TRIE_UTF8_HPP

#include "exact_smc_trie_mask.h"

#include <cstdint>
#include <cstring>
#include <new>

namespace esmc_trie_internal {

struct AlignedMask {
    uint64_t* ptr = nullptr;
    size_t words = 0;
    explicit AlignedMask(size_t w) : words(w) {
        const size_t bytes = w * sizeof(uint64_t);
        ptr = static_cast<uint64_t*>(::operator new(bytes, std::align_val_t{64}));
        std::memset(ptr, 0, bytes);
    }
    ~AlignedMask() {
        if (ptr) ::operator delete(ptr, std::align_val_t{64});
    }
    AlignedMask(const AlignedMask&) = delete;
    AlignedMask& operator=(const AlignedMask&) = delete;
    AlignedMask(AlignedMask&& o) noexcept : ptr(o.ptr), words(o.words) { o.ptr = nullptr; o.words = 0; }
    AlignedMask& operator=(AlignedMask&& o) noexcept {
        if (this != &o) {
            if (ptr) ::operator delete(ptr, std::align_val_t{64});
            ptr = o.ptr; words = o.words; o.ptr = nullptr; o.words = 0;
        }
        return *this;
    }
};

inline int utf8_step_byte(esmc_utf8_state_t* st, uint8_t b) {
    if (!st) return 0;
    if (st->expected_cont > 0u) {
        if (b < st->min_cont || b > st->max_cont) return 0;
        st->expected_cont--;
        st->min_cont = 0x80u; st->max_cont = 0xBFu;
        return 1;
    }
    if (b <= 0x7Fu) { st->min_cont = 0x80u; st->max_cont = 0xBFu; return 1; }
    if (b >= 0xC2u && b <= 0xDFu) { st->expected_cont = 1u; st->min_cont = 0x80u; st->max_cont = 0xBFu; return 1; }
    if (b == 0xE0u) { st->expected_cont = 2u; st->min_cont = 0xA0u; st->max_cont = 0xBFu; return 1; }
    if ((b >= 0xE1u && b <= 0xECu) || (b >= 0xEEu && b <= 0xEFu)) {
        st->expected_cont = 2u; st->min_cont = 0x80u; st->max_cont = 0xBFu; return 1;
    }
    if (b == 0xEDu) { st->expected_cont = 2u; st->min_cont = 0x80u; st->max_cont = 0x9Fu; return 1; }
    if (b == 0xF0u) { st->expected_cont = 3u; st->min_cont = 0x90u; st->max_cont = 0xBFu; return 1; }
    if (b >= 0xF1u && b <= 0xF3u) { st->expected_cont = 3u; st->min_cont = 0x80u; st->max_cont = 0xBFu; return 1; }
    if (b == 0xF4u) { st->expected_cont = 3u; st->min_cont = 0x80u; st->max_cont = 0x8Fu; return 1; }
    return 0;
}

inline uint32_t utf8_state_sig(const esmc_utf8_state_t* st) {
    if (!st) return 0u;
    return uint32_t(st->expected_cont) | (uint32_t(st->min_cont) << 8) | (uint32_t(st->max_cont) << 16);
}

inline uint64_t fnv1a_64_state(uint64_t grammar_hash, uint32_t gstate, const esmc_utf8_state_t* utf8) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) { h ^= (v & 0xFFULL); h *= 1099511628211ULL; v >>= 8; }
    };
    mix(grammar_hash);
    mix(uint64_t(gstate));
    mix(uint64_t(utf8_state_sig(utf8)));
    return h;
}

}

#endif
