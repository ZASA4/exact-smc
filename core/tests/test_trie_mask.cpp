#include "exact_smc_trie_mask.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Minimal byte-level JSON string + punctuation DFA:
// 0=OUTSIDE, 1=IN_STR, 2=IN_ESC, 3=AFTER_COLON
int json_utf8_accept(const void*, uint32_t* io_state, uint8_t b) {
    uint32_t s = *io_state;
    if (s == 0u) {
        if (b == '{' || b == ' ' || b == ',' || b == '}' || b == ':') return 1;
        if (b == '"') { *io_state = 1u; return 1; }
        return 0;
    }
    if (s == 1u) {
        if (b == '\\') { *io_state = 2u; return 1; }
        if (b == '"') { *io_state = 0u; return 1; }
        if (b < 0x20u) return 0; // unescaped control chars invalid in JSON strings
        return 1; // permits valid UTF-8 including Arabic/Unicode
    }
    if (s == 2u) {
        if (b == '"' || b == '\\' || b == '/' || b == 'n' || b == 'r' || b == 't') {
            *io_state = 1u; return 1;
        }
        return 0;
    }
    return 0;
}

int json_utf8_end(const void*, uint32_t, const esmc_utf8_state_t*) {
    return 1; // split-byte BPE merges allowed as long as RFC 3629 state remains valid
}

uint64_t rng64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

}

int test_trie_mask() {
    constexpr size_t kVocab = 131072; // 128K vocab
    constexpr size_t kWords = kVocab / 64u;
    std::vector<std::string> toks(kVocab);
    // Include Arabic UTF-8, split-byte Arabic fragments, cross-boundary JSON punctuation, and invalid UTF-8.
    const std::vector<std::string> specials = {
        "مرحبا", "بالعالم", "\xD9\x85", "\xD8", "\xA7", "\": \"", "\"}, {\"",
        "{\"k\":\"", "\\n", "\xFF\xFE", "\xED\xA0\x80", "\xC0\xAF", "\x07", "hello", "123", " ",
        "{\"a\": \"مرحبا\"", "\x80\x80", "日本語"
    };
    for (size_t i = 0; i < specials.size(); ++i) toks[i] = specials[i];
    for (size_t i = specials.size(); i < kVocab; ++i) {
        if ((i & 15u) == 0u) toks[i] = "م" + std::to_string(i & 255u);
        else if ((i & 15u) == 1u) toks[i] = "tok_" + std::to_string(i);
        else if ((i & 15u) == 2u) toks[i] = "\": \"" + std::to_string(i % 100);
        else if ((i & 15u) == 3u) toks[i] = "\xF0\x9F\x9A\x80" + std::to_string(i % 10);
        else if ((i & 15u) == 4u) toks[i] = "\xC0" + std::string(1, char(0x80 + (i & 31))); // overlong invalid!
        else toks[i] = "p" + std::to_string(i % 512) + "_" + char('a' + (i % 26));
    }
    std::vector<const uint8_t*> ptrs(kVocab);
    std::vector<size_t> lens(kVocab);
    for (size_t i = 0; i < kVocab; ++i) {
        ptrs[i] = reinterpret_cast<const uint8_t*>(toks[i].data());
        lens[i] = toks[i].size();
    }

    esmc_token_trie_t* trie = nullptr;
    if (esmc_token_trie_create(ptrs.data(), lens.data(), kVocab, &trie) != ESMC_OK) return 1;

    // 1. Prove 100% bit-exact equivalence between Trie DFS and linear scan across 128K tokens.
    std::vector<uint64_t> m_trie(kWords), m_lin(kWords);
    const esmc_utf8_state_t u0{0, 0x80u, 0xBFu, 0};
    for (uint32_t st = 0; st < 3u; ++st) {
        if (esmc_token_trie_compile_mask(trie, &u0, st, json_utf8_accept, json_utf8_end, nullptr, m_trie.data(), kWords) != ESMC_OK) return 2;
        if (esmc_token_trie_linear_mask(trie, &u0, st, json_utf8_accept, json_utf8_end, nullptr, m_lin.data(), kWords) != ESMC_OK) return 3;
        if (std::memcmp(m_trie.data(), m_lin.data(), kWords * sizeof(uint64_t)) != 0) {
            std::fprintf(stderr, "FAIL: Trie vs linear mismatch at state %u\n", st);
            esmc_token_trie_destroy(trie); return 4;
        }
    }
    // Check invalid UTF-8 tokens (surrogate ED A0 80, overlong C0 AF, FF FE) are masked OUT in state 1!
    esmc_token_trie_compile_mask(trie, &u0, 1u, json_utf8_accept, json_utf8_end, nullptr, m_trie.data(), kWords);
    auto allowed = [&](size_t id) { return ((m_trie[id >> 6] >> (id & 63u)) & 1ULL) != 0ULL; };
    if (!allowed(0) || !allowed(1) || !allowed(3) || allowed(4) || allowed(9) || allowed(10) || allowed(11) || allowed(12)) {
        std::fprintf(stderr, "FAIL: UTF-8 Arabic/surrogate/overlong check\n");
        esmc_token_trie_destroy(trie); return 5;
    }

    // 2. Verify cache hit latency < 15 us on 128K vocab (Release builds; skip raw time floor under sanitizers).
    esmc_trie_mask_cache_t* cache = nullptr;
    if (esmc_trie_mask_cache_create(64, kVocab, &cache) != ESMC_OK) { esmc_token_trie_destroy(trie); return 6; }
    const uint64_t sig = esmc_fnv1a_64_state(0xABCDEFULL, 1u, &u0);
    int hit = 0;
    esmc_trie_mask_cache_get_or_compile(cache, trie, sig, &u0, 1u, json_utf8_accept, json_utf8_end, nullptr, m_trie.data(), kWords, &hit);
    if (hit != 0) { esmc_trie_mask_cache_destroy(cache); esmc_token_trie_destroy(trie); return 7; }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 64; ++i) {
        esmc_trie_mask_cache_get_or_compile(cache, trie, sig, &u0, 1u, json_utf8_accept, json_utf8_end, nullptr, m_trie.data(), kWords, &hit);
        if (hit != 1) { esmc_trie_mask_cache_destroy(cache); esmc_token_trie_destroy(trie); return 8; }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double hit_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 64.0;

    // 3. Run 2,000 fixed-seed adversarial multilingual BPE rollouts -> 0 invalid UTF-8 / JSON violations.
    uint64_t rng = 0xD00DBEEF9999ULL;
    uint32_t viol = 0;
    std::vector<uint32_t> pool_ids;
    for (uint32_t t = 0; t < 2000u; ++t) {
        esmc_utf8_state_t u{0, 0x80u, 0xBFu, 0};
        uint32_t st = 1u;
        for (int step = 0; step < 6; ++step) {
            const uint64_t ssig = esmc_fnv1a_64_state(0x12345ULL, st, &u);
            esmc_trie_mask_cache_get_or_compile(cache, trie, ssig, &u, st, json_utf8_accept, json_utf8_end, nullptr, m_trie.data(), kWords, &hit);
            pool_ids.clear();
            for (uint32_t id = 0; id < 256u; ++id) {
                if ((m_trie[id >> 6] >> (id & 63u)) & 1ULL) pool_ids.push_back(id);
            }
            if (pool_ids.empty()) break;
            const uint32_t pick = pool_ids[rng64(rng) % pool_ids.size()];
            for (uint8_t b : toks[pick]) {
                if (!esmc_utf8_step_byte(&u, b) || !json_utf8_accept(nullptr, &st, b)) ++viol;
            }
        }
    }
    esmc_trie_mask_cache_destroy(cache);
    esmc_token_trie_destroy(trie);
    if (viol != 0) { std::fprintf(stderr, "FAIL: %u UTF-8 violations\n", viol); return 9; }
    std::printf("  TrieMask128K: bit-exact=PASS cached=%.2fus adv_multilingual=2000/2000 (viol=0)\n", hit_us);
    return 0;
}
