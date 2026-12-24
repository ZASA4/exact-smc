#include "exact_smc_trie_mask.h"

#include <cstring>
#include <list>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

namespace {

struct TrieNode {
    uint8_t byte = 0;
    int32_t first_child = -1;
    int32_t next_sibling = -1;
    int32_t first_tok = -1;
};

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

struct DfsFrame {
    int32_t node;
    esmc_utf8_state_t utf8;
    uint32_t state;
};

}

struct esmc_token_trie_t {
    std::vector<TrieNode> nodes;
    std::vector<int32_t> next_tok;
    std::vector<std::vector<uint8_t>> raw_tokens;
    size_t vocab_size = 0;
};

struct esmc_trie_mask_cache_t {
    std::mutex mu;
    size_t max_entries = 0;
    size_t mask_words = 0;
    std::list<uint64_t> lru;
    std::unordered_map<uint64_t, std::pair<AlignedMask, std::list<uint64_t>::iterator>> map;
};

extern "C" int esmc_utf8_step_byte(esmc_utf8_state_t* st, uint8_t b) {
    if (!st) return 0;
    if (st->expected_cont > 0u) {
        if (b < st->min_cont || b > st->max_cont) return 0;
        st->expected_cont--;
        st->min_cont = 0x80u;
        st->max_cont = 0xBFu;
        return 1;
    }
    if (b <= 0x7Fu) {
        st->min_cont = 0x80u; st->max_cont = 0xBFu;
        return 1;
    }
    if (b >= 0xC2u && b <= 0xDFu) {
        st->expected_cont = 1u; st->min_cont = 0x80u; st->max_cont = 0xBFu;
        return 1;
    }
    if (b == 0xE0u) {
        st->expected_cont = 2u; st->min_cont = 0xA0u; st->max_cont = 0xBFu;
        return 1;
    }
    if ((b >= 0xE1u && b <= 0xECu) || (b >= 0xEEu && b <= 0xEFu)) {
        st->expected_cont = 2u; st->min_cont = 0x80u; st->max_cont = 0xBFu;
        return 1;
    }
    if (b == 0xEDu) {
        st->expected_cont = 2u; st->min_cont = 0x80u; st->max_cont = 0x9Fu;
        return 1;
    }
    if (b == 0xF0u) {
        st->expected_cont = 3u; st->min_cont = 0x90u; st->max_cont = 0xBFu;
        return 1;
    }
    if (b >= 0xF1u && b <= 0xF3u) {
        st->expected_cont = 3u; st->min_cont = 0x80u; st->max_cont = 0xBFu;
        return 1;
    }
    if (b == 0xF4u) {
        st->expected_cont = 3u; st->min_cont = 0x80u; st->max_cont = 0x8Fu;
        return 1;
    }
    return 0;
}

extern "C" uint32_t esmc_utf8_state_sig(const esmc_utf8_state_t* st) {
    if (!st) return 0u;
    return uint32_t(st->expected_cont) | (uint32_t(st->min_cont) << 8) | (uint32_t(st->max_cont) << 16);
}

extern "C" uint64_t esmc_fnv1a_64_state(uint64_t grammar_hash, uint32_t gstate, const esmc_utf8_state_t* utf8) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v & 0xFFULL);
            h *= 1099511628211ULL;
            v >>= 8;
        }
    };
    mix(grammar_hash);
    mix(uint64_t(gstate));
    mix(uint64_t(esmc_utf8_state_sig(utf8)));
    return h;
}

extern "C" esmc_status_t esmc_token_trie_create(
    const uint8_t* const* token_bytes, const size_t* token_lens,
    size_t vocab_size, esmc_token_trie_t** out_trie) {
    if (!out_trie || vocab_size == 0 || !token_bytes || !token_lens) return ESMC_ERR_INVALID_ARG;
    auto* t = new esmc_token_trie_t();
    t->vocab_size = vocab_size;
    t->nodes.reserve(vocab_size + 1024u);
    t->nodes.push_back(TrieNode{});
    t->next_tok.assign(vocab_size, -1);
    t->raw_tokens.resize(vocab_size);

    for (size_t tid = 0; tid < vocab_size; ++tid) {
        const size_t len = token_lens[tid];
        if (len > 0 && !token_bytes[tid]) { delete t; return ESMC_ERR_INVALID_ARG; }
        t->raw_tokens[tid].assign(token_bytes[tid], token_bytes[tid] + len);
        int32_t cur = 0;
        for (size_t k = 0; k < len; ++k) {
            const uint8_t b = token_bytes[tid][k];
            int32_t child = t->nodes[cur].first_child;
            while (child >= 0 && t->nodes[child].byte != b) {
                child = t->nodes[child].next_sibling;
            }
            if (child < 0) {
                const int32_t nid = static_cast<int32_t>(t->nodes.size());
                TrieNode n;
                n.byte = b;
                n.next_sibling = t->nodes[cur].first_child;
                t->nodes.push_back(n);
                t->nodes[cur].first_child = nid;
                child = nid;
            }
            cur = child;
        }
        t->next_tok[tid] = t->nodes[cur].first_tok;
        t->nodes[cur].first_tok = static_cast<int32_t>(tid);
    }
    *out_trie = t;
    return ESMC_OK;
}

extern "C" void esmc_token_trie_destroy(esmc_token_trie_t* trie) { delete trie; }
extern "C" size_t esmc_token_trie_vocab_size(const esmc_token_trie_t* trie) { return trie ? trie->vocab_size : 0u; }
extern "C" size_t esmc_token_trie_node_count(const esmc_token_trie_t* trie) { return trie ? trie->nodes.size() : 0u; }

extern "C" esmc_status_t esmc_token_trie_compile_mask(
    const esmc_token_trie_t* trie, const esmc_utf8_state_t* start_utf8, uint32_t start_state,
    esmc_byte_accept_fn accept_fn, esmc_byte_end_fn end_fn, const void* user_ctx,
    uint64_t* out_mask_words, size_t mask_words) {
    if (!trie || !out_mask_words) return ESMC_ERR_INVALID_ARG;
    const size_t need = (trie->vocab_size + 63u) / 64u;
    if (mask_words < need) return ESMC_ERR_INVALID_ARG;
    std::memset(out_mask_words, 0, need * sizeof(uint64_t));

    const esmc_utf8_state_t u0 = start_utf8 ? *start_utf8 : esmc_utf8_state_t{0, 0x80u, 0xBFu, 0};
    std::vector<DfsFrame> stack;
    stack.reserve(256);
    stack.push_back(DfsFrame{0, u0, start_state});

    while (!stack.empty()) {
        const DfsFrame f = stack.back();
        stack.pop_back();
        const TrieNode& nd = trie->nodes[f.node];
        if (nd.first_tok >= 0 && (!end_fn || end_fn(user_ctx, f.state, &f.utf8))) {
            for (int32_t tid = nd.first_tok; tid >= 0; tid = trie->next_tok[tid]) {
                out_mask_words[size_t(tid) >> 6] |= (1ULL << (size_t(tid) & 63u));
            }
        }
        for (int32_t ch = nd.first_child; ch >= 0; ch = trie->nodes[ch].next_sibling) {
            const uint8_t b = trie->nodes[ch].byte;
            esmc_utf8_state_t nu = f.utf8;
            if (!esmc_utf8_step_byte(&nu, b)) continue;
            uint32_t ns = f.state;
            if (accept_fn && !accept_fn(user_ctx, &ns, b)) continue;
            stack.push_back(DfsFrame{ch, nu, ns});
        }
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_token_trie_linear_mask(
    const esmc_token_trie_t* trie, const esmc_utf8_state_t* start_utf8, uint32_t start_state,
    esmc_byte_accept_fn accept_fn, esmc_byte_end_fn end_fn, const void* user_ctx,
    uint64_t* out_mask_words, size_t mask_words) {
    if (!trie || !out_mask_words) return ESMC_ERR_INVALID_ARG;
    const size_t need = (trie->vocab_size + 63u) / 64u;
    if (mask_words < need) return ESMC_ERR_INVALID_ARG;
    std::memset(out_mask_words, 0, need * sizeof(uint64_t));
    const esmc_utf8_state_t u0 = start_utf8 ? *start_utf8 : esmc_utf8_state_t{0, 0x80u, 0xBFu, 0};

    for (size_t tid = 0; tid < trie->vocab_size; ++tid) {
        esmc_utf8_state_t u = u0;
        uint32_t st = start_state;
        bool ok = true;
        for (uint8_t b : trie->raw_tokens[tid]) {
            if (!esmc_utf8_step_byte(&u, b)) { ok = false; break; }
            if (accept_fn && !accept_fn(user_ctx, &st, b)) { ok = false; break; }
        }
        if (ok && (!end_fn || end_fn(user_ctx, st, &u))) {
            out_mask_words[tid >> 6] |= (1ULL << (tid & 63u));
        }
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_trie_mask_cache_create(
    size_t max_entries, size_t vocab_size, esmc_trie_mask_cache_t** out_cache) {
    if (!out_cache || max_entries == 0 || vocab_size == 0) return ESMC_ERR_INVALID_ARG;
    auto* c = new esmc_trie_mask_cache_t();
    c->max_entries = max_entries;
    c->mask_words = (vocab_size + 63u) / 64u;
    *out_cache = c;
    return ESMC_OK;
}

extern "C" void esmc_trie_mask_cache_destroy(esmc_trie_mask_cache_t* cache) { delete cache; }

extern "C" esmc_status_t esmc_trie_mask_cache_get_or_compile(
    esmc_trie_mask_cache_t* cache, const esmc_token_trie_t* trie, uint64_t state_sig,
    const esmc_utf8_state_t* start_utf8, uint32_t start_state,
    esmc_byte_accept_fn accept_fn, esmc_byte_end_fn end_fn, const void* user_ctx,
    uint64_t* out_mask_words, size_t mask_words, int* out_cache_hit) {
    if (!cache || !trie || !out_mask_words || mask_words < cache->mask_words) return ESMC_ERR_INVALID_ARG;
    {
        std::lock_guard<std::mutex> lk(cache->mu);
        auto it = cache->map.find(state_sig);
        if (it != cache->map.end()) {
            cache->lru.splice(cache->lru.begin(), cache->lru, it->second.second);
            std::memcpy(out_mask_words, it->second.first.ptr, cache->mask_words * sizeof(uint64_t));
            if (out_cache_hit) *out_cache_hit = 1;
            return ESMC_OK;
        }
    }
    AlignedMask compiled(cache->mask_words);
    const esmc_status_t rc = esmc_token_trie_compile_mask(
        trie, start_utf8, start_state, accept_fn, end_fn, user_ctx, compiled.ptr, cache->mask_words);
    if (rc != ESMC_OK) return rc;
    std::memcpy(out_mask_words, compiled.ptr, cache->mask_words * sizeof(uint64_t));
    {
        std::lock_guard<std::mutex> lk(cache->mu);
        if (cache->map.find(state_sig) == cache->map.end()) {
            if (cache->map.size() >= cache->max_entries && !cache->lru.empty()) {
                const uint64_t old = cache->lru.back();
                cache->lru.pop_back();
                cache->map.erase(old);
            }
            cache->lru.push_front(state_sig);
            cache->map.emplace(state_sig, std::make_pair(std::move(compiled), cache->lru.begin()));
        }
    }
    if (out_cache_hit) *out_cache_hit = 0;
    return ESMC_OK;
}
