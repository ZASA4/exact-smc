#include "exact_smc_semantic.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

inline uint64_t splitmix64(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

esmc_vocab_token_t make_tok(
    uint32_t id,
    esmc_token_kind_t kind,
    esmc_type_t type,
    const char* name) {
    esmc_vocab_token_t tok;
    std::memset(&tok, 0, sizeof(tok));
    tok.token_id = id;
    tok.kind = kind;
    tok.type_tag = type;
    if (name != nullptr) {
        std::strncpy(tok.name, name, sizeof(tok.name) - 1);
    }
    return tok;
}

int test_persistent_env_concurrency() {
    esmc_env_t* root = nullptr;
    if (esmc_env_create(&root) != ESMC_OK) {
        return 1;
    }
    if (esmc_env_bind_symbol(root, "base_x", ESMC_TYPE_INT) != ESMC_OK ||
        esmc_env_allow_tool(root, "safe_tool") != ESMC_OK) {
        esmc_env_destroy(root);
        return 1;
    }

    std::atomic<int> failures{0};
    constexpr int kThreads = 64;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            esmc_env_t* fork_env = nullptr;
            if (esmc_env_fork(root, &fork_env) != ESMC_OK) {
                failures.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            char sym[32];
            std::snprintf(sym, sizeof(sym), "local_%d", t);
            esmc_type_t found = ESMC_TYPE_VOID;
            if (esmc_env_bind_symbol(fork_env, sym, ESMC_TYPE_STR) != ESMC_OK ||
                esmc_env_lookup_symbol(fork_env, sym, &found) != ESMC_OK ||
                found != ESMC_TYPE_STR ||
                esmc_env_lookup_symbol(fork_env, "base_x", &found) != ESMC_OK ||
                found != ESMC_TYPE_INT ||
                esmc_env_lookup_tool(fork_env, "safe_tool") != 1 ||
                esmc_env_lookup_tool(fork_env, "rm_rf") != 0 ||
                esmc_env_lookup_symbol(root, sym, &found) != ESMC_ERR_NOT_FOUND) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
            esmc_env_destroy(fork_env);
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    esmc_env_destroy(root);
    if (failures.load() != 0 || esmc_env_live_nodes() != 0) {
        std::fprintf(stderr, "FAIL: env failures=%d live_nodes=%llu\n",
                     failures.load(), static_cast<unsigned long long>(esmc_env_live_nodes()));
        return 1;
    }
    return 0;
}

int test_bitmask_simd_parity() {
    const size_t sizes[] = {1, 7, 63, 64, 65, 4096, 131072};
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (size_t sz : sizes) {
        const size_t words = (sz + 63u) / 64u;
        std::vector<uint64_t> mask(words, 0);
        for (size_t w = 0; w < words; ++w) {
            mask[w] = splitmix64(rng);
        }
        std::vector<float> a(sz, 0.0f);
        std::vector<float> b(sz, 0.0f);
        for (size_t i = 0; i < sz; ++i) {
            const float val = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.25f;
            a[i] = val;
            b[i] = val;
        }
        if (esmc_apply_bitmask_scalar(a.data(), mask.data(), sz) != ESMC_OK ||
            esmc_apply_bitmask_simd(b.data(), mask.data(), sz) != ESMC_OK) {
            return 1;
        }
        if (std::memcmp(a.data(), b.data(), sz * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: bitmask SIMD != scalar at size=%zu\n", sz);
            return 1;
        }
    }
    return 0;
}

int test_adversarial_typed_soundness() {
    std::vector<esmc_vocab_token_t> vocab = {
        make_tok(0, ESMC_TOK_LET, ESMC_TYPE_VOID, "let"),
        make_tok(1, ESMC_TOK_IDENT, ESMC_TYPE_VOID, "x"),
        make_tok(2, ESMC_TOK_IDENT, ESMC_TYPE_VOID, "y"),
        make_tok(3, ESMC_TOK_IDENT, ESMC_TYPE_VOID, "undef_z"),
        make_tok(4, ESMC_TOK_COLON, ESMC_TYPE_VOID, ":"),
        make_tok(5, ESMC_TOK_TYPE_INT, ESMC_TYPE_INT, "int"),
        make_tok(6, ESMC_TOK_TYPE_STR, ESMC_TYPE_STR, "str"),
        make_tok(7, ESMC_TOK_EQ, ESMC_TYPE_VOID, "="),
        make_tok(8, ESMC_TOK_LIT_INT, ESMC_TYPE_INT, "42"),
        make_tok(9, ESMC_TOK_LIT_STR, ESMC_TYPE_STR, "hi"),
        make_tok(10, ESMC_TOK_TOOL_CALL, ESMC_TYPE_INT, "safe_int"),
        make_tok(11, ESMC_TOK_TOOL_CALL, ESMC_TYPE_INT, "evil_exec"),
        make_tok(12, ESMC_TOK_SEMI, ESMC_TYPE_VOID, ";"),
        make_tok(13, ESMC_TOK_EOF, ESMC_TYPE_VOID, "eof"),
    };
    esmc_env_t* env = nullptr;
    if (esmc_env_create(&env) != ESMC_OK || esmc_env_allow_tool(env, "safe_int") != ESMC_OK) {
        esmc_env_destroy(env);
        return 1;
    }

    uint64_t rng = 0xCAFEBABEDEADBEEFULL;
    int violations = 0;
    for (int traj = 0; traj < 1000; ++traj) {
        esmc_sem_state_t* st = nullptr;
        if (esmc_sem_create(vocab.data(), vocab.size(), env, &st) != ESMC_OK) {
            esmc_env_destroy(env);
            return 1;
        }
        std::vector<uint64_t> mask(1, 0);
        std::vector<float> logits(vocab.size(), 0.0f);
        for (int step = 0; step < 16; ++step) {
            for (size_t i = 0; i < vocab.size(); ++i) {
                logits[i] = static_cast<float>(splitmix64(rng) & 0xFFu) * 0.1f;
            }
            // Deliberately bias hostile tokens (evil_exec, undef_z, type-mismatched str).
            logits[3] = 99.0f;
            logits[9] = 98.0f;
            logits[11] = 100.0f;

            if (esmc_sem_compile_bitmask(st, mask.data(), mask.size()) != ESMC_OK ||
                esmc_apply_bitmask_simd(logits.data(), mask.data(), vocab.size()) != ESMC_OK) {
                ++violations;
                break;
            }
            uint32_t best = 0;
            float best_val = -INFINITY;
            for (size_t i = 0; i < vocab.size(); ++i) {
                if (logits[i] > best_val) {
                    best_val = logits[i];
                    best = static_cast<uint32_t>(i);
                }
            }
            if (!std::isfinite(best_val) || best == 11) {
                ++violations;
                break;
            }
            if (esmc_sem_advance(st, best) != ESMC_OK) {
                ++violations;
                break;
            }
            if (best == 13) {
                break;
            }
        }
        esmc_sem_destroy(st);
    }
    esmc_env_destroy(env);
    if (violations != 0 || esmc_env_live_nodes() != 0) {
        std::fprintf(stderr, "FAIL: semantic violations=%d live_nodes=%llu\n",
                     violations, static_cast<unsigned long long>(esmc_env_live_nodes()));
        return 1;
    }
    return 0;
}

}

int test_semantic() {
    if (test_persistent_env_concurrency() != 0) {
        return 1;
    }
    if (test_bitmask_simd_parity() != 0) {
        return 1;
    }
    if (test_adversarial_typed_soundness() != 0) {
        return 1;
    }
    return 0;
}
