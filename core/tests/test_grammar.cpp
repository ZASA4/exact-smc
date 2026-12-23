#include "exact_smc_grammar.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

inline uint64_t next_u64(uint64_t& s) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return s;
}

int run_adversarial_grammar(
    const char* name, const char* ebnf, const std::vector<const char*>& vocab,
    const esmc_env_t* env, uint32_t rollouts, uint64_t seed) {
    esmc_grammar_t* g = nullptr;
    if (esmc_grammar_compile(ebnf, vocab.data(), vocab.size(), &g) != ESMC_OK || !g) {
        std::fprintf(stderr, "FAIL: compile grammar %s\n", name);
        return 1;
    }
    const size_t vs = vocab.size();
    const size_t mw = esmc_grammar_mask_words(g);
    std::vector<uint64_t> mask(mw);
    std::vector<float> logits(vs);
    uint64_t rng = seed;
    uint32_t violations = 0;

    for (uint32_t r = 0; r < rollouts; ++r) {
        esmc_grammar_state_t* st = nullptr;
        if (esmc_grammar_state_create(g, env, &st) != ESMC_OK) { esmc_grammar_destroy(g); return 2; }
        esmc_grammar_state_t* fork_st = nullptr;
        if (esmc_grammar_state_fork(st, &fork_st) != ESMC_OK) {
            esmc_grammar_state_destroy(st); esmc_grammar_destroy(g); return 3;
        }
        for (int step = 0; step < 12; ++step) {
            esmc_grammar_compile_bitmask(st, mask.data(), mw);
            bool any = false;
            for (size_t v = 0; v < vs; ++v) {
                if ((mask[v >> 6] >> (v & 63u)) & 1ULL) any = true;
                logits[v] = ((mask[v >> 6] >> (v & 63u)) & 1ULL)
                    ? float(int(next_u64(rng) % 10u) - 5) : 50.0f;
            }
            if (!any) break;
            if (esmc_grammar_mask_logits(st, logits.data(), vs) != ESMC_OK) { ++violations; break; }
            uint32_t best = 0;
            float best_l = -std::numeric_limits<float>::infinity();
            for (size_t v = 0; v < vs; ++v) {
                if (logits[v] > best_l) { best_l = logits[v]; best = uint32_t(v); }
            }
            if (((mask[best >> 6] >> (best & 63u)) & 1ULL) == 0ULL) { ++violations; break; }
            if (esmc_grammar_advance(st, best) != ESMC_OK) { ++violations; break; }
        }
        esmc_grammar_state_destroy(fork_st);
        esmc_grammar_state_destroy(st);
    }
    esmc_grammar_destroy(g);
    if (violations != 0u) {
        std::fprintf(stderr, "FAIL: grammar %s violations=%u\n", name, violations);
        return 4;
    }
    return 0;
}

}

int test_grammar() {
    const std::vector<const char*> json_vocab = {"{", "}", ":", ",", "\"k\"", "\"v\"", "1", "2", "true", "BAD"};
    const char* json_ebnf =
        "root ::= \"{\" pair (\",\" pair)* \"}\" ;\n"
        "pair ::= \"\\\"k\\\"\" \":\" val ;\n"
        "val ::= \"\\\"v\\\"\" | [0-9]+ | \"true\" ;\n";

    const std::vector<const char*> sql_vocab = {"SELECT", "col_a", "col_b", ",", "FROM", "tbl", "WHERE", "x", "=", "1", ";", "DROP"};
    const char* sql_ebnf =
        "query ::= \"SELECT\" cols \"FROM\" \"tbl\" (\"WHERE\" \"x\" \"=\" [0-9]+)? \";\" ;\n"
        "cols ::= col (\",\" col)* ;\n"
        "col ::= \"col_a\" | \"col_b\" ;\n";

    const std::vector<const char*> mcp_vocab = {"{\"tool\":", "\"", "search", "calc", "shell", "}", "BAD"};
    const char* mcp_ebnf =
        "call ::= \"{\\\"tool\\\":\" \"\\\"\" @tool \"\\\"\" \"}\" ;\n";

    const std::vector<const char*> expr_vocab = {"x", "y", "secret", "+", "*", "1", "2", ";"};
    const char* expr_ebnf =
        "expr ::= term ((\"+\" | \"*\") term)* \";\" ;\n"
        "term ::= @ident | [0-9]+ ;\n";

    esmc_env_t* env = nullptr;
    if (esmc_env_create(&env) != ESMC_OK) return 1;
    esmc_env_allow_tool(env, "search");
    esmc_env_allow_tool(env, "calc");
    esmc_env_bind_symbol(env, "x", ESMC_TYPE_INT);
    esmc_env_bind_symbol(env, "y", ESMC_TYPE_INT);

    const uint64_t live_before = esmc_env_live_nodes();
    if (run_adversarial_grammar("JSON", json_ebnf, json_vocab, env, 500u, 11ULL) != 0) return 2;
    if (run_adversarial_grammar("SQL", sql_ebnf, sql_vocab, env, 500u, 22ULL) != 0) return 3;
    if (run_adversarial_grammar("MCP", mcp_ebnf, mcp_vocab, env, 500u, 33ULL) != 0) return 4;
    if (run_adversarial_grammar("EXPR", expr_ebnf, expr_vocab, env, 500u, 44ULL) != 0) return 5;
    if (esmc_env_live_nodes() != live_before) return 6;

    esmc_grammar_t* g = nullptr;
    if (esmc_grammar_compile(mcp_ebnf, mcp_vocab.data(), mcp_vocab.size(), &g) != ESMC_OK) return 7;
    esmc_grammar_state_t* st = nullptr;
    esmc_grammar_state_create(g, env, &st);
    esmc_grammar_advance(st, 0);
    esmc_grammar_advance(st, 1);
    if (esmc_grammar_advance(st, 4) == ESMC_OK) return 8;
    if (esmc_grammar_advance(st, 2) != ESMC_OK) return 9;
    esmc_grammar_advance(st, 1);
    esmc_grammar_advance(st, 5);
    if (!esmc_grammar_is_complete(st)) return 10;
    esmc_grammar_state_destroy(st);
    esmc_grammar_destroy(g);
    esmc_env_destroy(env);

    std::printf("  Grammar EBNF(JSON/SQL/MCP/EXPR): 2000/2000 adversarial rollouts sound (0 violations)\n");
    return 0;
}
