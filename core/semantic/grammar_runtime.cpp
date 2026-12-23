#include "grammar_internal.hpp"

#include <cstring>
#include <unordered_set>

namespace {

using namespace esmc_gram;

const Column* find_col(const Column* head, uint32_t target_pos) {
    const Column* cur = head;
    while (cur != nullptr && cur->pos > target_pos) cur = cur->prev.get();
    return (cur != nullptr && cur->pos == target_pos) ? cur : nullptr;
}

void run_closure(const esmc_grammar_t* g, Column* col, std::unordered_set<EarleyItem, EarleyItemHash>& seen) {
    for (size_t idx = 0; idx < col->items.size(); ++idx) {
        const EarleyItem it = col->items[idx];
        const Prod& prod = g->prods[it.prod_id];
        if (it.dot < prod.rhs.size()) {
            const Symbol& sym = prod.rhs[it.dot];
            if (sym.kind == SymKind::NONTERM) {
                for (uint32_t pid : g->rules[sym.id].prod_ids) {
                    const EarleyItem pred{pid, 0u, col->pos};
                    if (seen.insert(pred).second) col->items.push_back(pred);
                }
            }
        } else {
            const Column* orig = (it.origin == col->pos) ? col : find_col(col, it.origin);
            if (!orig) continue;
            const uint32_t orig_count = orig->items.size();
            for (uint32_t j = 0; j < orig_count; ++j) {
                const EarleyItem wait = orig->items[j];
                const Prod& wprod = g->prods[wait.prod_id];
                if (wait.dot < wprod.rhs.size() &&
                    wprod.rhs[wait.dot].kind == SymKind::NONTERM &&
                    wprod.rhs[wait.dot].id == prod.lhs) {
                    const EarleyItem adv{wait.prod_id, wait.dot + 1u, wait.origin};
                    if (seen.insert(adv).second) col->items.push_back(adv);
                }
            }
        }
    }
}

void refresh_mask_and_complete(esmc_grammar_state_t* st) {
    const esmc_grammar_t* g = st->g;
    std::fill(st->cached_mask.begin(), st->cached_mask.end(), 0ULL);
    st->complete = false;
    for (const auto& it : st->col->items) {
        const Prod& prod = g->prods[it.prod_id];
        if (it.dot == prod.rhs.size()) {
            if (prod.lhs == g->start_rule && it.origin == 0u) st->complete = true;
            continue;
        }
        const Symbol& sym = prod.rhs[it.dot];
        if (sym.kind == SymKind::TERM_LITERAL || sym.kind == SymKind::TERM_CLASS) {
            const auto& bm = g->terms[sym.id].bitmask;
            for (size_t w = 0; w < g->mask_words; ++w) st->cached_mask[w] |= bm[w];
        } else if (sym.kind == SymKind::TERM_TOOL && st->env != nullptr) {
            for (size_t v = 0; v < g->vocab_size; ++v) {
                if ((g->tool_tok_mask[v >> 6] >> (v & 63u)) & 1ULL) {
                    if (esmc_env_lookup_tool(st->env, g->vocab[v].c_str())) {
                        st->cached_mask[v >> 6] |= (1ULL << (v & 63u));
                    }
                }
            }
        } else if (sym.kind == SymKind::TERM_IDENT && st->env != nullptr) {
            for (size_t v = 0; v < g->vocab_size; ++v) {
                if ((g->ident_tok_mask[v >> 6] >> (v & 63u)) & 1ULL) {
                    esmc_type_t dummy = ESMC_TYPE_VOID;
                    if (esmc_env_lookup_symbol(st->env, g->vocab[v].c_str(), &dummy) == ESMC_OK) {
                        st->cached_mask[v >> 6] |= (1ULL << (v & 63u));
                    }
                }
            }
        }
    }
}

bool token_matches_sym(
    const esmc_grammar_t* g, const esmc_env_t* env, const Symbol& sym, uint32_t tok_id) {
    if (sym.kind == SymKind::TERM_LITERAL || sym.kind == SymKind::TERM_CLASS) {
        return ((g->terms[sym.id].bitmask[tok_id >> 6] >> (tok_id & 63u)) & 1ULL) != 0ULL;
    }
    if (sym.kind == SymKind::TERM_TOOL) {
        if (!env || ((g->tool_tok_mask[tok_id >> 6] >> (tok_id & 63u)) & 1ULL) == 0ULL) return false;
        return esmc_env_lookup_tool(env, g->vocab[tok_id].c_str()) != 0;
    }
    if (sym.kind == SymKind::TERM_IDENT) {
        if (!env || ((g->ident_tok_mask[tok_id >> 6] >> (tok_id & 63u)) & 1ULL) == 0ULL) return false;
        esmc_type_t dummy = ESMC_TYPE_VOID;
        return esmc_env_lookup_symbol(env, g->vocab[tok_id].c_str(), &dummy) == ESMC_OK;
    }
    return false;
}

}

extern "C" esmc_status_t esmc_grammar_state_create(
    const esmc_grammar_t* g, const esmc_env_t* initial_env, esmc_grammar_state_t** out_state) {
    if (!g || !out_state) return ESMC_ERR_INVALID_ARG;
    auto* st = new esmc_grammar_state_t();
    st->g = g;
    if (initial_env != nullptr) {
        const esmc_status_t rc = esmc_env_fork(initial_env, &st->env);
        if (rc != ESMC_OK) { delete st; return rc; }
    } else {
        const esmc_status_t rc = esmc_env_create(&st->env);
        if (rc != ESMC_OK) { delete st; return rc; }
    }
    auto c0 = std::make_shared<Column>();
    c0->pos = 0u;
    std::unordered_set<EarleyItem, EarleyItemHash> seen;
    for (uint32_t pid : g->rules[g->start_rule].prod_ids) {
        const EarleyItem it{pid, 0u, 0u};
        if (seen.insert(it).second) c0->items.push_back(it);
    }
    run_closure(g, c0.get(), seen);
    st->col = std::move(c0);
    st->cached_mask.assign(g->mask_words, 0ULL);
    refresh_mask_and_complete(st);
    *out_state = st;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_grammar_state_fork(
    const esmc_grammar_state_t* src, esmc_grammar_state_t** out_state) {
    if (!src || !out_state) return ESMC_ERR_INVALID_ARG;
    auto* st = new esmc_grammar_state_t();
    st->g = src->g;
    st->col = src->col;
    st->cached_mask = src->cached_mask;
    st->complete = src->complete;
    const esmc_status_t rc = esmc_env_fork(src->env, &st->env);
    if (rc != ESMC_OK) { delete st; return rc; }
    *out_state = st;
    return ESMC_OK;
}

extern "C" void esmc_grammar_state_destroy(esmc_grammar_state_t* st) {
    if (!st) return;
    if (st->env) esmc_env_destroy(st->env);
    delete st;
}

extern "C" esmc_status_t esmc_grammar_compile_bitmask(
    const esmc_grammar_state_t* st, uint64_t* out_mask_bits, size_t mask_words) {
    if (!st || !out_mask_bits || mask_words < st->g->mask_words) return ESMC_ERR_INVALID_ARG;
    std::memcpy(out_mask_bits, st->cached_mask.data(), st->g->mask_words * sizeof(uint64_t));
    if (mask_words > st->g->mask_words) {
        std::memset(out_mask_bits + st->g->mask_words, 0,
                    (mask_words - st->g->mask_words) * sizeof(uint64_t));
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_grammar_advance(esmc_grammar_state_t* st, uint32_t token_id) {
    if (!st || token_id >= st->g->vocab_size) return ESMC_ERR_INVALID_ARG;
    if (((st->cached_mask[token_id >> 6] >> (token_id & 63u)) & 1ULL) == 0ULL) {
        return ESMC_ERR_INVALID_ARG;
    }
    const esmc_grammar_t* g = st->g;
    auto next = std::make_shared<Column>();
    next->pos = st->col->pos + 1u;
    next->prev = st->col;
    std::unordered_set<EarleyItem, EarleyItemHash> seen;
    for (const auto& it : st->col->items) {
        const Prod& prod = g->prods[it.prod_id];
        if (it.dot < prod.rhs.size() &&
            token_matches_sym(g, st->env, prod.rhs[it.dot], token_id)) {
            const EarleyItem adv{it.prod_id, it.dot + 1u, it.origin};
            if (seen.insert(adv).second) next->items.push_back(adv);
        }
    }
    if (next->items.empty()) return ESMC_ERR_INVALID_ARG;
    run_closure(g, next.get(), seen);
    st->col = std::move(next);
    refresh_mask_and_complete(st);
    return ESMC_OK;
}

extern "C" int esmc_grammar_is_complete(const esmc_grammar_state_t* st) {
    return (st && st->complete) ? 1 : 0;
}

extern "C" esmc_status_t esmc_grammar_mask_logits(
    const esmc_grammar_state_t* st, float* logits, size_t vocab_size) {
    if (!st || !logits || vocab_size != st->g->vocab_size) return ESMC_ERR_INVALID_ARG;
    return esmc_apply_bitmask_simd(logits, st->cached_mask.data(), vocab_size);
}
