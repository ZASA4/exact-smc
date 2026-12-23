#ifndef EXACT_SMC_GRAMMAR_INTERNAL_HPP
#define EXACT_SMC_GRAMMAR_INTERNAL_HPP

#include "exact_smc_grammar.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace esmc_gram {

enum class SymKind : uint8_t {
    NONTERM = 0,
    TERM_LITERAL = 1,
    TERM_CLASS = 2,
    TERM_TOOL = 3,
    TERM_IDENT = 4
};

struct Symbol {
    SymKind kind = SymKind::NONTERM;
    uint32_t id = 0;
};

struct Prod {
    uint32_t lhs = 0;
    std::vector<Symbol> rhs;
};

struct Rule {
    std::string name;
    std::vector<uint32_t> prod_ids;
};

struct TermDef {
    SymKind kind = SymKind::TERM_LITERAL;
    std::string text;
    bool char_ok[128]{};
    std::vector<uint64_t> bitmask;
};

struct EarleyItem {
    uint32_t prod_id = 0;
    uint32_t dot = 0;
    uint32_t origin = 0;
    bool operator==(const EarleyItem& o) const {
        return prod_id == o.prod_id && dot == o.dot && origin == o.origin;
    }
};

struct EarleyItemHash {
    size_t operator()(const EarleyItem& it) const {
        uint64_t h = (uint64_t(it.prod_id) << 32) ^ (uint64_t(it.dot) << 16) ^ it.origin;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        return static_cast<size_t>(h);
    }
};

struct Column {
    uint32_t pos = 0;
    std::shared_ptr<const Column> prev;
    std::vector<EarleyItem> items;
};

}

struct esmc_grammar_t {
    std::vector<esmc_gram::Rule> rules;
    std::unordered_map<std::string, uint32_t> rule_map;
    std::vector<esmc_gram::Prod> prods;
    std::vector<esmc_gram::TermDef> terms;
    std::vector<std::string> vocab;
    size_t vocab_size = 0;
    size_t mask_words = 0;
    uint32_t start_rule = 0;
    std::vector<uint64_t> tool_tok_mask;
    std::vector<uint64_t> ident_tok_mask;
};

struct esmc_grammar_state_t {
    const esmc_grammar_t* g = nullptr;
    esmc_env_t* env = nullptr;
    std::shared_ptr<const esmc_gram::Column> col;
    std::vector<uint64_t> cached_mask;
    bool complete = false;
};

#endif
