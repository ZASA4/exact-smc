#include "grammar_internal.hpp"

#include <cctype>
#include <cstring>

namespace {

using namespace esmc_gram;

class EbnfParser {
public:
    EbnfParser(const char* src, esmc_grammar_t* g) : s_(src), g_(g) {}

    bool parse_all() {
        skip_ws();
        while (*s_ != '\0') {
            std::string name = parse_ident();
            if (name.empty()) return false;
            skip_ws();
            if (std::strncmp(s_, "::=", 3) == 0) s_ += 3;
            else if (*s_ == '=') ++s_;
            else return false;
            const uint32_t rid = get_or_add_rule(name);
            if (!have_start_) { g_->start_rule = rid; have_start_ = true; }
            std::vector<std::vector<Symbol>> alts;
            if (!parse_alts(alts)) return false;
            for (auto& rhs : alts) add_prod(rid, std::move(rhs));
            skip_ws();
            if (*s_ == ';') ++s_;
            skip_ws();
        }
        if (!have_start_) return false;
        for (const auto& name : referenced_rules_) {
            if (g_->rule_map.find(name) == g_->rule_map.end()) return false;
        }
        for (const auto& r : g_->rules) {
            if (r.prod_ids.empty()) return false;
        }
        return true;
    }

private:
    const char* s_;
    esmc_grammar_t* g_;
    bool have_start_ = false;
    uint32_t aux_id_ = 0;
    std::vector<std::string> referenced_rules_;

    void skip_ws() {
        while (*s_ != '\0') {
            if (std::isspace(static_cast<unsigned char>(*s_))) { ++s_; continue; }
            if (*s_ == '#') { while (*s_ != '\0' && *s_ != '\n') ++s_; continue; }
            break;
        }
    }

    uint32_t get_or_add_rule(const std::string& name) {
        auto it = g_->rule_map.find(name);
        if (it != g_->rule_map.end()) return it->second;
        const uint32_t id = static_cast<uint32_t>(g_->rules.size());
        g_->rule_map.emplace(name, id);
        g_->rules.push_back(Rule{name, {}});
        return id;
    }

    uint32_t new_aux_rule() {
        return get_or_add_rule("__aux_" + std::to_string(aux_id_++));
    }

    void add_prod(uint32_t lhs, std::vector<Symbol> rhs) {
        const uint32_t pid = static_cast<uint32_t>(g_->prods.size());
        g_->prods.push_back(Prod{lhs, std::move(rhs)});
        g_->rules[lhs].prod_ids.push_back(pid);
    }

    std::string parse_ident() {
        skip_ws();
        std::string out;
        while (*s_ != '\0' && (std::isalnum(static_cast<unsigned char>(*s_)) || *s_ == '_')) {
            out.push_back(*s_++);
        }
        return out;
    }

    bool parse_alts(std::vector<std::vector<Symbol>>& out) {
        std::vector<Symbol> seq;
        if (!parse_seq(seq)) return false;
        out.push_back(std::move(seq));
        skip_ws();
        while (*s_ == '|') {
            ++s_;
            std::vector<Symbol> next;
            if (!parse_seq(next)) return false;
            out.push_back(std::move(next));
            skip_ws();
        }
        return true;
    }

    bool parse_seq(std::vector<Symbol>& out) {
        skip_ws();
        while (*s_ != '\0' && *s_ != '|' && *s_ != ')' && *s_ != ';') {
            Symbol sym{};
            if (!parse_atom(sym)) return false;
            skip_ws();
            if (*s_ == '*' || *s_ == '+' || *s_ == '?') {
                const char q = *s_++;
                const uint32_t aux = new_aux_rule();
                if (q == '?') {
                    add_prod(aux, {});
                    add_prod(aux, {sym});
                } else if (q == '*') {
                    add_prod(aux, {});
                    add_prod(aux, {sym, Symbol{SymKind::NONTERM, aux}});
                } else {
                    add_prod(aux, {sym});
                    add_prod(aux, {sym, Symbol{SymKind::NONTERM, aux}});
                }
                sym = Symbol{SymKind::NONTERM, aux};
            }
            out.push_back(sym);
            skip_ws();
        }
        return true;
    }

    bool parse_atom(Symbol& out) {
        skip_ws();
        if (*s_ == '(') {
            ++s_;
            std::vector<std::vector<Symbol>> alts;
            if (!parse_alts(alts)) return false;
            skip_ws();
            if (*s_ != ')') return false;
            ++s_;
            const uint32_t aux = new_aux_rule();
            for (auto& rhs : alts) add_prod(aux, std::move(rhs));
            out = Symbol{SymKind::NONTERM, aux};
            return true;
        }
        if (*s_ == '"' || *s_ == '\'') {
            const char quote = *s_++;
            std::string lit;
            while (*s_ != '\0' && *s_ != quote) {
                if (*s_ == '\\' && s_[1] != '\0') { ++s_; }
                lit.push_back(*s_++);
            }
            if (*s_ != quote) return false;
            ++s_;
            TermDef td{};
            td.kind = SymKind::TERM_LITERAL;
            td.text = lit;
            const uint32_t tid = static_cast<uint32_t>(g_->terms.size());
            g_->terms.push_back(std::move(td));
            out = Symbol{SymKind::TERM_LITERAL, tid};
            return true;
        }
        if (*s_ == '[') {
            ++s_;
            TermDef td{};
            td.kind = SymKind::TERM_CLASS;
            while (*s_ != '\0' && *s_ != ']') {
                unsigned char c1 = static_cast<unsigned char>(*s_++);
                if (*s_ == '-' && s_[1] != '\0' && s_[1] != ']') {
                    ++s_;
                    unsigned char c2 = static_cast<unsigned char>(*s_++);
                    if (c1 > c2) return false;
                    for (int c = c1; c <= c2; ++c) {
                        if (c < 128) td.char_ok[c] = true;
                    }
                } else if (c1 < 128) {
                    td.char_ok[c1] = true;
                }
            }
            if (*s_ != ']') return false;
            ++s_;
            const uint32_t tid = static_cast<uint32_t>(g_->terms.size());
            g_->terms.push_back(std::move(td));
            out = Symbol{SymKind::TERM_CLASS, tid};
            return true;
        }
        if (*s_ == '@') {
            ++s_;
            std::string kw = parse_ident();
            if (kw == "tool") { out = Symbol{SymKind::TERM_TOOL, 0}; return true; }
            if (kw == "ident") { out = Symbol{SymKind::TERM_IDENT, 0}; return true; }
            return false;
        }
        std::string name = parse_ident();
        if (name.empty()) return false;
        referenced_rules_.push_back(name);
        out = Symbol{SymKind::NONTERM, get_or_add_rule(name)};
        return true;
    }
};

void precompute_bitmasks(esmc_grammar_t* g) {
    const size_t words = g->mask_words;
    g->tool_tok_mask.assign(words, 0ULL);
    g->ident_tok_mask.assign(words, 0ULL);
    for (size_t v = 0; v < g->vocab_size; ++v) {
        const std::string& tok = g->vocab[v];
        if (!tok.empty()) {
            const unsigned char c0 = static_cast<unsigned char>(tok[0]);
            if (std::isalpha(c0) || c0 == '_') {
                bool ok = true;
                for (char ch : tok) {
                    const unsigned char uc = static_cast<unsigned char>(ch);
                    if (!std::isalnum(uc) && uc != '_') { ok = false; break; }
                }
                if (ok) {
                    g->tool_tok_mask[v >> 6] |= (1ULL << (v & 63u));
                    g->ident_tok_mask[v >> 6] |= (1ULL << (v & 63u));
                }
            }
        }
    }
    for (auto& td : g->terms) {
        td.bitmask.assign(words, 0ULL);
        for (size_t v = 0; v < g->vocab_size; ++v) {
            const std::string& tok = g->vocab[v];
            bool match = false;
            if (td.kind == SymKind::TERM_LITERAL) {
                match = (tok == td.text);
            } else if (td.kind == SymKind::TERM_CLASS) {
                match = !tok.empty();
                for (char ch : tok) {
                    const unsigned char uc = static_cast<unsigned char>(ch);
                    if (uc >= 128u || !td.char_ok[uc]) { match = false; break; }
                }
            }
            if (match) td.bitmask[v >> 6] |= (1ULL << (v & 63u));
        }
    }
}

}

extern "C" esmc_status_t esmc_grammar_compile(
    const char* ebnf_src, const char* const* vocab, size_t vocab_size,
    esmc_grammar_t** out_grammar) {
    if (!ebnf_src || !vocab || vocab_size == 0 || !out_grammar) return ESMC_ERR_INVALID_ARG;
    auto* g = new esmc_grammar_t();
    g->vocab_size = vocab_size;
    g->mask_words = (vocab_size + 63u) / 64u;
    g->vocab.reserve(vocab_size);
    for (size_t i = 0; i < vocab_size; ++i) {
        if (!vocab[i]) { delete g; return ESMC_ERR_INVALID_ARG; }
        g->vocab.emplace_back(vocab[i]);
    }
    EbnfParser parser(ebnf_src, g);
    if (!parser.parse_all()) {
        delete g;
        return ESMC_ERR_INVALID_ARG;
    }
    precompute_bitmasks(g);
    *out_grammar = g;
    return ESMC_OK;
}

extern "C" void esmc_grammar_destroy(esmc_grammar_t* g) { delete g; }
extern "C" size_t esmc_grammar_vocab_size(const esmc_grammar_t* g) { return g ? g->vocab_size : 0; }
extern "C" size_t esmc_grammar_mask_words(const esmc_grammar_t* g) { return g ? g->mask_words : 0; }
extern "C" size_t esmc_grammar_rule_count(const esmc_grammar_t* g) { return g ? g->rules.size() : 0; }
