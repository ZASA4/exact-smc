#ifndef EXACT_SMC_TOKENIZER_CLASSIFY_HPP
#define EXACT_SMC_TOKENIZER_CLASSIFY_HPP

#include "exact_smc_tokenizer.h"

#include <cctype>
#include <cstring>
#include <string>

namespace esmc_tok_internal {

inline size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80u) == 0) return 1;
    if ((c & 0xE0u) == 0xC0u) return 2;
    if ((c & 0xF0u) == 0xE0u) return 3;
    if ((c & 0xF8u) == 0xF0u) return 4;
    return 1;
}

inline bool is_int_literal(const std::string& s) {
    if (s.empty()) return false;
    size_t i = (s[0] == '-') ? 1u : 0u;
    if (i == s.size()) return false;
    for (; i < s.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    }
    return true;
}

inline bool is_float_literal(const std::string& s) {
    if (s.size() < 3) return false;
    size_t i = (s[0] == '-') ? 1u : 0u;
    bool has_dot = false;
    size_t digits = 0;
    for (; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '.' && !has_dot) has_dot = true;
        else if (std::isdigit(c)) ++digits;
        else return false;
    }
    return has_dot && digits > 0;
}

inline void classify_token(const std::string& s, uint32_t id, uint32_t eos_id, esmc_vocab_token_t* out) {
    std::memset(out, 0, sizeof(*out));
    out->token_id = id;
    std::string name = s;
    if (id == eos_id || s == "eof" || s == "</s>") { out->kind = ESMC_TOK_EOF; out->type_tag = ESMC_TYPE_VOID; }
    else if (s == "let") { out->kind = ESMC_TOK_LET; out->type_tag = ESMC_TYPE_VOID; }
    else if (s == ":") { out->kind = ESMC_TOK_COLON; out->type_tag = ESMC_TYPE_VOID; }
    else if (s == "int") { out->kind = ESMC_TOK_TYPE_INT; out->type_tag = ESMC_TYPE_INT; }
    else if (s == "float") { out->kind = ESMC_TOK_TYPE_FLOAT; out->type_tag = ESMC_TYPE_FLOAT; }
    else if (s == "bool") { out->kind = ESMC_TOK_TYPE_BOOL; out->type_tag = ESMC_TYPE_BOOL; }
    else if (s == "str") { out->kind = ESMC_TOK_TYPE_STR; out->type_tag = ESMC_TYPE_STR; }
    else if (s == "fn") { out->kind = ESMC_TOK_TYPE_FN; out->type_tag = ESMC_TYPE_FN; }
    else if (s == "=") { out->kind = ESMC_TOK_EQ; out->type_tag = ESMC_TYPE_VOID; }
    else if (s == ";") { out->kind = ESMC_TOK_SEMI; out->type_tag = ESMC_TYPE_VOID; }
    else if (s == "true" || s == "false") { out->kind = ESMC_TOK_LIT_BOOL; out->type_tag = ESMC_TYPE_BOOL; }
    else if (is_int_literal(s)) { out->kind = ESMC_TOK_LIT_INT; out->type_tag = ESMC_TYPE_INT; }
    else if (is_float_literal(s)) { out->kind = ESMC_TOK_LIT_FLOAT; out->type_tag = ESMC_TYPE_FLOAT; }
    else if (s.size() >= 2 && s.front() == '"' && s.back() == '"') { out->kind = ESMC_TOK_LIT_STR; out->type_tag = ESMC_TYPE_STR; }
    else if (s.rfind("tool:", 0) == 0) { out->kind = ESMC_TOK_TOOL_CALL; out->type_tag = ESMC_TYPE_INT; name = s.substr(5); }
    else if (s.size() > 2 && s.compare(s.size() - 2, 2, "()") == 0) { out->kind = ESMC_TOK_TOOL_CALL; out->type_tag = ESMC_TYPE_INT; name = s.substr(0, s.size() - 2); }
    else { out->kind = ESMC_TOK_IDENT; out->type_tag = ESMC_TYPE_VOID; }
    const size_t n = name.size() < 31u ? name.size() : 31u;
    std::memcpy(out->name, name.data(), n);
    out->name[n] = '\0';
}

}

#endif
