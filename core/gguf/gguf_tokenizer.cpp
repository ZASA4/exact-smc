#include "exact_smc_tokenizer.h"
#include "gguf_internal.hpp"

#include <cctype>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

struct esmc_tokenizer_t {
    std::vector<std::string> tokens;
    std::vector<float> scores;
    std::unordered_map<std::string, uint32_t> token_to_id;
    std::unordered_map<std::string, uint32_t> merge_rank;
    uint32_t bos_id = 1;
    uint32_t eos_id = 2;
};

namespace {

size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80u) == 0) return 1;
    if ((c & 0xE0u) == 0xC0u) return 2;
    if ((c & 0xF0u) == 0xE0u) return 3;
    if ((c & 0xF8u) == 0xF0u) return 4;
    return 1;
}

bool is_int_literal(const std::string& s) {
    if (s.empty()) return false;
    size_t i = (s[0] == '-') ? 1u : 0u;
    if (i == s.size()) return false;
    for (; i < s.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    }
    return true;
}

bool is_float_literal(const std::string& s) {
    if (s.size() < 3) return false;
    size_t i = (s[0] == '-') ? 1u : 0u;
    bool has_dot = false;
    size_t digits = 0;
    for (; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '.' && !has_dot) {
            has_dot = true;
        } else if (std::isdigit(c)) {
            ++digits;
        } else {
            return false;
        }
    }
    return has_dot && digits > 0;
}

void classify_token(const std::string& s, uint32_t id, uint32_t eos_id, esmc_vocab_token_t* out) {
    std::memset(out, 0, sizeof(*out));
    out->token_id = id;
    std::string name = s;
    if (id == eos_id || s == "eof" || s == "</s>") {
        out->kind = ESMC_TOK_EOF;
        out->type_tag = ESMC_TYPE_VOID;
    } else if (s == "let") {
        out->kind = ESMC_TOK_LET;
        out->type_tag = ESMC_TYPE_VOID;
    } else if (s == ":") {
        out->kind = ESMC_TOK_COLON;
        out->type_tag = ESMC_TYPE_VOID;
    } else if (s == "int") {
        out->kind = ESMC_TOK_TYPE_INT;
        out->type_tag = ESMC_TYPE_INT;
    } else if (s == "float") {
        out->kind = ESMC_TOK_TYPE_FLOAT;
        out->type_tag = ESMC_TYPE_FLOAT;
    } else if (s == "bool") {
        out->kind = ESMC_TOK_TYPE_BOOL;
        out->type_tag = ESMC_TYPE_BOOL;
    } else if (s == "str") {
        out->kind = ESMC_TOK_TYPE_STR;
        out->type_tag = ESMC_TYPE_STR;
    } else if (s == "fn") {
        out->kind = ESMC_TOK_TYPE_FN;
        out->type_tag = ESMC_TYPE_FN;
    } else if (s == "=") {
        out->kind = ESMC_TOK_EQ;
        out->type_tag = ESMC_TYPE_VOID;
    } else if (s == ";") {
        out->kind = ESMC_TOK_SEMI;
        out->type_tag = ESMC_TYPE_VOID;
    } else if (s == "true" || s == "false") {
        out->kind = ESMC_TOK_LIT_BOOL;
        out->type_tag = ESMC_TYPE_BOOL;
    } else if (is_int_literal(s)) {
        out->kind = ESMC_TOK_LIT_INT;
        out->type_tag = ESMC_TYPE_INT;
    } else if (is_float_literal(s)) {
        out->kind = ESMC_TOK_LIT_FLOAT;
        out->type_tag = ESMC_TYPE_FLOAT;
    } else if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        out->kind = ESMC_TOK_LIT_STR;
        out->type_tag = ESMC_TYPE_STR;
    } else if (s.rfind("tool:", 0) == 0) {
        out->kind = ESMC_TOK_TOOL_CALL;
        out->type_tag = ESMC_TYPE_INT;
        name = s.substr(5);
    } else if (s.size() > 2 && s.compare(s.size() - 2, 2, "()") == 0) {
        out->kind = ESMC_TOK_TOOL_CALL;
        out->type_tag = ESMC_TYPE_INT;
        name = s.substr(0, s.size() - 2);
    } else {
        out->kind = ESMC_TOK_IDENT;
        out->type_tag = ESMC_TYPE_VOID;
    }
    const size_t n = name.size() < 31u ? name.size() : 31u;
    std::memcpy(out->name, name.data(), n);
    out->name[n] = '\0';
}

}

extern "C" esmc_status_t esmc_tokenizer_create(
    const esmc_gguf_t* gguf, esmc_tokenizer_t** out_tok) {
    if (!gguf || !out_tok) return ESMC_ERR_INVALID_ARG;
    *out_tok = nullptr;
    auto it_toks = gguf->kv_str_arr.find("tokenizer.ggml.tokens");
    if (it_toks == gguf->kv_str_arr.end() || it_toks->second.empty()) {
        return ESMC_ERR_NOT_FOUND;
    }
    auto* tok = new (std::nothrow) esmc_tokenizer_t();
    if (!tok) return ESMC_ERR_OUT_OF_MEMORY;

    tok->tokens = it_toks->second;
    for (size_t i = 0; i < tok->tokens.size(); ++i) {
        tok->token_to_id.emplace(tok->tokens[i], static_cast<uint32_t>(i));
    }
    auto it_scores = gguf->kv_f32_arr.find("tokenizer.ggml.scores");
    if (it_scores != gguf->kv_f32_arr.end()) {
        tok->scores = it_scores->second;
    }
    auto it_merges = gguf->kv_str_arr.find("tokenizer.ggml.merges");
    if (it_merges != gguf->kv_str_arr.end()) {
        for (size_t i = 0; i < it_merges->second.size(); ++i) {
            tok->merge_rank.emplace(it_merges->second[i], static_cast<uint32_t>(i));
        }
    }
    auto it_bos = gguf->kv_u32.find("tokenizer.ggml.bos_token_id");
    if (it_bos != gguf->kv_u32.end()) tok->bos_id = it_bos->second;
    auto it_eos = gguf->kv_u32.find("tokenizer.ggml.eos_token_id");
    if (it_eos != gguf->kv_u32.end()) tok->eos_id = it_eos->second;

    *out_tok = tok;
    return ESMC_OK;
}

extern "C" void esmc_tokenizer_destroy(esmc_tokenizer_t* tok) {
    delete tok;
}

extern "C" size_t esmc_tokenizer_vocab_size(const esmc_tokenizer_t* tok) {
    return tok ? tok->tokens.size() : 0u;
}

extern "C" uint32_t esmc_tokenizer_bos_id(const esmc_tokenizer_t* tok) {
    return tok ? tok->bos_id : 0u;
}

extern "C" uint32_t esmc_tokenizer_eos_id(const esmc_tokenizer_t* tok) {
    return tok ? tok->eos_id : 0u;
}

extern "C" esmc_status_t esmc_tokenizer_encode(
    const esmc_tokenizer_t* tok,
    const char* text,
    size_t text_len,
    uint32_t* out_ids,
    size_t max_ids,
    size_t* out_count) {
    if (!tok || !out_count || (text_len > 0 && !text) || (max_ids > 0 && !out_ids)) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::vector<std::string> syms;
    size_t pos = 0;
    while (pos < text_len) {
        size_t clen = utf8_char_len(static_cast<unsigned char>(text[pos]));
        if (pos + clen > text_len) clen = 1;
        std::string piece(text + pos, clen);
        if (tok->token_to_id.find(piece) != tok->token_to_id.end()) {
            syms.push_back(std::move(piece));
        } else {
            for (size_t k = 0; k < clen; ++k) {
                syms.emplace_back(1, text[pos + k]);
            }
        }
        pos += clen;
    }

    while (syms.size() > 1u) {
        size_t best_idx = syms.size();
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        float best_score = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i + 1u < syms.size(); ++i) {
            const std::string merged = syms[i] + syms[i + 1u];
            auto it_id = tok->token_to_id.find(merged);
            if (it_id == tok->token_to_id.end()) continue;
            if (!tok->merge_rank.empty()) {
                const std::string pair_key = syms[i] + " " + syms[i + 1u];
                auto it_r = tok->merge_rank.find(pair_key);
                if (it_r != tok->merge_rank.end() && it_r->second < best_rank) {
                    best_rank = it_r->second;
                    best_idx = i;
                }
            } else if (tok->scores.size() == tok->tokens.size()) {
                const float sc = tok->scores[it_id->second];
                if (sc > best_score) {
                    best_score = sc;
                    best_idx = i;
                }
            } else {
                best_idx = i;
                break;
            }
        }
        if (best_idx >= syms.size()) break;
        syms[best_idx] += syms[best_idx + 1u];
        syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1u));
    }

    size_t written = 0;
    for (const auto& s : syms) {
        auto it = tok->token_to_id.find(s);
        if (it == tok->token_to_id.end()) return ESMC_ERR_NOT_FOUND;
        if (written >= max_ids) return ESMC_ERR_CAPACITY;
        out_ids[written++] = it->second;
    }
    *out_count = written;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_tokenizer_decode(
    const esmc_tokenizer_t* tok,
    const uint32_t* ids,
    size_t count,
    char* out_buf,
    size_t buf_cap,
    size_t* out_len) {
    if (!tok || !out_len || (count > 0 && !ids) || (buf_cap > 0 && !out_buf)) {
        return ESMC_ERR_INVALID_ARG;
    }
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] >= tok->tokens.size()) return ESMC_ERR_INVALID_ARG;
        const std::string& piece = tok->tokens[ids[i]];
        if (buf_cap > 0) {
            if (total + piece.size() >= buf_cap) return ESMC_ERR_CAPACITY;
            std::memcpy(out_buf + total, piece.data(), piece.size());
        }
        total += piece.size();
    }
    if (buf_cap > 0) out_buf[total] = '\0';
    *out_len = total;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_tokenizer_build_sem_vocab(
    const esmc_tokenizer_t* tok,
    esmc_vocab_token_t* out_vocab,
    size_t max_vocab,
    size_t* out_count) {
    if (!tok || !out_count || (max_vocab > 0 && !out_vocab)) return ESMC_ERR_INVALID_ARG;
    if (tok->tokens.size() > max_vocab) return ESMC_ERR_CAPACITY;
    for (size_t i = 0; i < tok->tokens.size(); ++i) {
        classify_token(tok->tokens[i], static_cast<uint32_t>(i), tok->eos_id, &out_vocab[i]);
    }
    *out_count = tok->tokens.size();
    return ESMC_OK;
}
