#include "exact_smc_semantic.h"

#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

enum class SemPhase : uint8_t {
    Start = 0,
    AfterLet = 1,
    AfterLetIdent = 2,
    AfterColon = 3,
    AfterType = 4,
    AfterEq = 5,
    AfterExpr = 6
};

esmc_type_t type_from_token_kind(esmc_token_kind_t kind) {
    switch (kind) {
        case ESMC_TOK_TYPE_INT: return ESMC_TYPE_INT;
        case ESMC_TOK_TYPE_FLOAT: return ESMC_TYPE_FLOAT;
        case ESMC_TOK_TYPE_BOOL: return ESMC_TYPE_BOOL;
        case ESMC_TOK_TYPE_STR: return ESMC_TYPE_STR;
        case ESMC_TOK_TYPE_FN: return ESMC_TYPE_FN;
        case ESMC_TOK_LIT_INT: return ESMC_TYPE_INT;
        case ESMC_TOK_LIT_FLOAT: return ESMC_TYPE_FLOAT;
        case ESMC_TOK_LIT_BOOL: return ESMC_TYPE_BOOL;
        case ESMC_TOK_LIT_STR: return ESMC_TYPE_STR;
        default: return ESMC_TYPE_VOID;
    }
}

bool is_type_token(esmc_token_kind_t kind) {
    return kind >= ESMC_TOK_TYPE_INT && kind <= ESMC_TOK_TYPE_FN;
}

bool is_literal_token(esmc_token_kind_t kind) {
    return kind >= ESMC_TOK_LIT_INT && kind <= ESMC_TOK_LIT_STR;
}

}

struct esmc_sem_state_t {
    std::shared_ptr<std::vector<esmc_vocab_token_t>> vocab;
    esmc_env_t* env = nullptr;
    SemPhase phase = SemPhase::Start;
    esmc_type_t pending_type = ESMC_TYPE_VOID;
    char pending_name[32] = {0};

    bool token_allowed(const esmc_vocab_token_t& tok) const {
        switch (phase) {
            case SemPhase::Start:
                if (tok.kind == ESMC_TOK_LET || tok.kind == ESMC_TOK_EOF) {
                    return true;
                }
                if (tok.kind == ESMC_TOK_TOOL_CALL) {
                    return esmc_env_lookup_tool(env, tok.name) != 0;
                }
                return false;
            case SemPhase::AfterLet:
                return tok.kind == ESMC_TOK_IDENT && tok.name[0] != '\0';
            case SemPhase::AfterLetIdent:
                return tok.kind == ESMC_TOK_COLON;
            case SemPhase::AfterColon:
                return is_type_token(tok.kind);
            case SemPhase::AfterType:
                return tok.kind == ESMC_TOK_EQ;
            case SemPhase::AfterEq:
                if (is_literal_token(tok.kind)) {
                    return type_from_token_kind(tok.kind) == pending_type;
                }
                if (tok.kind == ESMC_TOK_IDENT) {
                    esmc_type_t found = ESMC_TYPE_VOID;
                    return esmc_env_lookup_symbol(env, tok.name, &found) == ESMC_OK &&
                           found == pending_type;
                }
                if (tok.kind == ESMC_TOK_TOOL_CALL) {
                    return esmc_env_lookup_tool(env, tok.name) != 0 &&
                           tok.type_tag == pending_type;
                }
                return false;
            case SemPhase::AfterExpr:
                return tok.kind == ESMC_TOK_SEMI;
        }
        return false;
    }
};

extern "C" esmc_status_t esmc_sem_create(
    const esmc_vocab_token_t* vocab,
    size_t vocab_size,
    const esmc_env_t* initial_env,
    esmc_sem_state_t** out_state) {
    if (vocab == nullptr || vocab_size == 0 || out_state == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    auto* st = new (std::nothrow) esmc_sem_state_t();
    if (st == nullptr) {
        return ESMC_ERR_OUT_OF_MEMORY;
    }
    try {
        st->vocab = std::make_shared<std::vector<esmc_vocab_token_t>>(vocab, vocab + vocab_size);
    } catch (...) {
        delete st;
        return ESMC_ERR_OUT_OF_MEMORY;
    }
    const esmc_status_t rc = initial_env != nullptr
        ? esmc_env_fork(initial_env, &st->env)
        : esmc_env_create(&st->env);
    if (rc != ESMC_OK) {
        delete st;
        return rc;
    }
    *out_state = st;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_sem_fork(
    const esmc_sem_state_t* src,
    esmc_sem_state_t** out_state) {
    if (src == nullptr || out_state == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    auto* copy = new (std::nothrow) esmc_sem_state_t();
    if (copy == nullptr) {
        return ESMC_ERR_OUT_OF_MEMORY;
    }
    copy->vocab = src->vocab;
    copy->phase = src->phase;
    copy->pending_type = src->pending_type;
    std::memcpy(copy->pending_name, src->pending_name, sizeof(copy->pending_name));
    const esmc_status_t rc = esmc_env_fork(src->env, &copy->env);
    if (rc != ESMC_OK) {
        delete copy;
        return rc;
    }
    *out_state = copy;
    return ESMC_OK;
}

extern "C" void esmc_sem_destroy(esmc_sem_state_t* state) {
    if (state == nullptr) {
        return;
    }
    esmc_env_destroy(state->env);
    delete state;
}

extern "C" esmc_status_t esmc_sem_compile_bitmask(
    const esmc_sem_state_t* state,
    uint64_t* out_mask_bits,
    size_t mask_words) {
    if (state == nullptr || out_mask_bits == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    const size_t n = state->vocab->size();
    const size_t needed = (n + 63u) / 64u;
    if (mask_words < needed) {
        return ESMC_ERR_CAPACITY;
    }
    std::memset(out_mask_bits, 0, needed * sizeof(uint64_t));
    for (size_t i = 0; i < n; ++i) {
        if (state->token_allowed((*state->vocab)[i])) {
            out_mask_bits[i >> 6] |= (uint64_t{1} << (i & 63u));
        }
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_sem_advance(
    esmc_sem_state_t* state,
    uint32_t token_id) {
    if (state == nullptr || token_id >= state->vocab->size()) {
        return ESMC_ERR_INVALID_ARG;
    }
    const esmc_vocab_token_t& tok = (*state->vocab)[token_id];
    if (!state->token_allowed(tok)) {
        return ESMC_ERR_INVALID_ARG;
    }

    switch (state->phase) {
        case SemPhase::Start:
            if (tok.kind == ESMC_TOK_LET) {
                state->phase = SemPhase::AfterLet;
            } else if (tok.kind == ESMC_TOK_TOOL_CALL) {
                state->phase = SemPhase::AfterExpr;
            }
            break;
        case SemPhase::AfterLet:
            std::memcpy(state->pending_name, tok.name, sizeof(state->pending_name));
            state->phase = SemPhase::AfterLetIdent;
            break;
        case SemPhase::AfterLetIdent:
            state->phase = SemPhase::AfterColon;
            break;
        case SemPhase::AfterColon:
            state->pending_type = type_from_token_kind(tok.kind);
            state->phase = SemPhase::AfterType;
            break;
        case SemPhase::AfterType:
            state->phase = SemPhase::AfterEq;
            break;
        case SemPhase::AfterEq: {
            const esmc_status_t rc =
                esmc_env_bind_symbol(state->env, state->pending_name, state->pending_type);
            if (rc != ESMC_OK) {
                return rc;
            }
            state->phase = SemPhase::AfterExpr;
            break;
        }
        case SemPhase::AfterExpr:
            state->phase = SemPhase::Start;
            state->pending_type = ESMC_TYPE_VOID;
            std::memset(state->pending_name, 0, sizeof(state->pending_name));
            break;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_apply_bitmask_scalar(
    float* logits,
    const uint64_t* mask_bits,
    size_t vocab_size) {
    if (logits == nullptr || mask_bits == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    for (size_t i = 0; i < vocab_size; ++i) {
        const uint64_t allowed = (mask_bits[i >> 6] >> (i & 63u)) & uint64_t{1};
        if (allowed == 0) {
            logits[i] = -INFINITY;
        }
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_apply_bitmask_simd(
    float* logits,
    const uint64_t* mask_bits,
    size_t vocab_size) {
    if (logits == nullptr || mask_bits == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
#if defined(__aarch64__)
    const float32x4_t v_neginf = vdupq_n_f32(-INFINITY);
    static constexpr uint32_t kBits[4] = {1u, 2u, 4u, 8u};
    const uint32x4_t v_bits = vld1q_u32(kBits);
    size_t i = 0;
    for (; i + 16u <= vocab_size; i += 16u) {
        const uint32_t m16 = static_cast<uint32_t>((mask_bits[i >> 6] >> (i & 63u)) & 0xFFFFu);
        if (m16 == 0xFFFFu) continue;
        if (m16 == 0u) {
            vst1q_f32(logits + i, v_neginf);
            vst1q_f32(logits + i + 4u, v_neginf);
            vst1q_f32(logits + i + 8u, v_neginf);
            vst1q_f32(logits + i + 12u, v_neginf);
            continue;
        }
        const uint32x4_t s0 = vtstq_u32(vdupq_n_u32(m16 & 0xFu), v_bits);
        const uint32x4_t s1 = vtstq_u32(vdupq_n_u32((m16 >> 4) & 0xFu), v_bits);
        const uint32x4_t s2 = vtstq_u32(vdupq_n_u32((m16 >> 8) & 0xFu), v_bits);
        const uint32x4_t s3 = vtstq_u32(vdupq_n_u32((m16 >> 12) & 0xFu), v_bits);
        vst1q_f32(logits + i, vbslq_f32(s0, vld1q_f32(logits + i), v_neginf));
        vst1q_f32(logits + i + 4u, vbslq_f32(s1, vld1q_f32(logits + i + 4u), v_neginf));
        vst1q_f32(logits + i + 8u, vbslq_f32(s2, vld1q_f32(logits + i + 8u), v_neginf));
        vst1q_f32(logits + i + 12u, vbslq_f32(s3, vld1q_f32(logits + i + 12u), v_neginf));
    }
    for (; i + 4u <= vocab_size; i += 4u) {
        const uint32_t nib = static_cast<uint32_t>((mask_bits[i >> 6] >> (i & 63u)) & 0xFu);
        const uint32x4_t sel = vtstq_u32(vdupq_n_u32(nib), v_bits);
        vst1q_f32(logits + i, vbslq_f32(sel, vld1q_f32(logits + i), v_neginf));
    }
    for (; i < vocab_size; ++i) {
        if (((mask_bits[i >> 6] >> (i & 63u)) & uint64_t{1}) == 0) {
            logits[i] = -INFINITY;
        }
    }
    return ESMC_OK;
#else
    return esmc_apply_bitmask_scalar(logits, mask_bits, vocab_size);
#endif
}
