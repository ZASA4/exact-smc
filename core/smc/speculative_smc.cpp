#include "exact_smc_speculative.h"
#include "exact_smc_engine.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

constexpr double kDeadEndLogW = -1e30;

inline double next_uniform01(uint64_t* state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

inline uint32_t sample_residual(
    const float* p_probs, const float* q_probs, const uint8_t* vmask,
    size_t vocab_size, double u) {
    double total = 0.0;
    uint32_t fallback = 0u;
    bool have_fallback = false;
    for (size_t v = 0; v < vocab_size; ++v) {
        if (!vmask[v]) continue;
        const double pv = std::isfinite(p_probs[v]) ? std::max(0.0, double(p_probs[v])) : 0.0;
        if (!have_fallback && pv > 0.0) {
            fallback = static_cast<uint32_t>(v);
            have_fallback = true;
        }
        const double qv = std::isfinite(q_probs[v]) ? std::max(0.0, double(q_probs[v])) : 0.0;
        if (pv > qv) total += (pv - qv);
    }
    if (total <= 0.0) {
        double psum = 0.0;
        for (size_t v = 0; v < vocab_size; ++v) {
            if (vmask[v] && std::isfinite(p_probs[v])) psum += std::max(0.0, double(p_probs[v]));
        }
        if (psum <= 0.0) return fallback;
        double acc = 0.0;
        const double target = u * psum;
        for (size_t v = 0; v < vocab_size; ++v) {
            if (!vmask[v] || !std::isfinite(p_probs[v])) continue;
            acc += std::max(0.0, double(p_probs[v]));
            if (acc >= target) return static_cast<uint32_t>(v);
        }
        return fallback;
    }
    const double target = u * total;
    double acc = 0.0;
    uint32_t last_pos = fallback;
    for (size_t v = 0; v < vocab_size; ++v) {
        if (!vmask[v]) continue;
        const double pv = std::isfinite(p_probs[v]) ? std::max(0.0, double(p_probs[v])) : 0.0;
        const double qv = std::isfinite(q_probs[v]) ? std::max(0.0, double(q_probs[v])) : 0.0;
        const double diff = pv - qv;
        if (diff > 0.0) {
            last_pos = static_cast<uint32_t>(v);
            acc += diff;
            if (acc >= target) return static_cast<uint32_t>(v);
        }
    }
    return last_pos;
}

}

extern "C" esmc_status_t esmc_spec_verify_step(
    uint32_t k_draft, size_t vocab_size,
    const uint32_t* draft_tokens, const float* draft_probs,
    const float* target_logits, const uint8_t* valid_masks,
    const double* twist_log_psi, double prev_log_psi,
    uint64_t* rng_state, uint32_t* out_emitted_tokens,
    esmc_spec_result_t* out_result) {
    if (k_draft == 0 || vocab_size == 0 || !draft_tokens || !draft_probs ||
        !target_logits || !valid_masks || !rng_state || !out_emitted_tokens || !out_result) {
        return ESMC_ERR_INVALID_ARG;
    }
    esmc_spec_result_t res{};
    res.final_log_psi = std::isfinite(prev_log_psi) ? prev_log_psi : 0.0;

    std::vector<float> p_probs(vocab_size, 0.0f);
    std::vector<float> safe_logits(vocab_size, 0.0f);
    double log_w = 0.0;
    double cur_psi = res.final_log_psi;

    for (uint32_t j = 0; j < k_draft; ++j) {
        const float* lg = target_logits + static_cast<size_t>(j) * vocab_size;
        const float* qp = draft_probs + static_cast<size_t>(j) * vocab_size;
        const uint8_t* vm = valid_masks + static_cast<size_t>(j) * vocab_size;

        bool any_valid = false;
        for (size_t v = 0; v < vocab_size; ++v) {
            if (std::isfinite(lg[v])) {
                safe_logits[v] = lg[v];
                if (vm[v]) any_valid = true;
            } else {
                safe_logits[v] = -1e30f;
            }
        }
        if (!any_valid) {
            res.dead_end = 1u;
            res.rewind_steps = k_draft - j;
            res.delta_log_weight = kDeadEndLogW;
            res.final_log_psi = cur_psi;
            *out_result = res;
            return ESMC_OK;
        }

        double log_z = 0.0;
        const esmc_status_t rc = esmc_log_softmax_valid(
            safe_logits.data(), vm, vocab_size, p_probs.data(), &log_z);
        if (rc != ESMC_OK || !std::isfinite(log_z)) {
            res.dead_end = 1u;
            res.rewind_steps = k_draft - j;
            res.delta_log_weight = kDeadEndLogW;
            res.final_log_psi = cur_psi;
            *out_result = res;
            return ESMC_OK;
        }

        log_w += log_z;
        if (twist_log_psi != nullptr) {
            const double psi_j = std::isfinite(twist_log_psi[j]) ? twist_log_psi[j] : 0.0;
            log_w += (psi_j - cur_psi);
            cur_psi = psi_j;
        }

        const uint32_t tok = draft_tokens[j];
        const bool tok_valid = (tok < vocab_size) && (vm[tok] != 0u) && std::isfinite(lg[tok]);
        const double pj = tok_valid ? std::max(0.0, double(p_probs[tok])) : 0.0;
        const double qj = (tok < vocab_size && std::isfinite(qp[tok])) ? std::max(0.0, double(qp[tok])) : 0.0;
        const double accept_p = (tok_valid && qj > 0.0) ? std::min(1.0, pj / qj) : 0.0;
        const double u_acc = next_uniform01(rng_state);

        if (tok_valid && u_acc < accept_p) {
            out_emitted_tokens[res.emitted_count++] = tok;
            ++res.accepted_count;
            continue;
        }

        const double u_res = next_uniform01(rng_state);
        const uint32_t fixed_tok = sample_residual(p_probs.data(), qp, vm, vocab_size, u_res);
        out_emitted_tokens[res.emitted_count++] = fixed_tok;
        res.rewind_steps = (k_draft - 1u) - j;
        break;
    }

    res.delta_log_weight = std::isfinite(log_w) ? log_w : kDeadEndLogW;
    res.final_log_psi = cur_psi;
    *out_result = res;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_spec_verify_batch(
    uint32_t n_particles, uint32_t k_draft, size_t vocab_size,
    const uint32_t* draft_tokens, const float* draft_probs,
    const float* target_logits, const uint8_t* valid_masks,
    const double* twist_log_psi, const double* prev_log_psi,
    uint64_t* rng_states, uint32_t* out_emitted_tokens,
    esmc_spec_result_t* out_results) {
    if (n_particles == 0 || k_draft == 0 || vocab_size == 0 ||
        !draft_tokens || !draft_probs || !target_logits || !valid_masks ||
        !rng_states || !out_emitted_tokens || !out_results) {
        return ESMC_ERR_INVALID_ARG;
    }
    const size_t k_sz = k_draft;
    const size_t kv_sz = k_sz * vocab_size;
    for (uint32_t p = 0; p < n_particles; ++p) {
        const esmc_status_t rc = esmc_spec_verify_step(
            k_draft, vocab_size,
            draft_tokens + size_t(p) * k_sz,
            draft_probs + size_t(p) * kv_sz,
            target_logits + size_t(p) * kv_sz,
            valid_masks + size_t(p) * kv_sz,
            twist_log_psi ? (twist_log_psi + size_t(p) * k_sz) : nullptr,
            prev_log_psi ? prev_log_psi[p] : 0.0,
            rng_states + p,
            out_emitted_tokens + size_t(p) * k_sz,
            out_results + p);
        if (rc != ESMC_OK) return rc;
    }
    return ESMC_OK;
}
