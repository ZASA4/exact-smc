#include "exact_smc_tree_spec.h"
#include "exact_smc_engine.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

constexpr double kDeadEndLogW = -1e30;

inline double rng_u01(uint64_t* s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return double(z >> 11) * (1.0 / 9007199254740992.0);
}

}

extern "C" esmc_status_t esmc_tree_build_masks(esmc_spec_tree_t* tree) {
    if (!tree || tree->num_nodes == 0 || tree->num_nodes > ESMC_TREE_MAX_NODES) {
        return ESMC_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0; i < tree->num_nodes; ++i) {
        uint64_t mask = 0ULL;
        int32_t cur = static_cast<int32_t>(i);
        uint32_t steps = 0;
        while (cur >= 0) {
            if (static_cast<uint32_t>(cur) >= tree->num_nodes || steps >= tree->num_nodes) {
                return ESMC_ERR_INVALID_ARG;
            }
            const uint64_t bit = 1ULL << static_cast<uint32_t>(cur);
            if ((mask & bit) != 0ULL) return ESMC_ERR_INVALID_ARG;
            mask |= bit;
            cur = tree->parent[cur];
            ++steps;
        }
        tree->ancestor_mask[i] = mask;
        tree->depth[i] = steps - 1u;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_tree_masked_attention(
    const esmc_spec_tree_t* tree, uint32_t prefix_len,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    const float* prefix_k, const float* prefix_v,
    const float* tree_q, const float* tree_k, const float* tree_v,
    float inv_sqrt_d, float* out_attn) {
    if (!tree || tree->num_nodes == 0 || tree->num_nodes > ESMC_TREE_MAX_NODES ||
        n_heads == 0 || n_kv_heads == 0 || (n_heads % n_kv_heads) != 0 || head_dim == 0 ||
        !tree_q || !tree_k || !tree_v || !out_attn) {
        return ESMC_ERR_INVALID_ARG;
    }
    if (prefix_len > 0 && (!prefix_k || !prefix_v)) return ESMC_ERR_INVALID_ARG;
    const uint32_t m = tree->num_nodes;
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t group = n_heads / n_kv_heads;
    std::vector<float> scores(prefix_len + m);

    for (uint32_t i = 0; i < m; ++i) {
        const uint64_t amask = tree->ancestor_mask[i];
        for (uint32_t h = 0; h < n_heads; ++h) {
            const size_t kv_off = size_t(h / group) * head_dim;
            const float* q = tree_q + (size_t(i) * n_heads + h) * head_dim;
            float max_s = -std::numeric_limits<float>::infinity();
            for (uint32_t t = 0; t < prefix_len; ++t) {
                const float* k = prefix_k + size_t(t) * kv_dim + kv_off;
                float s = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) s += q[d] * k[d];
                scores[t] = s * inv_sqrt_d; max_s = std::max(max_s, scores[t]);
            }
            for (uint32_t j = 0; j < m; ++j) {
                if (((amask >> j) & 1ULL) == 0ULL) { scores[prefix_len + j] = -std::numeric_limits<float>::infinity(); continue; }
                const float* k = tree_k + size_t(j) * kv_dim + kv_off;
                float s = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) s += q[d] * k[d];
                scores[prefix_len + j] = s * inv_sqrt_d; max_s = std::max(max_s, scores[prefix_len + j]);
            }
            double denom = 0.0;
            for (uint32_t t = 0; t < prefix_len + m; ++t) {
                if (std::isfinite(scores[t])) { scores[t] = float(std::exp(double(scores[t] - max_s))); denom += scores[t]; }
                else scores[t] = 0.0f;
            }
            float* dst = out_attn + (size_t(i) * n_heads + h) * head_dim;
            std::fill(dst, dst + head_dim, 0.0f);
            if (denom <= 0.0) continue;
            const double inv_den = 1.0 / denom;
            for (uint32_t t = 0; t < prefix_len; ++t) {
                const float w = float(double(scores[t]) * inv_den);
                const float* v = prefix_v + size_t(t) * kv_dim + kv_off;
                for (uint32_t d = 0; d < head_dim; ++d) dst[d] += w * v[d];
            }
            for (uint32_t j = 0; j < m; ++j) {
                if (scores[prefix_len + j] == 0.0f) continue;
                const float w = float(double(scores[prefix_len + j]) * inv_den);
                const float* v = tree_v + size_t(j) * kv_dim + kv_off;
                for (uint32_t d = 0; d < head_dim; ++d) dst[d] += w * v[d];
            }
        }
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_tree_spec_smc_step(
    const esmc_spec_tree_t* tree, size_t vocab_size,
    const float* node_draft_q, const float* node_logits, const uint8_t* node_masks,
    const double* node_log_psi, double prev_log_psi, uint64_t* rng_state,
    uint32_t* out_emitted_tokens, esmc_tree_spec_result_t* out_result) {
    if (!tree || tree->num_nodes == 0 || tree->num_nodes > ESMC_TREE_MAX_NODES ||
        vocab_size == 0 || !node_draft_q || !node_logits || !node_masks ||
        !rng_state || !out_emitted_tokens || !out_result) {
        return ESMC_ERR_INVALID_ARG;
    }
    esmc_tree_spec_result_t res{};
    double cur_psi = std::isfinite(prev_log_psi) ? prev_log_psi : 0.0;
    double log_w = 0.0;
    res.final_log_psi = cur_psi;

    std::vector<float> p_probs(vocab_size, 0.0f), safe_logits(vocab_size, 0.0f);
    std::vector<double> q_tested(vocab_size, 0.0);
    std::vector<uint32_t> children;
    children.reserve(ESMC_TREE_MAX_NODES);

    uint32_t cur = 0u;
    for (uint32_t depth_step = 0; depth_step < tree->num_nodes; ++depth_step) {
        const float* lg = node_logits + size_t(cur) * vocab_size;
        const uint8_t* vm = node_masks + size_t(cur) * vocab_size;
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
            res.dead_end = 1u; res.delta_log_weight = kDeadEndLogW; res.final_log_psi = cur_psi;
            *out_result = res; return ESMC_OK;
        }
        double log_z = 0.0;
        if (esmc_log_softmax_valid(safe_logits.data(), vm, vocab_size, p_probs.data(), &log_z) != ESMC_OK ||
            !std::isfinite(log_z)) {
            res.dead_end = 1u; res.delta_log_weight = kDeadEndLogW; res.final_log_psi = cur_psi;
            *out_result = res; return ESMC_OK;
        }
        log_w += log_z;
        if (node_log_psi) {
            const double psi_u = std::isfinite(node_log_psi[cur]) ? node_log_psi[cur] : 0.0;
            log_w += (psi_u - cur_psi);
            cur_psi = psi_u;
        }

        children.clear();
        for (uint32_t c = 0; c < tree->num_nodes; ++c) {
            if (tree->parent[c] == static_cast<int32_t>(cur)) children.push_back(c);
        }
        if (children.empty()) {
            const double u = rng_u01(rng_state);
            double acc = 0.0; uint32_t pick = 0u;
            for (size_t v = 0; v < vocab_size; ++v) {
                if (!vm[v] || p_probs[v] <= 0.0f) continue;
                pick = static_cast<uint32_t>(v);
                acc += double(p_probs[v]);
                if (acc >= u) break;
            }
            out_emitted_tokens[res.emitted_count++] = pick;
            break;
        }

        // Sequential multi-child rejection sampling in descending draft probability order.
        // Without-replacement exact acceptance assigns mass p[tok] once per unique drafted token,
        // leaving exact residual max(0, p - q_tested) for any uncovered tokens.
        std::sort(children.begin(), children.end(), [&](uint32_t a, uint32_t b) {
            const double qa = std::isfinite(node_draft_q[a]) ? double(node_draft_q[a]) : 0.0;
            const double qb = std::isfinite(node_draft_q[b]) ? double(node_draft_q[b]) : 0.0;
            return qa > qb;
        });
        std::fill(q_tested.begin(), q_tested.end(), 0.0);
        double accept_mass = 0.0;
        std::vector<double> c_mass(children.size(), 0.0);
        for (size_t k = 0; k < children.size(); ++k) {
            const uint32_t c = children[k];
            const uint32_t tok = tree->token_id[c];
            const double qk = std::isfinite(node_draft_q[c]) ? std::max(0.0, double(node_draft_q[c])) : 0.0;
            if (qk <= 0.0 || tok >= vocab_size || !vm[tok]) continue;
            const double remain = std::max(0.0, double(p_probs[tok]) - q_tested[tok]);
            if (remain <= 0.0) continue;
            c_mass[k] = remain;
            q_tested[tok] += remain;
            accept_mass += remain;
        }
        accept_mass = std::min(1.0, accept_mass);
        const double u = rng_u01(rng_state);
        if (u < accept_mass && accept_mass > 0.0) {
            double acc = 0.0;
            size_t chosen_k = children.size() - 1u;
            for (size_t k = 0; k < children.size(); ++k) {
                if (c_mass[k] <= 0.0) continue;
                chosen_k = k;
                acc += c_mass[k];
                if (acc >= u) break;
            }
            const uint32_t c = children[chosen_k];
            out_emitted_tokens[res.emitted_count++] = tree->token_id[c];
            res.accepted_path_nodes[res.accepted_count++] = c;
            cur = c;
            continue;
        }

        double res_sum = 0.0;
        uint32_t fallback = 0u; bool have_fb = false;
        for (size_t v = 0; v < vocab_size; ++v) {
            if (!vm[v]) continue;
            const double pv = std::max(0.0, double(p_probs[v]));
            if (!have_fb && pv > 0.0) { fallback = uint32_t(v); have_fb = true; }
            const double diff = pv - q_tested[v];
            if (diff > 0.0) res_sum += diff;
        }
        const double ur = rng_u01(rng_state) * res_sum;
        double acc = 0.0; uint32_t pick = fallback;
        for (size_t v = 0; v < vocab_size; ++v) {
            if (!vm[v]) continue;
            const double diff = std::max(0.0, double(p_probs[v])) - q_tested[v];
            if (diff > 0.0) {
                pick = uint32_t(v);
                acc += diff;
                if (acc >= ur) break;
            }
        }
        out_emitted_tokens[res.emitted_count++] = pick;
        break;
    }
    res.delta_log_weight = std::isfinite(log_w) ? log_w : kDeadEndLogW;
    res.final_log_psi = cur_psi;
    *out_result = res;
    return ESMC_OK;
}
