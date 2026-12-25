#include "exact_smc_moe.h"
#include "exact_smc_kquants.h"
#include "exact_smc_transformer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

uint64_t expert_weight_bytes(const esmc_moe_expert_t& e, uint32_t dim, uint32_t ffn_dim) {
    auto bsz = [&](size_t rows, size_t cols) -> uint64_t {
        const uint64_t elems = uint64_t(rows) * uint64_t(cols);
        switch (e.quant_type) {
            case ESMC_GGML_F32: return elems * 4u;
            case ESMC_GGML_F16: return elems * 2u;
            case ESMC_GGML_Q4_0: return (elems / 32u) * 18u;
            case ESMC_GGML_Q8_0: return (elems / 32u) * 34u;
            case ESMC_GGML_Q4_K: return (elems / 256u) * 144u;
            case ESMC_GGML_Q6_K: return (elems / 256u) * 210u;
            default: return elems * 4u;
        }
    };
    return 2u * bsz(ffn_dim, dim) + bsz(dim, ffn_dim);
}

esmc_status_t eval_matvec(esmc_ggml_type_t type, const void* w, const float* x, float* y, size_t r, size_t c) {
    switch (type) {
        case ESMC_GGML_F32: return esmc_gemv_f32_simd(static_cast<const float*>(w), x, y, r, c);
        case ESMC_GGML_Q4_0: return esmc_gemv_q4_0_mt(w, x, y, r, c);
        case ESMC_GGML_Q8_0: return esmc_gemv_q8_0_mt(w, x, y, r, c);
        case ESMC_GGML_Q4_K: return esmc_gemv_q4_k_mt(w, x, y, r, c);
        case ESMC_GGML_Q6_K: return esmc_gemv_q6_k_mt(w, x, y, r, c);
        default: return ESMC_ERR_INVALID_ARG;
    }
}

esmc_status_t eval_expert(
    const esmc_moe_expert_t& e, const float* x, float* out,
    uint32_t dim, uint32_t ffn_dim,
    std::vector<float>& g, std::vector<float>& u, std::vector<float>& h) {
    if (!e.w_gate || !e.w_up || !e.w_down) return ESMC_ERR_INVALID_ARG;
    esmc_status_t rc = eval_matvec(e.quant_type, e.w_gate, x, g.data(), ffn_dim, dim);
    if (rc != ESMC_OK) return rc;
    rc = eval_matvec(e.quant_type, e.w_up, x, u.data(), ffn_dim, dim);
    if (rc != ESMC_OK) return rc;
    esmc_swiglu_apply(g.data(), u.data(), h.data(), ffn_dim);
    return eval_matvec(e.quant_type, e.w_down, h.data(), out, dim, ffn_dim);
}

}

extern "C" esmc_status_t esmc_moe_route_topk(
    const float* router_logits, uint32_t num_experts, uint32_t top_k,
    uint32_t* out_indices, float* out_weights) {
    if (!router_logits || !out_indices || !out_weights ||
        num_experts == 0 || top_k == 0 || top_k > num_experts) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::vector<uint32_t> order(num_experts);
    for (uint32_t i = 0; i < num_experts; ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                      [&](uint32_t a, uint32_t b) {
                          return router_logits[a] > router_logits[b] ||
                                 (router_logits[a] == router_logits[b] && a < b);
                      });
    double mx = -std::numeric_limits<double>::infinity();
    for (uint32_t k = 0; k < top_k; ++k) mx = std::max(mx, double(router_logits[order[k]]));
    double sum = 0.0;
    for (uint32_t k = 0; k < top_k; ++k) {
        const double ex = std::exp(double(router_logits[order[k]]) - mx);
        out_indices[k] = order[k];
        out_weights[k] = float(ex);
        sum += ex;
    }
    const float inv = (sum > 0.0) ? float(1.0 / sum) : 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) out_weights[k] *= inv;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_moe_forward(
    const esmc_moe_layer_t* layer, const float* x, float* out_y, esmc_moe_stats_t* out_stats) {
    if (!layer || !x || !out_y || !layer->gate_weights || !layer->experts ||
        layer->dim == 0 || layer->ffn_dim == 0 || layer->num_experts == 0 ||
        layer->top_k == 0 || layer->top_k > layer->num_experts) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::vector<float> logits(layer->num_experts, 0.0f);
    for (uint32_t e = 0; e < layer->num_experts; ++e) {
        const float* row = layer->gate_weights + size_t(e) * layer->dim;
        float acc = 0.0f;
        for (uint32_t d = 0; d < layer->dim; ++d) acc += row[d] * x[d];
        logits[e] = acc;
    }
    std::vector<uint32_t> top_idx(layer->top_k);
    std::vector<float> top_w(layer->top_k);
    esmc_status_t rc = esmc_moe_route_topk(logits.data(), layer->num_experts, layer->top_k, top_idx.data(), top_w.data());
    if (rc != ESMC_OK) return rc;

    std::fill(out_y, out_y + layer->dim, 0.0f);
    std::vector<float> g(layer->ffn_dim), u(layer->ffn_dim), h(layer->ffn_dim), eo(layer->dim);
    uint64_t active_bytes = 0u, dense_bytes = 0u;
    for (uint32_t e = 0; e < layer->num_experts; ++e) {
        dense_bytes += expert_weight_bytes(layer->experts[e], layer->dim, layer->ffn_dim);
    }
    for (uint32_t k = 0; k < layer->top_k; ++k) {
        const auto& exp = layer->experts[top_idx[k]];
        rc = eval_expert(exp, x, eo.data(), layer->dim, layer->ffn_dim, g, u, h);
        if (rc != ESMC_OK) return rc;
        active_bytes += expert_weight_bytes(exp, layer->dim, layer->ffn_dim);
        const float w = top_w[k];
        for (uint32_t d = 0; d < layer->dim; ++d) out_y[d] += w * eo[d];
    }
    if (layer->shared) {
        rc = eval_expert(*layer->shared, x, eo.data(), layer->dim, layer->ffn_dim, g, u, h);
        if (rc != ESMC_OK) return rc;
        for (uint32_t d = 0; d < layer->dim; ++d) out_y[d] += eo[d];
    }
    if (out_stats) {
        out_stats->active_experts = layer->top_k;
        out_stats->total_experts = layer->num_experts;
        out_stats->active_weight_bytes = active_bytes;
        out_stats->dense_weight_bytes = dense_bytes;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_moe_forward_dense_ref(
    const esmc_moe_layer_t* layer, const float* x, float* out_y) {
    if (!layer || !x || !out_y || !layer->gate_weights || !layer->experts ||
        layer->num_experts == 0 || layer->top_k == 0 || layer->top_k > layer->num_experts) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::vector<float> logits(layer->num_experts, 0.0f);
    for (uint32_t e = 0; e < layer->num_experts; ++e) {
        const float* row = layer->gate_weights + size_t(e) * layer->dim;
        float acc = 0.0f;
        for (uint32_t d = 0; d < layer->dim; ++d) acc += row[d] * x[d];
        logits[e] = acc;
    }
    std::vector<uint32_t> top_idx(layer->top_k);
    std::vector<float> top_w(layer->top_k);
    esmc_status_t rc = esmc_moe_route_topk(logits.data(), layer->num_experts, layer->top_k, top_idx.data(), top_w.data());
    if (rc != ESMC_OK) return rc;

    std::vector<float> dense_w(layer->num_experts, 0.0f);
    for (uint32_t k = 0; k < layer->top_k; ++k) dense_w[top_idx[k]] = top_w[k];
    std::fill(out_y, out_y + layer->dim, 0.0f);
    std::vector<float> g(layer->ffn_dim), u(layer->ffn_dim), h(layer->ffn_dim), eo(layer->dim);
    for (uint32_t e = 0; e < layer->num_experts; ++e) {
        rc = eval_expert(layer->experts[e], x, eo.data(), layer->dim, layer->ffn_dim, g, u, h);
        if (rc != ESMC_OK) return rc;
        const float w = dense_w[e];
        if (w != 0.0f) for (uint32_t d = 0; d < layer->dim; ++d) out_y[d] += w * eo[d];
    }
    if (layer->shared) {
        rc = eval_expert(*layer->shared, x, eo.data(), layer->dim, layer->ffn_dim, g, u, h);
        if (rc != ESMC_OK) return rc;
        for (uint32_t d = 0; d < layer->dim; ++d) out_y[d] += eo[d];
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_sliding_window_attention(
    const float* q, const float* k_cache, const float* v_cache,
    uint32_t pos, uint32_t window_size, uint32_t n_heads,
    uint32_t n_kv_heads, uint32_t head_dim, float* out_attn) {
    if (!q || !k_cache || !v_cache || !out_attn || n_heads == 0 ||
        n_kv_heads == 0 || (n_heads % n_kv_heads) != 0 || head_dim == 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    const uint32_t start = (window_size > 0 && pos + 1u > window_size) ? (pos + 1u - window_size) : 0u;
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t grp = n_heads / n_kv_heads;
    const float isd = 1.0f / std::sqrt(float(head_dim));
    std::vector<float> sc(pos - start + 1u);
    for (uint32_t h = 0; h < n_heads; ++h) {
        const uint32_t kvh = h / grp;
        const float* qh = q + size_t(h) * head_dim;
        float mx = -std::numeric_limits<float>::infinity();
        for (uint32_t t = start; t <= pos; ++t) {
            const float* kh = k_cache + size_t(t) * kv_dim + size_t(kvh) * head_dim;
            float s = 0.0f;
            for (uint32_t d = 0; d < head_dim; ++d) s += qh[d] * kh[d];
            sc[t - start] = s * isd;
            mx = std::max(mx, sc[t - start]);
        }
        double den = 0.0;
        for (uint32_t t = start; t <= pos; ++t) { sc[t - start] = std::exp(sc[t - start] - mx); den += sc[t - start]; }
        float* oa = out_attn + size_t(h) * head_dim;
        std::fill(oa, oa + head_dim, 0.0f);
        for (uint32_t t = start; t <= pos; ++t) {
            const float w = float(double(sc[t - start]) / den);
            const float* vh = v_cache + size_t(t) * kv_dim + size_t(kvh) * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) oa[d] += w * vh[d];
        }
    }
    return ESMC_OK;
}
