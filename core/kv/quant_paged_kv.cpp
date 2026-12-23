#include "quant_kv_internal.hpp"

#include <limits>
#include <unordered_set>

using namespace esmc_quant_kv;

extern "C" esmc_status_t esmc_kv_quant_pool_create(
    esmc_kv_quant_mode_t mode, uint32_t head_dim, uint32_t tokens_per_page,
    uint32_t sink_tokens, uint32_t max_pages, esmc_kv_quant_pool_t** out_pool) {
    if (!out_pool || (mode != ESMC_KV_Q8_0 && mode != ESMC_KV_Q4_0) ||
        head_dim == 0 || (head_dim % 32u) != 0 || tokens_per_page == 0 || max_pages == 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    auto* p = new esmc_kv_quant_pool_t();
    p->mode = mode;
    p->head_dim = head_dim;
    p->tokens_per_page = tokens_per_page;
    p->sink_tokens = sink_tokens;
    p->max_pages = max_pages;
    p->vec_qbytes = static_cast<size_t>(head_dim / 32u) * block_bytes_for(mode);
    p->qpage_bytes = static_cast<size_t>(tokens_per_page) * 2u * p->vec_qbytes;
    *out_pool = p;
    return ESMC_OK;
}

extern "C" void esmc_kv_quant_pool_destroy(esmc_kv_quant_pool_t* pool) { delete pool; }

extern "C" esmc_status_t esmc_kv_quant_create_sequence(esmc_kv_quant_pool_t* pool, uint32_t* out_seq_id) {
    if (!pool || !out_seq_id) return ESMC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(pool->mu);
    const uint32_t sid = pool->next_seq_id++;
    QuantSeq s{};
    s.alive = true;
    pool->seqs.emplace(sid, std::move(s));
    *out_seq_id = sid;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_kv_quant_fork_sequence(
    esmc_kv_quant_pool_t* pool, uint32_t parent_seq_id, uint32_t* out_child_seq_id) {
    if (!pool || !out_child_seq_id) return ESMC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(pool->mu);
    auto it = pool->seqs.find(parent_seq_id);
    if (it == pool->seqs.end() || !it->second.alive) return ESMC_ERR_INVALID_ARG;
    const uint32_t cid = pool->next_seq_id++;
    pool->seqs.emplace(cid, it->second);
    *out_child_seq_id = cid;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_kv_quant_release_sequence(esmc_kv_quant_pool_t* pool, uint32_t seq_id) {
    if (!pool) return ESMC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(pool->mu);
    auto it = pool->seqs.find(seq_id);
    if (it == pool->seqs.end()) return ESMC_ERR_INVALID_ARG;
    pool->seqs.erase(it);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_kv_quant_append_token(
    esmc_kv_quant_pool_t* pool, uint32_t seq_id, const float* k_vec, const float* v_vec) {
    if (!pool || !k_vec || !v_vec) return ESMC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(pool->mu);
    auto it = pool->seqs.find(seq_id);
    if (it == pool->seqs.end() || !it->second.alive) return ESMC_ERR_INVALID_ARG;
    QuantSeq& s = it->second;
    if (s.sink_used < pool->sink_tokens) {
        if (!s.sink) {
            s.sink = std::make_shared<SinkPage>();
            s.sink->data.assign(static_cast<size_t>(pool->sink_tokens) * 2u * pool->head_dim, 0.0f);
        } else if (s.sink.use_count() > 1) {
            auto copy = std::make_shared<SinkPage>();
            copy->data = s.sink->data;
            pool->cow_bytes_copied += copy->data.size() * sizeof(float);
            s.sink = std::move(copy);
        }
        float* dst = s.sink->data.data() + static_cast<size_t>(s.sink_used) * 2u * pool->head_dim;
        std::memcpy(dst, k_vec, pool->head_dim * sizeof(float));
        std::memcpy(dst + pool->head_dim, v_vec, pool->head_dim * sizeof(float));
        ++s.sink_used;
        return ESMC_OK;
    }
    const uint32_t slot = s.quant_used % pool->tokens_per_page;
    if (slot == 0u) {
        if (s.qpages.size() >= pool->max_pages) return ESMC_ERR_OUT_OF_MEMORY;
        auto np = std::make_shared<QuantPage>();
        np->data.assign(pool->qpage_bytes, 0u);
        s.qpages.push_back(std::move(np));
    } else if (s.qpages.back().use_count() > 1) {
        auto copy = std::make_shared<QuantPage>();
        copy->data = s.qpages.back()->data;
        pool->cow_bytes_copied += copy->data.size();
        s.qpages.back() = std::move(copy);
    }
    uint8_t* dst = s.qpages.back()->data.data() + static_cast<size_t>(slot) * 2u * pool->vec_qbytes;
    quantize_vec(pool->mode, k_vec, dst, pool->head_dim);
    quantize_vec(pool->mode, v_vec, dst + pool->vec_qbytes, pool->head_dim);
    ++s.quant_used;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_kv_quant_read_token(
    const esmc_kv_quant_pool_t* pool, uint32_t seq_id, uint32_t token_idx, float* out_k, float* out_v) {
    if (!pool || !out_k || !out_v) return ESMC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(pool->mu);
    auto it = pool->seqs.find(seq_id);
    if (it == pool->seqs.end() || !it->second.alive) return ESMC_ERR_INVALID_ARG;
    const QuantSeq& s = it->second;
    if (token_idx < s.sink_used) {
        const float* src = s.sink->data.data() + static_cast<size_t>(token_idx) * 2u * pool->head_dim;
        std::memcpy(out_k, src, pool->head_dim * sizeof(float));
        std::memcpy(out_v, src + pool->head_dim, pool->head_dim * sizeof(float));
        return ESMC_OK;
    }
    const uint32_t qidx = token_idx - s.sink_used;
    if (qidx >= s.quant_used) return ESMC_ERR_INVALID_ARG;
    const uint8_t* src = s.qpages[qidx / pool->tokens_per_page]->data.data() +
                         static_cast<size_t>(qidx % pool->tokens_per_page) * 2u * pool->vec_qbytes;
    dequantize_vec(pool->mode, src, out_k, pool->head_dim);
    dequantize_vec(pool->mode, src + pool->vec_qbytes, out_v, pool->head_dim);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_kv_quant_apply_resampling(
    esmc_kv_quant_pool_t* pool, const uint32_t* seq_ids, const uint32_t* ancestors, uint32_t n_particles) {
    if (!pool || !seq_ids || !ancestors || n_particles == 0) return ESMC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(pool->mu);
    std::vector<QuantSeq> next_state;
    next_state.reserve(n_particles);
    for (uint32_t i = 0; i < n_particles; ++i) {
        if (ancestors[i] >= n_particles) return ESMC_ERR_INVALID_ARG;
        auto it = pool->seqs.find(seq_ids[ancestors[i]]);
        if (it == pool->seqs.end() || !it->second.alive) return ESMC_ERR_INVALID_ARG;
        next_state.push_back(it->second);
    }
    for (uint32_t i = 0; i < n_particles; ++i) pool->seqs[seq_ids[i]] = next_state[i];
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_kv_quant_get_stats(
    const esmc_kv_quant_pool_t* pool, esmc_kv_quant_stats_t* out_stats) {
    if (!pool || !out_stats) return ESMC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(pool->mu);
    std::unordered_set<const void*> uniq_sinks, uniq_qpages;
    uint64_t comp_bytes = 0, fp32_bytes = 0;
    for (const auto& kv : pool->seqs) {
        const QuantSeq& s = kv.second;
        if (s.sink && uniq_sinks.insert(s.sink.get()).second) {
            comp_bytes += static_cast<uint64_t>(s.sink_used) * 2u * pool->head_dim * sizeof(float);
            fp32_bytes += static_cast<uint64_t>(s.sink_used) * 2u * pool->head_dim * sizeof(float);
        }
        for (size_t p = 0; p < s.qpages.size(); ++p) {
            if (uniq_qpages.insert(s.qpages[p].get()).second) {
                const uint32_t toks = (p + 1u == s.qpages.size() && (s.quant_used % pool->tokens_per_page) != 0u)
                    ? (s.quant_used % pool->tokens_per_page) : pool->tokens_per_page;
                comp_bytes += static_cast<uint64_t>(toks) * 2u * pool->vec_qbytes;
                fp32_bytes += static_cast<uint64_t>(toks) * 2u * pool->head_dim * sizeof(float);
            }
        }
    }
    out_stats->active_sink_pages = uniq_sinks.size();
    out_stats->active_quant_pages = uniq_qpages.size();
    out_stats->zero_copy_bytes_copied = pool->zero_copy_bytes_copied;
    out_stats->cow_bytes_copied = pool->cow_bytes_copied;
    out_stats->active_sequences = pool->seqs.size();
    out_stats->fp32_equivalent_bytes = fp32_bytes;
    out_stats->compressed_bytes = comp_bytes;
    out_stats->compression_ratio = comp_bytes > 0 ? double(fp32_bytes) / double(comp_bytes) : 1.0;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_flash_decode_quant_kv(
    const esmc_kv_quant_pool_t* pool, const uint32_t* seq_ids, uint32_t n_particles,
    const float* queries, float inv_sqrt_d, float* out_attn) {
    if (!pool || !seq_ids || n_particles == 0 || !queries || !out_attn) return ESMC_ERR_INVALID_ARG;
    const uint32_t hd = pool->head_dim;
    std::vector<float> kb(hd), vb(hd), acc(hd);
    auto step = [&](const float* q, const float* k, const float* v, float& m, float& l) {
        float score = 0.0f;
        for (uint32_t d = 0; d < hd; ++d) score += q[d] * k[d];
        score *= inv_sqrt_d;
        if (l == 0.0f) {
            m = score; l = 1.0f;
            for (uint32_t d = 0; d < hd; ++d) acc[d] = v[d];
        } else if (score > m) {
            const float ao = std::exp(m - score);
            m = score; l = l * ao + 1.0f;
            for (uint32_t d = 0; d < hd; ++d) acc[d] = acc[d] * ao + v[d];
        } else {
            const float av = std::exp(score - m);
            l += av;
            for (uint32_t d = 0; d < hd; ++d) acc[d] += v[d] * av;
        }
    };
    std::lock_guard<std::mutex> lk(pool->mu);
    for (uint32_t i = 0; i < n_particles; ++i) {
        auto it = pool->seqs.find(seq_ids[i]);
        if (it == pool->seqs.end() || !it->second.alive) return ESMC_ERR_INVALID_ARG;
        const QuantSeq& s = it->second;
        const float* q = queries + static_cast<size_t>(i) * hd;
        float m = -std::numeric_limits<float>::infinity(), l = 0.0f;
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (uint32_t t = 0; t < s.sink_used; ++t) {
            const float* src = s.sink->data.data() + static_cast<size_t>(t) * 2u * hd;
            step(q, src, src + hd, m, l);
        }
        for (uint32_t t = 0; t < s.quant_used; ++t) {
            const uint8_t* src = s.qpages[t / pool->tokens_per_page]->data.data() +
                                 static_cast<size_t>(t % pool->tokens_per_page) * 2u * pool->vec_qbytes;
            dequantize_vec(pool->mode, src, kb.data(), hd);
            dequantize_vec(pool->mode, src + pool->vec_qbytes, vb.data(), hd);
            step(q, kb.data(), vb.data(), m, l);
        }
        float* dst = out_attn + static_cast<size_t>(i) * hd;
        const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
        for (uint32_t d = 0; d < hd; ++d) dst[d] = acc[d] * inv_l;
    }
    return ESMC_OK;
}
