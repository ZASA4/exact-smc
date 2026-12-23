#include "exact_smc_flash.h"
#include "exact_smc_pool.h"
#include "kv_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

inline float dot_f32(const float* a, const float* b, size_t n) {
#if defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    float sum = vaddvq_f32(acc);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

inline void online_update(float score, const float* v, size_t hd, float& m, float& l, float* o) {
    if (l == 0.0f) {
        m = score;
        l = 1.0f;
        std::memcpy(o, v, hd * sizeof(float));
        return;
    }
    const bool grow = (score > m);
    const float ao = grow ? std::exp(m - score) : 1.0f;
    const float av = grow ? 1.0f : std::exp(score - m);
    if (grow) {
        m = score;
        l = l * ao + 1.0f;
    } else {
        l += av;
    }
#if defined(__aarch64__)
    const float32x4_t vao = vdupq_n_f32(ao);
    const float32x4_t vav = vdupq_n_f32(av);
    size_t d = 0;
    for (; d + 4u <= hd; d += 4u) {
        float32x4_t vo = vmulq_f32(vld1q_f32(o + d), vao);
        vst1q_f32(o + d, vfmaq_f32(vo, vld1q_f32(v + d), vav));
    }
    for (; d < hd; ++d) o[d] = o[d] * ao + v[d] * av;
#else
    for (size_t d = 0; d < hd; ++d) o[d] = o[d] * ao + v[d] * av;
#endif
}

inline void merge_state(
    float m_src, float l_src, const float* o_src, size_t hd,
    float& m_dst, float& l_dst, float* o_dst) {
    if (l_src == 0.0f) return;
    if (l_dst == 0.0f) {
        m_dst = m_src;
        l_dst = l_src;
        std::memcpy(o_dst, o_src, hd * sizeof(float));
        return;
    }
    const float m_new = std::max(m_dst, m_src);
    const float ad = std::exp(m_dst - m_new);
    const float as = std::exp(m_src - m_new);
#if defined(__aarch64__)
    const float32x4_t vad = vdupq_n_f32(ad);
    const float32x4_t vas = vdupq_n_f32(as);
    size_t d = 0;
    for (; d + 4u <= hd; d += 4u) {
        float32x4_t vd = vmulq_f32(vld1q_f32(o_dst + d), vad);
        vst1q_f32(o_dst + d, vfmaq_f32(vd, vld1q_f32(o_src + d), vas));
    }
    for (; d < hd; ++d) o_dst[d] = o_dst[d] * ad + o_src[d] * as;
#else
    for (size_t d = 0; d < hd; ++d) o_dst[d] = o_dst[d] * ad + o_src[d] * as;
#endif
    l_dst = l_dst * ad + l_src * as;
    m_dst = m_new;
}

struct SeqSnapshot {
    std::vector<uint32_t> page_ids;
    uint32_t num_tokens = 0;
};

struct SplitKState {
    std::vector<float> m, l, o;
};

struct PrefixCtx {
    const esmc_kv_pool_t* pool;
    const std::vector<uint32_t>* shared_pids;
    uint32_t n_particles, head_dim, tpp;
    const float* queries;
    float inv_sqrt_d;
    size_t chunk_pages;
    std::vector<SplitKState>* chunks;
};

void prefix_chunk_worker(size_t start, size_t end, void* raw) {
    auto* ctx = static_cast<PrefixCtx*>(raw);
    const size_t hd = ctx->head_dim;
    for (size_t c = start; c < end; ++c) {
        const size_t p_begin = c * ctx->chunk_pages;
        const size_t p_end = std::min(p_begin + ctx->chunk_pages, ctx->shared_pids->size());
        SplitKState& st = (*ctx->chunks)[c];
        st.m.assign(ctx->n_particles, -std::numeric_limits<float>::infinity());
        st.l.assign(ctx->n_particles, 0.0f);
        st.o.assign(static_cast<size_t>(ctx->n_particles) * hd, 0.0f);
        for (size_t p = p_begin; p < p_end; ++p) {
            const uint32_t pid = (*ctx->shared_pids)[p];
            for (uint32_t s = 0; s < ctx->tpp; ++s) {
                const float* k_ptr = ctx->pool->key_slot(pid, s);
                const float* v_ptr = ctx->pool->val_slot(pid, s);
                for (uint32_t i = 0; i < ctx->n_particles; ++i) {
                    const float score = dot_f32(ctx->queries + i * hd, k_ptr, hd) * ctx->inv_sqrt_d;
                    online_update(score, v_ptr, hd, st.m[i], st.l[i], st.o.data() + i * hd);
                }
            }
        }
    }
}

struct TailCtx {
    const esmc_kv_pool_t* pool;
    const std::vector<SeqSnapshot>* snaps;
    size_t common_pages;
    uint32_t head_dim, tpp;
    const float* queries;
    float inv_sqrt_d;
    std::vector<float>* m_all;
    std::vector<float>* l_all;
    std::vector<float>* o_all;
    float* out_attn;
};

void tail_worker(size_t start, size_t end, void* raw) {
    auto* ctx = static_cast<TailCtx*>(raw);
    const size_t hd = ctx->head_dim;
    for (size_t i = start; i < end; ++i) {
        const SeqSnapshot& sn = (*ctx->snaps)[i];
        float& m = (*ctx->m_all)[i];
        float& l = (*ctx->l_all)[i];
        float* o = ctx->o_all->data() + i * hd;
        const float* q = ctx->queries + i * hd;
        for (size_t p = ctx->common_pages; p < sn.page_ids.size(); ++p) {
            const uint32_t pid = sn.page_ids[p];
            const uint32_t limit = std::min(ctx->tpp, sn.num_tokens - static_cast<uint32_t>(p * ctx->tpp));
            for (uint32_t s = 0; s < limit; ++s) {
                const float score = dot_f32(q, ctx->pool->key_slot(pid, s), hd) * ctx->inv_sqrt_d;
                online_update(score, ctx->pool->val_slot(pid, s), hd, m, l, o);
            }
        }
        float* dst = ctx->out_attn + i * hd;
        if (l > 0.0f) {
            const float inv_l = 1.0f / l;
            for (size_t d = 0; d < hd; ++d) dst[d] = o[d] * inv_l;
        } else {
            std::memset(dst, 0, hd * sizeof(float));
        }
    }
}

bool snapshot_seqs(
    const esmc_kv_pool_t* pool, const uint32_t* seq_ids, uint32_t n_particles,
    std::vector<SeqSnapshot>& out_snaps, uint32_t* out_hd, uint32_t* out_tpp) {
    std::lock_guard<std::mutex> lk(pool->mu);
    *out_hd = pool->head_dim;
    *out_tpp = pool->tokens_per_page;
    out_snaps.resize(n_particles);
    for (uint32_t i = 0; i < n_particles; ++i) {
        auto it = pool->seqs.find(seq_ids[i]);
        if (it == pool->seqs.end() || !it->second.alive || it->second.num_tokens == 0) return false;
        out_snaps[i] = {it->second.page_ids, it->second.num_tokens};
    }
    return true;
}

}

extern "C" esmc_status_t esmc_flash_decode_batched(
    const esmc_kv_pool_t* pool, const uint32_t* seq_ids, uint32_t n_particles,
    const float* queries, float inv_sqrt_d, float* out_attn, esmc_flash_telemetry_t* out_tel) {
    if (!pool || !seq_ids || n_particles == 0 || !queries || !out_attn) return ESMC_ERR_INVALID_ARG;
    std::vector<SeqSnapshot> snaps;
    uint32_t hd = 0, tpp = 0;
    if (!snapshot_seqs(pool, seq_ids, n_particles, snaps, &hd, &tpp)) return ESMC_ERR_INVALID_ARG;

    size_t min_full = snaps[0].num_tokens / tpp;
    for (uint32_t i = 1; i < n_particles; ++i) {
        min_full = std::min(min_full, static_cast<size_t>(snaps[i].num_tokens / tpp));
    }
    size_t common_pages = 0;
    while (common_pages < min_full) {
        const uint32_t pid = snaps[0].page_ids[common_pages];
        bool ok = true;
        for (uint32_t i = 1; i < n_particles; ++i) {
            if (snaps[i].page_ids[common_pages] != pid) { ok = false; break; }
        }
        if (!ok) break;
        ++common_pages;
    }

    std::vector<uint32_t> shared(snaps[0].page_ids.begin(), snaps[0].page_ids.begin() + common_pages);
    std::vector<float> m_all(n_particles, -std::numeric_limits<float>::infinity());
    std::vector<float> l_all(n_particles, 0.0f);
    std::vector<float> o_all(static_cast<size_t>(n_particles) * hd, 0.0f);

    if (common_pages > 0) {
        const size_t n_threads = std::max<size_t>(1u, esmc_pool_num_threads());
        const size_t n_chunks = (common_pages >= 4u) ? std::min(common_pages, n_threads) : 1u;
        const size_t chunk_pages = (common_pages + n_chunks - 1u) / n_chunks;
        std::vector<SplitKState> chunks(n_chunks);
        PrefixCtx pctx{pool, &shared, n_particles, hd, tpp, queries, inv_sqrt_d, chunk_pages, &chunks};
        if (n_chunks > 1u) esmc_parallel_for(n_chunks, 1u, prefix_chunk_worker, &pctx);
        else prefix_chunk_worker(0u, 1u, &pctx);
        for (size_t c = 0; c < n_chunks; ++c) {
            for (uint32_t i = 0; i < n_particles; ++i) {
                merge_state(chunks[c].m[i], chunks[c].l[i], chunks[c].o.data() + i * hd,
                            hd, m_all[i], l_all[i], o_all.data() + i * hd);
            }
        }
    }

    TailCtx tctx{pool, &snaps, common_pages, hd, tpp, queries, inv_sqrt_d, &m_all, &l_all, &o_all, out_attn};
    esmc_parallel_for(n_particles, 4u, tail_worker, &tctx);

    if (out_tel) {
        uint64_t unshared = 0, tail_loads = 0;
        for (const auto& sn : snaps) {
            unshared += sn.page_ids.size();
            tail_loads += (sn.page_ids.size() - common_pages);
        }
        const uint64_t total = static_cast<uint64_t>(common_pages) + tail_loads;
        out_tel->shared_prefix_pages = common_pages;
        out_tel->total_page_loads = total;
        out_tel->unshared_page_loads = unshared;
        out_tel->prefix_page_read_reduction_pct =
            unshared > 0 ? 100.0 * (1.0 - static_cast<double>(total) / static_cast<double>(unshared)) : 0.0;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_flash_decode_reference(
    const esmc_kv_pool_t* pool, const uint32_t* seq_ids, uint32_t n_particles,
    const float* queries, float inv_sqrt_d, float* out_attn) {
    if (!pool || !seq_ids || n_particles == 0 || !queries || !out_attn) return ESMC_ERR_INVALID_ARG;
    std::vector<SeqSnapshot> snaps;
    uint32_t hd = 0, tpp = 0;
    if (!snapshot_seqs(pool, seq_ids, n_particles, snaps, &hd, &tpp)) return ESMC_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < n_particles; ++i) {
        const SeqSnapshot& sn = snaps[i];
        const float* q = queries + static_cast<size_t>(i) * hd;
        std::vector<float> scores(sn.num_tokens);
        float max_s = -std::numeric_limits<float>::infinity();
        for (uint32_t t = 0; t < sn.num_tokens; ++t) {
            const float s = dot_f32(q, pool->key_slot(sn.page_ids[t / tpp], t % tpp), hd) * inv_sqrt_d;
            scores[t] = s;
            if (s > max_s) max_s = s;
        }
        double denom = 0.0;
        for (uint32_t t = 0; t < sn.num_tokens; ++t) {
            scores[t] = static_cast<float>(std::exp(static_cast<double>(scores[t] - max_s)));
            denom += scores[t];
        }
        float* dst = out_attn + static_cast<size_t>(i) * hd;
        std::memset(dst, 0, hd * sizeof(float));
        const double inv_d = 1.0 / denom;
        for (uint32_t t = 0; t < sn.num_tokens; ++t) {
            const float w = static_cast<float>(scores[t] * inv_d);
            const float* v = pool->val_slot(sn.page_ids[t / tpp], t % tpp);
            for (size_t d = 0; d < hd; ++d) dst[d] += w * v[d];
        }
    }
    return ESMC_OK;
}
