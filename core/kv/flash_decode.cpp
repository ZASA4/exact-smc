#include "exact_smc_flash.h"
#include "exact_smc_pool.h"
#include "flash_neon_tile.hpp"
#include "kv_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

struct SeqSnapshot {
    std::vector<uint32_t> page_ids;
    uint32_t num_tokens = 0;
};

bool snapshot_seqs(
    const esmc_kv_pool_t* pool, const uint32_t* seq_ids, uint32_t n_particles,
    std::vector<SeqSnapshot>& out_snaps, uint32_t* out_kv_dim, uint32_t* out_tpp) {
    std::lock_guard<std::mutex> lk(pool->mu);
    *out_kv_dim = pool->head_dim;
    *out_tpp = pool->tokens_per_page;
    out_snaps.resize(n_particles);
    for (uint32_t i = 0; i < n_particles; ++i) {
        auto it = pool->seqs.find(seq_ids[i]);
        if (it == pool->seqs.end() || !it->second.alive || it->second.num_tokens == 0) return false;
        out_snaps[i] = {it->second.page_ids, it->second.num_tokens};
    }
    return true;
}

size_t find_common_prefix_pages(const std::vector<SeqSnapshot>& snaps, uint32_t tpp) {
    const uint32_t n = static_cast<uint32_t>(snaps.size());
    size_t min_full = snaps[0].num_tokens / tpp;
    for (uint32_t i = 1; i < n; ++i) {
        min_full = std::min(min_full, static_cast<size_t>(snaps[i].num_tokens / tpp));
    }
    size_t common = 0;
    while (common < min_full) {
        const uint32_t pid = snaps[0].page_ids[common];
        bool ok = true;
        for (uint32_t i = 1; i < n; ++i) {
            if (snaps[i].page_ids[common] != pid) { ok = false; break; }
        }
        if (!ok) break;
        ++common;
    }
    return common;
}

void fill_telemetry(
    const std::vector<SeqSnapshot>& snaps, size_t common_pages, esmc_flash_telemetry_t* out_tel) {
    if (!out_tel) return;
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

struct GqaTask {
    const esmc_kv_pool_t* pool;
    const std::vector<SeqSnapshot>* snaps;
    size_t common_pages;
    uint32_t n_particles;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t tpp;
    uint32_t p_groups;
    const float* queries;
    float inv_sqrt_d;
    float* out_attn;
};

void gqa_tiled_worker(size_t start, size_t end, void* raw) {
    auto* ctx = static_cast<GqaTask*>(raw);
    const size_t hd = ctx->head_dim;
    const uint32_t group = ctx->n_heads / ctx->n_kv_heads;
    std::vector<float> o_buf(4u * hd, 0.0f);

    for (size_t idx = start; idx < end; ++idx) {
        const uint32_t h = static_cast<uint32_t>(idx / ctx->p_groups);
        const uint32_t pg = static_cast<uint32_t>(idx % ctx->p_groups);
        const uint32_t p_base = pg * 4u;
        const uint32_t p_cnt = std::min(4u, ctx->n_particles - p_base);
        const size_t kv_off = static_cast<size_t>(h / group) * hd;

        const float* q_ptrs[4]{};
        float m[4]{-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                   -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        float l[4]{0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t k = 0; k < p_cnt; ++k) {
            q_ptrs[k] = ctx->queries + (static_cast<size_t>(p_base + k) * ctx->n_heads + h) * hd;
        }
        std::memset(o_buf.data(), 0, static_cast<size_t>(p_cnt) * hd * sizeof(float));

        const auto& shared_pids = (*ctx->snaps)[0].page_ids;
        if (p_cnt == 4u) {
            for (size_t p = 0; p < ctx->common_pages; ++p) {
                const uint32_t pid = shared_pids[p];
                for (uint32_t s = 0; s < ctx->tpp; ++s) {
                    const float* kp = ctx->pool->key_slot(pid, s) + kv_off;
                    const float* vp = ctx->pool->val_slot(pid, s) + kv_off;
                    float sc[4];
                    esmc_flash_tile::dot4(q_ptrs[0], q_ptrs[1], q_ptrs[2], q_ptrs[3], kp, hd, sc);
                    sc[0] *= ctx->inv_sqrt_d;
                    sc[1] *= ctx->inv_sqrt_d;
                    sc[2] *= ctx->inv_sqrt_d;
                    sc[3] *= ctx->inv_sqrt_d;
                    esmc_flash_tile::online_update4(
                        sc, vp, hd, m, l,
                        o_buf.data(), o_buf.data() + hd,
                        o_buf.data() + 2u * hd, o_buf.data() + 3u * hd);
                }
            }
        } else {
            for (size_t p = 0; p < ctx->common_pages; ++p) {
                const uint32_t pid = shared_pids[p];
                for (uint32_t s = 0; s < ctx->tpp; ++s) {
                    const float* kp = ctx->pool->key_slot(pid, s) + kv_off;
                    const float* vp = ctx->pool->val_slot(pid, s) + kv_off;
                    for (uint32_t k = 0; k < p_cnt; ++k) {
                        const float sc = esmc_flash_tile::dot1(q_ptrs[k], kp, hd) * ctx->inv_sqrt_d;
                        esmc_flash_tile::online_update1(sc, vp, hd, m[k], l[k], o_buf.data() + k * hd);
                    }
                }
            }
        }

        for (uint32_t k = 0; k < p_cnt; ++k) {
            const SeqSnapshot& sn = (*ctx->snaps)[p_base + k];
            float* ok = o_buf.data() + k * hd;
            for (size_t p = ctx->common_pages; p < sn.page_ids.size(); ++p) {
                const uint32_t pid = sn.page_ids[p];
                const uint32_t limit = std::min(ctx->tpp, sn.num_tokens - static_cast<uint32_t>(p * ctx->tpp));
                for (uint32_t s = 0; s < limit; ++s) {
                    const float* kp = ctx->pool->key_slot(pid, s) + kv_off;
                    const float* vp = ctx->pool->val_slot(pid, s) + kv_off;
                    const float sc = esmc_flash_tile::dot1(q_ptrs[k], kp, hd) * ctx->inv_sqrt_d;
                    esmc_flash_tile::online_update1(sc, vp, hd, m[k], l[k], ok);
                }
            }
            float* dst = ctx->out_attn + (static_cast<size_t>(p_base + k) * ctx->n_heads + h) * hd;
            if (l[k] > 0.0f) {
                const float inv_l = 1.0f / l[k];
                for (size_t d = 0; d < hd; ++d) dst[d] = ok[d] * inv_l;
            } else {
                std::memset(dst, 0, hd * sizeof(float));
            }
        }
    }
}

}

extern "C" esmc_status_t esmc_flash_decode_gqa_batched(
    const esmc_kv_pool_t* pool, const uint32_t* seq_ids, uint32_t n_particles,
    uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
    const float* queries, float inv_sqrt_d, float* out_attn, esmc_flash_telemetry_t* out_tel) {
    if (!pool || !seq_ids || n_particles == 0 || !queries || !out_attn ||
        n_heads == 0 || n_kv_heads == 0 || head_dim == 0 || (n_heads % n_kv_heads) != 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::vector<SeqSnapshot> snaps;
    uint32_t kv_dim = 0, tpp = 0;
    if (!snapshot_seqs(pool, seq_ids, n_particles, snaps, &kv_dim, &tpp)) return ESMC_ERR_INVALID_ARG;
    if (kv_dim != n_kv_heads * head_dim) return ESMC_ERR_INVALID_ARG;

    const size_t common_pages = find_common_prefix_pages(snaps, tpp);
    const uint32_t p_groups = (n_particles + 3u) / 4u;
    const size_t total_tasks = static_cast<size_t>(n_heads) * p_groups;
    GqaTask task{pool, &snaps, common_pages, n_particles, n_heads, n_kv_heads, head_dim,
                 tpp, p_groups, queries, inv_sqrt_d, out_attn};
    esmc_status_t rc = ESMC_OK;
    if (total_tasks > 1u) rc = esmc_parallel_for(total_tasks, 1u, gqa_tiled_worker, &task);
    else gqa_tiled_worker(0u, 1u, &task);
    fill_telemetry(snaps, common_pages, out_tel);
    return rc;
}

extern "C" esmc_status_t esmc_flash_decode_batched(
    const esmc_kv_pool_t* pool, const uint32_t* seq_ids, uint32_t n_particles,
    const float* queries, float inv_sqrt_d, float* out_attn, esmc_flash_telemetry_t* out_tel) {
    if (!pool) return ESMC_ERR_INVALID_ARG;
    return esmc_flash_decode_gqa_batched(
        pool, seq_ids, n_particles, 1u, 1u, pool->head_dim, queries, inv_sqrt_d, out_attn, out_tel);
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
            const float s = esmc_flash_tile::dot1(q, pool->key_slot(sn.page_ids[t / tpp], t % tpp), hd) * inv_sqrt_d;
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
