#include "kv_internal.hpp"

extern "C" esmc_status_t esmc_kv_create_sequence(
    esmc_kv_pool_t* pool,
    uint32_t* out_seq_id) {
    if (pool == nullptr || out_seq_id == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(pool->mu);
    const uint32_t sid = pool->next_seq_id++;
    esmc_kv_sequence_t seq;
    seq.alive = true;
    pool->seqs.emplace(sid, std::move(seq));
    ++pool->active_sequences;
    *out_seq_id = sid;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_kv_fork_sequence(
    esmc_kv_pool_t* pool,
    uint32_t parent_seq_id,
    uint32_t* out_child_seq_id) {
    if (pool == nullptr || out_child_seq_id == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(pool->mu);
    auto it = pool->seqs.find(parent_seq_id);
    if (it == pool->seqs.end() || !it->second.alive) {
        return ESMC_ERR_NOT_FOUND;
    }
    esmc_kv_sequence_t child;
    child.page_ids = it->second.page_ids;
    child.num_tokens = it->second.num_tokens;
    child.alive = true;
    for (uint32_t pid : child.page_ids) {
        pool->retain_page_locked(pid);
    }
    const uint32_t cid = pool->next_seq_id++;
    pool->seqs.emplace(cid, std::move(child));
    ++pool->active_sequences;
    *out_child_seq_id = cid;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_kv_release_sequence(
    esmc_kv_pool_t* pool,
    uint32_t seq_id) {
    if (pool == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(pool->mu);
    auto it = pool->seqs.find(seq_id);
    if (it == pool->seqs.end() || !it->second.alive) {
        return ESMC_ERR_NOT_FOUND;
    }
    for (uint32_t pid : it->second.page_ids) {
        pool->release_page_locked(pid);
    }
    pool->seqs.erase(it);
    --pool->active_sequences;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_kv_append_token(
    esmc_kv_pool_t* pool,
    uint32_t seq_id,
    const float* k_vec,
    const float* v_vec) {
    if (pool == nullptr || k_vec == nullptr || v_vec == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(pool->mu);
    auto it = pool->seqs.find(seq_id);
    if (it == pool->seqs.end() || !it->second.alive) {
        return ESMC_ERR_NOT_FOUND;
    }
    esmc_kv_sequence_t& seq = it->second;
    const uint32_t slot = seq.num_tokens % pool->tokens_per_page;
    uint32_t target_pid = 0;

    if (slot == 0) {
        if (!pool->alloc_page_locked(&target_pid)) {
            return ESMC_ERR_CAPACITY;
        }
        seq.page_ids.push_back(target_pid);
    } else {
        target_pid = seq.page_ids.back();
        if (pool->pages[target_pid].refcount.load(std::memory_order_acquire) > 1) {
            uint32_t new_pid = 0;
            if (!pool->alloc_page_locked(&new_pid)) {
                return ESMC_ERR_CAPACITY;
            }
            const size_t used_bytes =
                static_cast<size_t>(slot) * 2u * pool->head_dim * sizeof(float);
            std::memcpy(pool->pages[new_pid].data, pool->pages[target_pid].data, used_bytes);
            pool->cow_bytes_copied += used_bytes;
            pool->release_page_locked(target_pid);
            seq.page_ids.back() = new_pid;
            target_pid = new_pid;
        }
    }

    const size_t vec_bytes = static_cast<size_t>(pool->head_dim) * sizeof(float);
    std::memcpy(pool->key_slot(target_pid, slot), k_vec, vec_bytes);
    std::memcpy(pool->val_slot(target_pid, slot), v_vec, vec_bytes);
    ++seq.num_tokens;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_kv_read_token(
    esmc_kv_pool_t* pool,
    uint32_t seq_id,
    uint32_t token_idx,
    float* out_k,
    float* out_v) {
    if (pool == nullptr || out_k == nullptr || out_v == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(pool->mu);
    auto it = pool->seqs.find(seq_id);
    if (it == pool->seqs.end() || !it->second.alive || token_idx >= it->second.num_tokens) {
        return ESMC_ERR_NOT_FOUND;
    }
    const uint32_t page_idx = token_idx / pool->tokens_per_page;
    const uint32_t slot = token_idx % pool->tokens_per_page;
    const uint32_t pid = it->second.page_ids[page_idx];
    const size_t vec_bytes = static_cast<size_t>(pool->head_dim) * sizeof(float);
    std::memcpy(out_k, pool->key_slot(pid, slot), vec_bytes);
    std::memcpy(out_v, pool->val_slot(pid, slot), vec_bytes);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_kv_apply_resampling(
    esmc_kv_pool_t* pool,
    const uint32_t* seq_ids,
    const uint32_t* ancestors,
    uint32_t n_particles) {
    if (pool == nullptr || seq_ids == nullptr || ancestors == nullptr || n_particles == 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(pool->mu);
    std::vector<std::vector<uint32_t>> next_pages(n_particles);
    std::vector<uint32_t> next_tokens(n_particles, 0);

    for (uint32_t i = 0; i < n_particles; ++i) {
        if (ancestors[i] >= n_particles) {
            return ESMC_ERR_INVALID_ARG;
        }
        auto cur = pool->seqs.find(seq_ids[i]);
        auto anc = pool->seqs.find(seq_ids[ancestors[i]]);
        if (cur == pool->seqs.end() || !cur->second.alive ||
            anc == pool->seqs.end() || !anc->second.alive) {
            return ESMC_ERR_NOT_FOUND;
        }
        next_pages[i] = anc->second.page_ids;
        next_tokens[i] = anc->second.num_tokens;
    }

    for (uint32_t i = 0; i < n_particles; ++i) {
        for (uint32_t pid : next_pages[i]) {
            pool->retain_page_locked(pid);
        }
    }
    for (uint32_t i = 0; i < n_particles; ++i) {
        esmc_kv_sequence_t& dst = pool->seqs[seq_ids[i]];
        for (uint32_t pid : dst.page_ids) {
            pool->release_page_locked(pid);
        }
        dst.page_ids.swap(next_pages[i]);
        dst.num_tokens = next_tokens[i];
    }
    return ESMC_OK;
}
