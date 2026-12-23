#ifndef EXACT_SMC_KV_INTERNAL_H
#define EXACT_SMC_KV_INTERNAL_H

#include "exact_smc_kv.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

struct esmc_kv_page_t {
    float* data = nullptr;
    std::atomic<uint32_t> refcount{0};
    bool in_use = false;

    esmc_kv_page_t() = default;
    esmc_kv_page_t(const esmc_kv_page_t&) = delete;
    esmc_kv_page_t& operator=(const esmc_kv_page_t&) = delete;
};

struct esmc_kv_sequence_t {
    std::vector<uint32_t> page_ids;
    uint32_t num_tokens = 0;
    bool alive = false;
};

struct esmc_kv_pool_t {
    uint32_t head_dim = 0;
    uint32_t tokens_per_page = 0;
    uint32_t max_pages = 0;
    size_t page_floats = 0;
    size_t page_bytes = 0;
    uint32_t next_seq_id = 1;

    mutable std::mutex mu;
    std::vector<esmc_kv_page_t> pages;
    std::vector<uint32_t> free_pages;
    std::unordered_map<uint32_t, esmc_kv_sequence_t> seqs;

    uint64_t active_pages = 0;
    uint64_t total_allocated_pages = 0;
    uint64_t total_reclaimed_pages = 0;
    uint64_t zero_copy_bytes_copied = 0;
    uint64_t cow_bytes_copied = 0;
    uint64_t active_sequences = 0;

    ~esmc_kv_pool_t() {
        for (auto& p : pages) {
            if (p.data != nullptr) {
                std::free(p.data);
                p.data = nullptr;
            }
        }
    }

    bool alloc_page_locked(uint32_t* out_page_id) {
        if (free_pages.empty()) {
            return false;
        }
        const uint32_t pid = free_pages.back();
        free_pages.pop_back();
        esmc_kv_page_t& pg = pages[pid];
        std::memset(pg.data, 0, page_bytes);
        pg.refcount.store(1, std::memory_order_release);
        pg.in_use = true;
        ++active_pages;
        ++total_allocated_pages;
        *out_page_id = pid;
        return true;
    }

    void retain_page_locked(uint32_t pid) {
        pages[pid].refcount.fetch_add(1, std::memory_order_relaxed);
    }

    void release_page_locked(uint32_t pid) {
        esmc_kv_page_t& pg = pages[pid];
        if (pg.refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            pg.in_use = false;
            free_pages.push_back(pid);
            --active_pages;
            ++total_reclaimed_pages;
        }
    }

    float* key_slot(uint32_t pid, uint32_t slot) const {
        return pages[pid].data + static_cast<size_t>(slot) * 2u * head_dim;
    }

    float* val_slot(uint32_t pid, uint32_t slot) const {
        return key_slot(pid, slot) + head_dim;
    }
};

#endif
