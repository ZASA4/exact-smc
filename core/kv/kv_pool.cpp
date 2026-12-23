#include "kv_internal.hpp"

#include <new>

namespace {

constexpr size_t kPageAlignBytes = 64;

size_t round_up_align(size_t bytes, size_t align) {
    return ((bytes + align - 1) / align) * align;
}

}

extern "C" esmc_status_t esmc_kv_pool_create(
    uint32_t head_dim,
    uint32_t tokens_per_page,
    uint32_t max_pages,
    esmc_kv_pool_t** out_pool) {
    if (out_pool == nullptr || head_dim == 0 || tokens_per_page == 0 || max_pages == 0) {
        return ESMC_ERR_INVALID_ARG;
    }

    auto* pool = new (std::nothrow) esmc_kv_pool_t();
    if (pool == nullptr) {
        return ESMC_ERR_OUT_OF_MEMORY;
    }
    pool->head_dim = head_dim;
    pool->tokens_per_page = tokens_per_page;
    pool->max_pages = max_pages;
    pool->page_floats = static_cast<size_t>(tokens_per_page) * 2u * head_dim;
    pool->page_bytes = round_up_align(pool->page_floats * sizeof(float), kPageAlignBytes);

    try {
        std::vector<esmc_kv_page_t> tmp(max_pages);
        pool->pages.swap(tmp);
        pool->free_pages.reserve(max_pages);
        for (uint32_t i = 0; i < max_pages; ++i) {
            void* ptr = nullptr;
            if (::posix_memalign(&ptr, kPageAlignBytes, pool->page_bytes) != 0 || ptr == nullptr) {
                delete pool;
                return ESMC_ERR_OUT_OF_MEMORY;
            }
            pool->pages[i].data = static_cast<float*>(ptr);
            std::memset(pool->pages[i].data, 0, pool->page_bytes);
            pool->free_pages.push_back(max_pages - 1u - i);
        }
    } catch (...) {
        delete pool;
        return ESMC_ERR_OUT_OF_MEMORY;
    }
    *out_pool = pool;
    return ESMC_OK;
}

extern "C" void esmc_kv_pool_destroy(esmc_kv_pool_t* pool) {
    delete pool;
}

extern "C" esmc_status_t esmc_kv_get_stats(
    const esmc_kv_pool_t* pool,
    esmc_kv_stats_t* out_stats) {
    if (pool == nullptr || out_stats == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(pool->mu);
    out_stats->active_pages = pool->active_pages;
    out_stats->total_allocated_pages = pool->total_allocated_pages;
    out_stats->total_reclaimed_pages = pool->total_reclaimed_pages;
    out_stats->zero_copy_bytes_copied = pool->zero_copy_bytes_copied;
    out_stats->cow_bytes_copied = pool->cow_bytes_copied;
    out_stats->active_sequences = pool->active_sequences;
    return ESMC_OK;
}
