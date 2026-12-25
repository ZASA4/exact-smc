#include "exact_smc_kv_swap.h"
#include "exact_smc_pcec.h"
#include "exact_smc_pool.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

bool pwrite_all(int fd, const void* buf, size_t n, off_t off) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::pwrite(fd, p + done, n - done, off + off_t(done));
        if (w > 0) { done += size_t(w); continue; }
        if (w < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

bool pread_all(int fd, void* buf, size_t n, off_t off) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, n - done, off + off_t(done));
        if (r > 0) { done += size_t(r); continue; }
        if (r < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

bool ct_eq32(const uint8_t a[32], const uint8_t b[32]) {
    volatile uint8_t diff = 0;
    for (int i = 0; i < 32; ++i) diff = uint8_t(diff | uint8_t(a[i] ^ b[i]));
    return diff == 0;
}

struct SlotMeta {
    bool occupied = false;
    uint32_t slot = 0;
    uint8_t sha256[32]{};
};

}

struct esmc_kv_swap_t {
    std::string path;
    int fd = -1;
    size_t page_bytes = 0;
    uint32_t max_pages = 0;
    bool nocache = false;
    mutable std::mutex mu;
    std::vector<uint32_t> free_slots;
    std::unordered_map<uint32_t, SlotMeta> table;
    std::unordered_map<uint32_t, std::vector<uint8_t>> staged;
    esmc_kv_swap_stats_t stats{};
};

extern "C" esmc_status_t esmc_kv_swap_create(
    const char* file_path, size_t page_bytes, uint32_t max_pages, esmc_kv_swap_t** out_swap) {
    if (!file_path || file_path[0] == '\0' || page_bytes == 0 || max_pages == 0 || !out_swap) {
        return ESMC_ERR_INVALID_ARG;
    }
    const int fd = ::open(file_path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return ESMC_ERR_INVALID_ARG;
    bool nocache = false;
#ifdef __APPLE__
    if (::fcntl(fd, F_NOCACHE, 1) == 0) nocache = true;
#endif
    if (page_bytes > static_cast<size_t>(std::numeric_limits<off_t>::max()) / max_pages) {
        ::close(fd);
        ::unlink(file_path);
        return ESMC_ERR_INVALID_ARG;
    }
    const off_t total_size = off_t(page_bytes) * off_t(max_pages);
    if (::ftruncate(fd, total_size) != 0) {
        ::close(fd);
        ::unlink(file_path);
        return ESMC_ERR_OUT_OF_MEMORY;
    }
    auto* swap = new esmc_kv_swap_t();
    swap->path = file_path;
    swap->fd = fd;
    swap->page_bytes = page_bytes;
    swap->max_pages = max_pages;
    swap->nocache = nocache;
    swap->stats.nocache_enabled = nocache ? 1 : 0;
    swap->free_slots.reserve(max_pages);
    for (uint32_t i = max_pages; i > 0; --i) swap->free_slots.push_back(i - 1u);
    *out_swap = swap;
    return ESMC_OK;
}

extern "C" void esmc_kv_swap_destroy(esmc_kv_swap_t* swap) {
    if (!swap) return;
    if (swap->fd >= 0) ::close(swap->fd);
    if (!swap->path.empty()) ::unlink(swap->path.c_str());
    delete swap;
}

extern "C" esmc_status_t esmc_kv_swap_evict(
    esmc_kv_swap_t* swap, uint32_t page_id, const void* src_data) {
    if (!swap || !src_data) return ESMC_ERR_INVALID_ARG;
    uint8_t digest[32]{};
    const esmc_status_t hrc = esmc_sha256(static_cast<const uint8_t*>(src_data), swap->page_bytes, digest);
    if (hrc != ESMC_OK) return hrc;

    uint32_t slot = 0;
    {
        std::lock_guard<std::mutex> lk(swap->mu);
        auto it = swap->table.find(page_id);
        if (it != swap->table.end() && it->second.occupied) {
            slot = it->second.slot;
        } else {
            if (swap->free_slots.empty()) return ESMC_ERR_CAPACITY;
            slot = swap->free_slots.back();
            swap->free_slots.pop_back();
        }
        swap->staged.erase(page_id);
    }

    const off_t off = off_t(slot) * off_t(swap->page_bytes);
    if (!pwrite_all(swap->fd, src_data, swap->page_bytes, off)) return ESMC_ERR_NUMERICAL;

    {
        std::lock_guard<std::mutex> lk(swap->mu);
        SlotMeta m{};
        m.occupied = true;
        m.slot = slot;
        std::memcpy(m.sha256, digest, 32);
        swap->table[page_id] = m;
        swap->stats.pages_evicted += 1u;
        swap->stats.bytes_written += swap->page_bytes;
    }
    return ESMC_OK;
}

namespace {

struct PrefetchCtx {
    esmc_kv_swap_t* swap;
    const uint32_t* page_ids;
};

void prefetch_worker(size_t begin, size_t end, void* raw) {
    auto* ctx = static_cast<PrefetchCtx*>(raw);
    esmc_kv_swap_t* s = ctx->swap;
    std::vector<uint8_t> buf(s->page_bytes);
    for (size_t i = begin; i < end; ++i) {
        const uint32_t pid = ctx->page_ids[i];
        uint32_t slot = 0;
        {
            std::lock_guard<std::mutex> lk(s->mu);
            auto it = s->table.find(pid);
            if (it == s->table.end() || !it->second.occupied) continue;
            if (s->staged.find(pid) != s->staged.end()) continue;
            slot = it->second.slot;
        }
        const off_t off = off_t(slot) * off_t(s->page_bytes);
        if (!pread_all(s->fd, buf.data(), s->page_bytes, off)) continue;
        {
            std::lock_guard<std::mutex> lk(s->mu);
            s->staged[pid] = buf;
            s->stats.bytes_read += s->page_bytes;
        }
    }
}

}

extern "C" esmc_status_t esmc_kv_swap_prefetch_async(
    esmc_kv_swap_t* swap, const uint32_t* page_ids, size_t count) {
    if (!swap || (count > 0 && !page_ids)) return ESMC_ERR_INVALID_ARG;
    if (count == 0) return ESMC_OK;
    PrefetchCtx ctx{swap, page_ids};
    return esmc_parallel_for(count, 4u, prefetch_worker, &ctx);
}

extern "C" esmc_status_t esmc_kv_swap_restore(
    esmc_kv_swap_t* swap, uint32_t page_id, void* dst_data) {
    if (!swap || !dst_data) return ESMC_ERR_INVALID_ARG;
    SlotMeta meta{};
    bool from_staged = false;
    std::vector<uint8_t> tmp;
    {
        std::lock_guard<std::mutex> lk(swap->mu);
        auto it = swap->table.find(page_id);
        if (it == swap->table.end() || !it->second.occupied) return ESMC_ERR_NOT_FOUND;
        meta = it->second;
        auto sit = swap->staged.find(page_id);
        if (sit != swap->staged.end()) {
            tmp = std::move(sit->second);
            swap->staged.erase(sit);
            from_staged = true;
        }
    }
    if (!from_staged) {
        tmp.resize(swap->page_bytes);
        const off_t off = off_t(meta.slot) * off_t(swap->page_bytes);
        if (!pread_all(swap->fd, tmp.data(), swap->page_bytes, off)) return ESMC_ERR_NUMERICAL;
        std::lock_guard<std::mutex> lk(swap->mu);
        swap->stats.bytes_read += swap->page_bytes;
    }

    uint8_t got_digest[32]{};
    const esmc_status_t hrc = esmc_sha256(tmp.data(), swap->page_bytes, got_digest);
    if (hrc != ESMC_OK) return hrc;
    if (!ct_eq32(got_digest, meta.sha256)) {
        std::lock_guard<std::mutex> lk(swap->mu);
        swap->stats.corruption_detected += 1u;
        return ESMC_ERR_CORRUPT;
    }

    std::memcpy(dst_data, tmp.data(), swap->page_bytes);
    {
        std::lock_guard<std::mutex> lk(swap->mu);
        if (from_staged) swap->stats.prefetch_hits += 1u;
        swap->stats.pages_restored += 1u;
        swap->table.erase(page_id);
        swap->free_slots.push_back(meta.slot);
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_kv_swap_file_offset(
    const esmc_kv_swap_t* swap, uint32_t page_id, uint64_t* out_offset) {
    if (!swap || !out_offset) return ESMC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(swap->mu);
    auto it = swap->table.find(page_id);
    if (it == swap->table.end() || !it->second.occupied) return ESMC_ERR_NOT_FOUND;
    *out_offset = uint64_t(it->second.slot) * uint64_t(swap->page_bytes);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_kv_swap_get_stats(
    const esmc_kv_swap_t* swap, esmc_kv_swap_stats_t* out_stats) {
    if (!swap || !out_stats) return ESMC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(swap->mu);
    *out_stats = swap->stats;
    return ESMC_OK;
}
