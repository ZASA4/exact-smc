#include "exact_smc_scheduler.h"
#include "scheduler_swap.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

enum class ReqState : uint8_t { WAITING = 0, RUNNING = 1, PREEMPTED = 2, COMPLETED = 3 };

struct PhysPage {
    uint32_t ref_count = 0;
    uint64_t hash = 0;
    bool in_prefix_map = false;
};

struct Request {
    uint64_t id = 0;
    std::vector<uint32_t> tokens;
    size_t prompt_len = 0;
    uint32_t decoded = 0;
    uint32_t max_new = 0;
    int32_t priority = 0;
    uint32_t wait_steps = 0;
    uint64_t submit_seq = 0;
    ReqState state = ReqState::WAITING;
    std::vector<uint32_t> page_ids;
};

uint64_t chain_page_hash(uint64_t prev, const uint32_t* toks, uint32_t n) {
    uint64_t h = prev ^ 14695981039346656037ULL;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t x = toks[i];
        for (int b = 0; b < 4; ++b) {
            h ^= (x & 0xFFu);
            h *= 1099511628211ULL;
            x >>= 8;
        }
    }
    return h;
}

}

struct esmc_scheduler_t {
    mutable std::mutex mu;
    esmc_scheduler_cfg_t cfg{};
    std::vector<PhysPage> pages;
    std::vector<uint32_t> free_pages;
    std::unordered_map<uint64_t, uint32_t> prefix_map;
    std::vector<Request> reqs;
    uint64_t next_seq = 0;
    uint64_t prefix_reused = 0;
    uint64_t prefix_total = 0;
    uint64_t total_alloc = 0;
    uint64_t preemptions = 0;
    uint64_t completed = 0;
    uint64_t active_pages = 0;
    esmc_sched_swap::SwapState swap;

    uint32_t alloc_page(uint64_t hash, bool cacheable) {
        if (free_pages.empty()) return UINT32_MAX;
        const uint32_t pid = free_pages.back(); free_pages.pop_back();
        pages[pid] = PhysPage{1u, hash, cacheable};
        if (cacheable) prefix_map[hash] = pid;
        ++active_pages; ++total_alloc;
        return pid;
    }
    void release_page(uint32_t pid) {
        PhysPage& p = pages[pid];
        if (p.ref_count == 0) return;
        if (--p.ref_count == 0) {
            if (p.in_prefix_map) {
                auto it = prefix_map.find(p.hash);
                if (it != prefix_map.end() && it->second == pid) prefix_map.erase(it);
                p.in_prefix_map = false;
            }
            free_pages.push_back(pid); --active_pages;
        }
    }
    void release_req_pages(Request& r) { for (uint32_t pid : r.page_ids) release_page(pid); r.page_ids.clear(); }

    size_t count_unique_needed(const Request& r) const {
        const size_t total_toks = r.tokens.size();
        const size_t n_pages = (total_toks + cfg.page_size - 1u) / cfg.page_size;
        uint64_t h = 0;
        size_t need = 0;
        for (size_t p = 0; p < n_pages; ++p) {
            const size_t off = p * cfg.page_size;
            const bool full = (off + cfg.page_size <= total_toks);
            if (full) {
                h = chain_page_hash(h, r.tokens.data() + off, cfg.page_size);
                if (prefix_map.find(h) != prefix_map.end()) continue;
            }
            ++need;
        }
        return need;
    }

    bool admit_req(Request& r) {
        if (r.state == ReqState::PREEMPTED && swap.tier != nullptr) {
            const esmc_status_t src = esmc_sched_swap::restore_saved(swap, r.id, cfg.page_size);
            if (src != ESMC_OK) return false;
        }
        const size_t need = count_unique_needed(r);
        if (need > free_pages.size()) return false;
        const size_t total_toks = r.tokens.size();
        const size_t n_pages = (total_toks + cfg.page_size - 1u) / cfg.page_size;
        uint64_t h = 0;
        const bool first_admit = (r.state == ReqState::WAITING);
        for (size_t p = 0; p < n_pages; ++p) {
            const size_t off = p * cfg.page_size;
            const bool full = (off + cfg.page_size <= total_toks);
            if (full) {
                h = chain_page_hash(h, r.tokens.data() + off, cfg.page_size);
                if (first_admit) ++prefix_total;
                auto it = prefix_map.find(h);
                if (it != prefix_map.end()) {
                    const uint32_t pid = it->second;
                    ++pages[pid].ref_count;
                    r.page_ids.push_back(pid);
                    if (first_admit) ++prefix_reused;
                    continue;
                }
            }
            const uint32_t pid = alloc_page(h, full);
            if (pid == UINT32_MAX) {
                release_req_pages(r);
                return false;
            }
            r.page_ids.push_back(pid);
        }
        r.state = ReqState::RUNNING;
        r.wait_steps = 0;
        return true;
    }

    bool try_preempt_victim(size_t protect_idx) {
        size_t victim = reqs.size();
        for (size_t i = 0; i < reqs.size(); ++i) {
            if (i == protect_idx || reqs[i].state != ReqState::RUNNING) continue;
            if (victim == reqs.size() ||
                reqs[i].priority < reqs[victim].priority ||
                (reqs[i].priority == reqs[victim].priority && reqs[i].submit_seq > reqs[victim].submit_seq)) {
                victim = i;
            }
        }
        if (victim == reqs.size()) return false;
        if (swap.tier != nullptr) {
            std::vector<uint32_t> refs(pages.size(), 0u);
            for (size_t i = 0; i < pages.size(); ++i) refs[i] = pages[i].ref_count;
            esmc_sched_swap::offload_unshared(
                swap, reqs[victim].id, reqs[victim].tokens, reqs[victim].page_ids, refs, cfg.page_size);
        }
        release_req_pages(reqs[victim]);
        reqs[victim].state = ReqState::PREEMPTED;
        ++preemptions;
        return true;
    }
};

extern "C" esmc_status_t esmc_scheduler_create(
    const esmc_scheduler_cfg_t* cfg, esmc_scheduler_t** out_sched) {
    if (!cfg || !out_sched || cfg->max_kv_pages == 0 || cfg->page_size == 0 || cfg->max_batch_size == 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    auto* s = new esmc_scheduler_t();
    s->cfg = *cfg;
    s->pages.resize(cfg->max_kv_pages);
    s->free_pages.reserve(cfg->max_kv_pages);
    for (uint32_t i = cfg->max_kv_pages; i > 0; --i) s->free_pages.push_back(i - 1u);
    *out_sched = s;
    return ESMC_OK;
}

extern "C" void esmc_scheduler_destroy(esmc_scheduler_t* s) { delete s; }

extern "C" esmc_status_t esmc_scheduler_submit(
    esmc_scheduler_t* s, uint64_t req_id, const uint32_t* prompt_tokens,
    size_t prompt_len, uint32_t max_new_tokens, int32_t priority) {
    if (!s || (prompt_len > 0 && !prompt_tokens) || max_new_tokens == 0) return ESMC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(s->mu);
    const size_t total_pages = (prompt_len + max_new_tokens + s->cfg.page_size - 1u) / s->cfg.page_size;
    if (total_pages > s->cfg.max_kv_pages) return ESMC_ERR_CAPACITY;
    Request r;
    r.id = req_id;
    if (prompt_len > 0) r.tokens.assign(prompt_tokens, prompt_tokens + prompt_len);
    r.prompt_len = prompt_len;
    r.max_new = max_new_tokens;
    r.priority = priority;
    r.submit_seq = s->next_seq++;
    s->reqs.push_back(std::move(r));
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_scheduler_step(
    esmc_scheduler_t* s, uint64_t* out_stepped_ids, size_t max_out, size_t* out_count) {
    if (!s || !out_count) return ESMC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(s->mu);
    size_t running = 0;
    for (auto& r : s->reqs) {
        if (r.state == ReqState::RUNNING) ++running;
        else if (r.state == ReqState::WAITING || r.state == ReqState::PREEMPTED) ++r.wait_steps;
    }

    // Admit waiting/preempted requests with aging to prevent starvation.
    while (running < s->cfg.max_batch_size) {
        size_t best = s->reqs.size();
        int64_t best_score = std::numeric_limits<int64_t>::min();
        for (size_t i = 0; i < s->reqs.size(); ++i) {
            const auto& r = s->reqs[i];
            if (r.state != ReqState::WAITING && r.state != ReqState::PREEMPTED) continue;
            const int64_t sla_boost = (r.max_new <= 8u) ? 4 : 0;
            const int64_t score = int64_t(r.priority) + sla_boost + int64_t(r.wait_steps / 2u) +
                                  (r.state == ReqState::PREEMPTED ? 10 : 0);
            if (score > best_score) { best_score = score; best = i; }
        }
        if (best == s->reqs.size()) break;
        if (!s->admit_req(s->reqs[best])) break;
        ++running;
    }

    size_t emitted = 0;
    for (size_t i = 0; i < s->reqs.size(); ++i) {
        Request& r = s->reqs[i];
        if (r.state != ReqState::RUNNING) continue;
        const size_t new_len = r.tokens.size() + 1u;
        const size_t need_pages = (new_len + s->cfg.page_size - 1u) / s->cfg.page_size;
        while (r.page_ids.size() < need_pages) {
            if (s->free_pages.empty() && !s->try_preempt_victim(i)) break;
            const uint32_t pid = s->alloc_page(0u, false);
            if (pid == UINT32_MAX) break;
            r.page_ids.push_back(pid);
        }
        if (r.state != ReqState::RUNNING || r.page_ids.size() < need_pages) continue;
        r.tokens.push_back(static_cast<uint32_t>((r.id * 31u + r.decoded) & 0xFFFFu));
        ++r.decoded;
        if (out_stepped_ids && emitted < max_out) out_stepped_ids[emitted] = r.id;
        ++emitted;
        if (r.decoded >= r.max_new) {
            s->release_req_pages(r);
            r.state = ReqState::COMPLETED;
            ++s->completed;
        }
    }
    *out_count = emitted;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_scheduler_metrics(
    const esmc_scheduler_t* s, esmc_scheduler_metrics_t* out_m) {
    if (!s || !out_m) return ESMC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(s->mu);
    esmc_scheduler_metrics_t m{};
    m.active_pages = s->active_pages;
    m.prefix_pages_reused = s->prefix_reused;
    m.prefix_pages_total = s->prefix_total;
    m.total_pages_allocated = s->total_alloc;
    m.preemptions = s->preemptions;
    m.completed_requests = s->completed;
    for (const auto& r : s->reqs) {
        if (r.state == ReqState::WAITING) ++m.waiting_requests;
        else if (r.state == ReqState::RUNNING) ++m.running_requests;
        else if (r.state == ReqState::PREEMPTED) ++m.preempted_requests;
    }
    m.prefix_reuse_pct = s->prefix_total > 0
        ? (100.0 * double(s->prefix_reused) / double(s->prefix_total))
        : 0.0;
    *out_m = m;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_scheduler_attach_swap(
    esmc_scheduler_t* s, esmc_kv_swap_t* swap, size_t page_bytes) {
    if (!s || (swap && page_bytes == 0)) return ESMC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(s->mu);
    s->swap.tier = swap;
    s->swap.page_bytes = page_bytes;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_scheduler_swap_stats(
    const esmc_scheduler_t* s, esmc_scheduler_swap_stats_t* out_stats) {
    if (!s || !out_stats) return ESMC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(s->mu);
    *out_stats = s->swap.stats;
    return ESMC_OK;
}
