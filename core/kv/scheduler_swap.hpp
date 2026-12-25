#ifndef EXACT_SMC_SCHEDULER_SWAP_HPP
#define EXACT_SMC_SCHEDULER_SWAP_HPP

#include "exact_smc_kv_swap.h"
#include "exact_smc_scheduler.h"

#include <cstring>
#include <unordered_map>
#include <vector>

namespace esmc_sched_swap {

struct SwapState {
    esmc_kv_swap_t* tier = nullptr;
    size_t page_bytes = 0;
    uint32_t next_swap_id = 1u;
    std::unordered_map<uint64_t, std::vector<std::pair<size_t, uint32_t>>> saved;
    std::unordered_map<uint32_t, std::vector<uint8_t>> expected_crc;
    esmc_scheduler_swap_stats_t stats{};
};

inline void fill_page_bytes(uint64_t req_id, size_t page_idx, const uint32_t* toks, size_t n,
                            size_t page_bytes, std::vector<uint8_t>& buf) {
    if (page_bytes == 0u) { buf.clear(); return; }
    buf.assign(page_bytes, 0u);
    const size_t hdr = std::min(page_bytes, sizeof(uint64_t));
    std::memcpy(buf.data(), &req_id, hdr);
    if (page_bytes > 8u) {
        const uint64_t p = uint64_t(page_idx);
        const size_t ph = std::min(page_bytes - 8u, sizeof(uint64_t));
        std::memcpy(buf.data() + 8u, &p, ph);
    }
    if (page_bytes > 16u && toks && n > 0) {
        const size_t nb = std::min(page_bytes - 16u, n * sizeof(uint32_t));
        std::memcpy(buf.data() + 16u, toks, nb);
    }
}

inline void offload_unshared(
    SwapState& st, uint64_t req_id, const std::vector<uint32_t>& tokens,
    const std::vector<uint32_t>& page_ids, const std::vector<uint32_t>& refs, uint32_t page_size) {
    if (!st.tier || st.page_bytes == 0) return;
    std::vector<uint8_t> buf;
    auto& entries = st.saved[req_id];
    for (size_t i = 0; i < page_ids.size(); ++i) {
        if (refs[page_ids[i]] != 1u) continue;
        const size_t off = i * page_size;
        const size_t n = (off < tokens.size()) ? std::min<size_t>(page_size, tokens.size() - off) : 0u;
        const uint32_t sid = st.next_swap_id++;
        fill_page_bytes(req_id, i, n ? (tokens.data() + off) : nullptr, n, st.page_bytes, buf);
        if (esmc_kv_swap_evict(st.tier, sid, buf.data()) == ESMC_OK) {
            entries.emplace_back(i, sid);
            st.expected_crc[sid] = buf;
            ++st.stats.pages_swapped_out;
        }
    }
}

inline esmc_status_t restore_saved(
    SwapState& st, uint64_t req_id, uint32_t page_size) {
    if (!st.tier || st.page_bytes == 0) return ESMC_OK;
    auto it = st.saved.find(req_id);
    if (it == st.saved.end()) return ESMC_OK;
    const auto entries = std::move(it->second);
    st.saved.erase(it);
    if (entries.empty()) return ESMC_OK;
    std::vector<uint32_t> sids;
    sids.reserve(entries.size());
    for (const auto& e : entries) sids.push_back(e.second);
    esmc_kv_swap_prefetch_async(st.tier, sids.data(), sids.size());
    std::vector<uint8_t> dst(st.page_bytes);
    for (const auto& e : entries) {
        const esmc_status_t rc = esmc_kv_swap_restore(st.tier, e.second, dst.data());
        auto eit = st.expected_crc.find(e.second);
        if (rc != ESMC_OK) {
            if (rc == ESMC_ERR_CORRUPT) ++st.stats.corrupt_pages_detected;
            if (eit != st.expected_crc.end()) st.expected_crc.erase(eit);
            return rc;
        }
        if (eit != st.expected_crc.end()) {
            if (std::memcmp(dst.data(), eit->second.data(), st.page_bytes) != 0) {
                ++st.stats.corrupt_pages_detected;
                st.expected_crc.erase(eit);
                return ESMC_ERR_CORRUPT;
            }
            st.expected_crc.erase(eit);
        }
        ++st.stats.pages_swapped_in;
        st.stats.recompute_tokens_avoided += page_size;
    }
    return ESMC_OK;
}

}

#endif
