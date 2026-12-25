#ifndef EXACT_SMC_SCHEDULER_TYPES_HPP
#define EXACT_SMC_SCHEDULER_TYPES_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace esmc_sched_internal {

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

inline uint64_t chain_page_hash(uint64_t prev, const uint32_t* toks, uint32_t n) {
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

#endif
