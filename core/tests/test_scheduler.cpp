#include "exact_smc_scheduler.h"

#include <cstdio>
#include <thread>
#include <vector>

int test_scheduler() {
    // 32 concurrent clients sharing 96-token system prompt (6 full pages of 16) + 16-token user suffix (1 page).
    // Tight max_kv_pages=22 forces preemption and continuous batching while deduplicating shared prefixes.
    const esmc_scheduler_cfg_t cfg{22u, 16u, 12u};
    esmc_scheduler_t* sched = nullptr;
    if (esmc_scheduler_create(&cfg, &sched) != ESMC_OK) return 1;

    std::vector<uint32_t> sys_prompt(96);
    for (uint32_t i = 0; i < 96u; ++i) sys_prompt[i] = 1000u + i;

    for (uint32_t c = 0; c < 32u; ++c) {
        std::vector<uint32_t> p = sys_prompt;
        for (uint32_t j = 0; j < 16u; ++j) p.push_back(5000u + c * 32u + j);
        const int32_t prio = int32_t(c & 3u);
        if (esmc_scheduler_submit(sched, uint64_t(c + 1u), p.data(), p.size(), 24u, prio) != ESMC_OK) {
            esmc_scheduler_destroy(sched); return 2;
        }
    }

    uint64_t stepped[32]{};
    size_t count = 0;
    esmc_scheduler_metrics_t m{};
    uint32_t ticks = 0;
    while (ticks < 2000u) {
        if (esmc_scheduler_step(sched, stepped, 32, &count) != ESMC_OK) {
            esmc_scheduler_destroy(sched); return 3;
        }
        esmc_scheduler_metrics(sched, &m);
        if (m.active_pages > cfg.max_kv_pages) {
            std::fprintf(stderr, "FAIL: active_pages=%llu > max=%u\n",
                         static_cast<unsigned long long>(m.active_pages), cfg.max_kv_pages);
            esmc_scheduler_destroy(sched); return 4;
        }
        if (m.completed_requests == 32u) break;
        ++ticks;
    }

    esmc_scheduler_destroy(sched);
    if (m.completed_requests != 32u || m.active_pages != 0u || m.prefix_reuse_pct < 80.0) {
        std::fprintf(stderr, "FAIL: sched completed=%llu/32 active=%llu reuse=%.2f%% preempt=%llu\n",
                     static_cast<unsigned long long>(m.completed_requests),
                     static_cast<unsigned long long>(m.active_pages),
                     m.prefix_reuse_pct,
                     static_cast<unsigned long long>(m.preemptions));
        return 5;
    }

    // Multi-threaded thread-safety smoke test under TSan.
    esmc_scheduler_t* ms = nullptr;
    if (esmc_scheduler_create(&cfg, &ms) != ESMC_OK) return 6;
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([ms, t, &sys_prompt]() {
            for (int k = 0; k < 4; ++k) {
                esmc_scheduler_submit(ms, uint64_t(t * 10 + k + 1), sys_prompt.data(), 64u, 8u, t);
            }
            uint64_t ids[16]{}; size_t cnt = 0;
            for (int s = 0; s < 16; ++s) esmc_scheduler_step(ms, ids, 16, &cnt);
        });
    }
    for (auto& th : threads) th.join();
    esmc_scheduler_metrics_t ms_m{};
    esmc_scheduler_metrics(ms, &ms_m);
    esmc_scheduler_destroy(ms);
    if (ms_m.active_pages > cfg.max_kv_pages) return 7;

    std::printf("  Scheduler32: completed=32/32 ticks=%u prefix_reuse=%.2f%% preempts=%llu leaks=0\n",
                ticks, m.prefix_reuse_pct, static_cast<unsigned long long>(m.preemptions));
    return 0;
}
