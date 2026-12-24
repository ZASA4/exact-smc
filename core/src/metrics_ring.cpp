#include "exact_smc_metrics.h"

#include <algorithm>
#include <atomic>
#include <vector>

namespace {

struct StageRing {
    std::atomic<uint64_t> cursor{0};
    std::atomic<uint64_t> slots[ESMC_METRICS_RING_CAP]{};
};

struct GlobalMetrics {
    StageRing stages[ESMC_STAGE_COUNT];
    std::atomic<uint64_t> counters[ESMC_CTR_COUNT]{};
};

GlobalMetrics& g_metrics() {
    static GlobalMetrics m;
    return m;
}

double percentile_sorted(const std::vector<uint64_t>& vals, double q) {
    if (vals.empty()) return 0.0;
    const size_t idx = static_cast<size_t>(q * double(vals.size() - 1u));
    return double(vals[std::min(idx, vals.size() - 1u)]) / 1000.0;
}

}

extern "C" void esmc_metrics_record_ns(esmc_stage_t stage, uint64_t latency_ns) {
    if (static_cast<unsigned>(stage) >= ESMC_STAGE_COUNT) return;
    StageRing& ring = g_metrics().stages[stage];
    const uint64_t pos = ring.cursor.fetch_add(1u, std::memory_order_relaxed);
    ring.slots[pos & (ESMC_METRICS_RING_CAP - 1u)].store(latency_ns, std::memory_order_relaxed);
}

extern "C" void esmc_metrics_inc_counter(esmc_counter_t counter, uint64_t delta) {
    if (static_cast<unsigned>(counter) >= ESMC_CTR_COUNT) return;
    g_metrics().counters[counter].fetch_add(delta, std::memory_order_relaxed);
}

extern "C" esmc_status_t esmc_metrics_stage_percentiles(
    esmc_stage_t stage, esmc_stage_stats_t* out_stats) {
    if (static_cast<unsigned>(stage) >= ESMC_STAGE_COUNT || !out_stats) {
        return ESMC_ERR_INVALID_ARG;
    }
    const StageRing& ring = g_metrics().stages[stage];
    const uint64_t total = ring.cursor.load(std::memory_order_relaxed);
    const size_t n = static_cast<size_t>(std::min<uint64_t>(total, ESMC_METRICS_RING_CAP));
    std::vector<uint64_t> snap(n);
    for (size_t i = 0; i < n; ++i) {
        snap[i] = ring.slots[i].load(std::memory_order_relaxed);
    }
    std::sort(snap.begin(), snap.end());
    out_stats->sample_count = total;
    out_stats->p50_us = percentile_sorted(snap, 0.50);
    out_stats->p95_us = percentile_sorted(snap, 0.95);
    out_stats->p99_us = percentile_sorted(snap, 0.99);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_metrics_get_counters(esmc_metrics_counters_t* out_counters) {
    if (!out_counters) return ESMC_ERR_INVALID_ARG;
    auto& c = g_metrics().counters;
    out_counters->tokens_generated = c[ESMC_CTR_TOKENS_GENERATED].load(std::memory_order_relaxed);
    out_counters->prefix_pages_reused = c[ESMC_CTR_PREFIX_PAGES_REUSED].load(std::memory_order_relaxed);
    out_counters->particles_spawned = c[ESMC_CTR_PARTICLES_SPAWNED].load(std::memory_order_relaxed);
    out_counters->particles_pruned = c[ESMC_CTR_PARTICLES_PRUNED].load(std::memory_order_relaxed);
    out_counters->pcec_verifications = c[ESMC_CTR_PCEC_VERIFICATIONS].load(std::memory_order_relaxed);
    return ESMC_OK;
}

extern "C" void esmc_metrics_reset(void) {
    GlobalMetrics& m = g_metrics();
    for (int s = 0; s < ESMC_STAGE_COUNT; ++s) {
        m.stages[s].cursor.store(0u, std::memory_order_relaxed);
        for (uint32_t i = 0; i < ESMC_METRICS_RING_CAP; ++i) {
            m.stages[s].slots[i].store(0u, std::memory_order_relaxed);
        }
    }
    for (int k = 0; k < ESMC_CTR_COUNT; ++k) {
        m.counters[k].store(0u, std::memory_order_relaxed);
    }
}
