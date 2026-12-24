#include "exact_smc_metrics.h"

#include <cstdio>
#include <thread>
#include <vector>

int test_metrics() {
    esmc_metrics_reset();
    constexpr int kProducers = 8;
    constexpr int kPerThread = 512;
    std::vector<std::thread> threads;
    threads.reserve(kProducers);
    for (int t = 0; t < kProducers; ++t) {
        threads.emplace_back([t]() {
            for (int i = 0; i < kPerThread; ++i) {
                const uint64_t ns = uint64_t(1000u + ((t * 131u + i * 17u) % 50000u));
                esmc_metrics_record_ns(ESMC_STAGE_DECODE, ns);
                esmc_metrics_record_ns(ESMC_STAGE_MASK, ns / 2u);
                esmc_metrics_inc_counter(ESMC_CTR_TOKENS_GENERATED, 1u);
                esmc_metrics_inc_counter(ESMC_CTR_PCEC_VERIFICATIONS, 1u);
            }
        });
    }
    for (auto& th : threads) th.join();

    esmc_stage_stats_t ds{};
    if (esmc_metrics_stage_percentiles(ESMC_STAGE_DECODE, &ds) != ESMC_OK) return 1;
    if (ds.sample_count != uint64_t(kProducers * kPerThread)) return 2;
    if (!(ds.p50_us <= ds.p95_us && ds.p95_us <= ds.p99_us && ds.p99_us > 0.0)) return 3;

    esmc_metrics_counters_t cs{};
    if (esmc_metrics_get_counters(&cs) != ESMC_OK) return 4;
    if (cs.tokens_generated != uint64_t(kProducers * kPerThread)) return 5;
    if (cs.pcec_verifications != uint64_t(kProducers * kPerThread)) return 6;

    std::printf("  MetricsRing(8-prod wraparound): n=%llu p50=%.2fus p95=%.2fus p99=%.2fus\n",
                static_cast<unsigned long long>(ds.sample_count), ds.p50_us, ds.p95_us, ds.p99_us);
    return 0;
}
