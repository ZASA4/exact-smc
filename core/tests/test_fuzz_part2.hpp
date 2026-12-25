#ifndef EXACT_SMC_TEST_FUZZ_PART2_HPP
#define EXACT_SMC_TEST_FUZZ_PART2_HPP

#include "exact_smc_adaptive.h"
#include "exact_smc_gguf.h"
#include "exact_smc_kv_swap.h"
#include "exact_smc_metrics.h"
#include "exact_smc_prefill.h"
#include "exact_smc_ternary.h"
#include "exact_smc_tree_spec.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fuzz_p8 {

inline uint64_t xorshift(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

inline int fuzz_ternary_2000(uint64_t& rng) {
    constexpr size_t kRows = 2, kCols = 256;
    int8_t trits[256], out[256];
    float x[kCols], yr[kRows], yl[kRows];
    esmc_block_tq1_0_t w1[kRows]{};
    esmc_block_tq2_0_t w2[kRows]{};
    for (int i = 0; i < 2000; ++i) {
        const uint16_t d = esmc_fp32_to_fp16(0.0078125f + 0.00390625f * float(xorshift(rng) % 8u));
        for (size_t c = 0; c < kCols; ++c) x[c] = float(int(xorshift(rng) % 19u) - 9) * 0.05f;
        for (size_t r = 0; r < kRows; ++r) {
            for (int k = 0; k < 256; ++k) trits[k] = int8_t(int(xorshift(rng) % 3u) - 1);
            if ((i & 1) == 0) {
                esmc_pack_tq1_0(trits, d, &w1[r]);
                esmc_unpack_tq1_0(&w1[r], out);
            } else {
                esmc_pack_tq2_0(trits, d, &w2[r]);
                esmc_unpack_tq2_0(&w2[r], out);
            }
            if (std::memcmp(trits, out, 256) != 0) return -1;
        }
        if ((i & 1) == 0) {
            esmc_gemv_tq1_0_scalar(w1, x, yr, kRows, kCols);
            esmc_gemv_tq1_0_lut_mt(w1, x, yl, kRows, kCols);
        } else {
            esmc_gemv_tq2_0_scalar(w2, x, yr, kRows, kCols);
            esmc_gemv_tq2_0_lut_mt(w2, x, yl, kRows, kCols);
        }
        for (size_t r = 0; r < kRows; ++r) {
            if (!std::isfinite(yl[r]) || std::fabs(double(yr[r] - yl[r])) > 2e-4) return -1;
        }
    }
    return 2000;
}

inline int fuzz_prefill_2500(uint64_t& rng) {
    esmc_prefill_cfg_t cfg{32u, 32u, 32u, 2u, 2u, 16u, 1e-5f, 10000.0f, 8u};
    float r1[32], r2[32];
    for (int d = 0; d < 32; ++d) { r1[d] = 1.0f; r2[d] = 1.0f; }
    std::vector<uint8_t> w(32u * 34u, 0u);
    const uint16_t d16 = esmc_fp32_to_fp16(0.015625f);
    for (size_t r = 0; r < 32u; ++r) {
        uint8_t* p = w.data() + r * 34u;
        std::memcpy(p, &d16, 2);
        for (size_t j = 0; j < 32u; ++j) p[2 + j] = uint8_t(int8_t(int((r + j) % 9u) - 4));
    }
    esmc_prefill_layer_t layer{r1, r2, w.data(), w.data(), w.data(), w.data(), w.data(), w.data(), w.data()};
    esmc_kv_pool_t* pool = nullptr;
    if (esmc_kv_pool_create(32u, 8u, 16u, &pool) != ESMC_OK) return -1;
    std::vector<float> px(8u * 32u), ox(8u * 32u);
    for (int i = 0; i < 2500; ++i) {
        const uint32_t plen = 1u + uint32_t(xorshift(rng) % 8u);
        for (size_t k = 0; k < size_t(plen) * 32u; ++k) px[k] = float(int(xorshift(rng) % 15u) - 7) * 0.05f;
        uint32_t sid = 0;
        if (esmc_kv_create_sequence(pool, &sid) != ESMC_OK) { esmc_kv_pool_destroy(pool); return -1; }
        const esmc_status_t rc = esmc_chunked_prefill_layer(&cfg, &layer, pool, sid, px.data(), plen, 4u, ox.data());
        esmc_kv_release_sequence(pool, sid);
        if (rc != ESMC_OK) { esmc_kv_pool_destroy(pool); return -1; }
        for (size_t k = 0; k < size_t(plen) * 32u; ++k) {
            if (!std::isfinite(ox[k])) { esmc_kv_pool_destroy(pool); return -1; }
        }
    }
    esmc_kv_stats_t st{};
    esmc_kv_get_stats(pool, &st);
    esmc_kv_pool_destroy(pool);
    return (st.active_pages == 0u) ? 2500 : -1;
}

inline int fuzz_kv_swap_2000(uint64_t& rng) {
    char tmpl[] = "/tmp/esmc_fuzz_swap_XXXXXX";
    const int tfd = ::mkstemp(tmpl);
    if (tfd < 0) return -1;
    ::close(tfd);
    constexpr size_t kPB = 256u;
    esmc_kv_swap_t* swap = nullptr;
    if (esmc_kv_swap_create(tmpl, kPB, 8u, &swap) != ESMC_OK) { ::unlink(tmpl); return -1; }
    uint8_t src[kPB], dst[kPB];
    const int rwfd = ::open(tmpl, O_RDWR);
    if (rwfd < 0) { esmc_kv_swap_destroy(swap); return -1; }

    for (int i = 0; i < 2000; ++i) {
        for (size_t b = 0; b < kPB; ++b) src[b] = uint8_t(xorshift(rng) & 0xFFu);
        const uint32_t pid = uint32_t(i & 7);
        if (esmc_kv_swap_evict(swap, pid, src) != ESMC_OK) { ::close(rwfd); esmc_kv_swap_destroy(swap); return -1; }
        if ((i % 3) == 0) {
            uint64_t off = 0;
            if (esmc_kv_swap_file_offset(swap, pid, &off) != ESMC_OK) { ::close(rwfd); esmc_kv_swap_destroy(swap); return -1; }
            const off_t pos = off_t(off + (xorshift(rng) % kPB));
            uint8_t bv = 0;
            if (::pread(rwfd, &bv, 1, pos) != 1) { ::close(rwfd); esmc_kv_swap_destroy(swap); return -1; }
            bv ^= uint8_t(1u << (xorshift(rng) & 7u));
            if (::pwrite(rwfd, &bv, 1, pos) != 1) { ::close(rwfd); esmc_kv_swap_destroy(swap); return -1; }
            if (esmc_kv_swap_restore(swap, pid, dst) != ESMC_ERR_CORRUPT) { ::close(rwfd); esmc_kv_swap_destroy(swap); return -1; }
            // Re-evict clean copy so slot can be reused cleanly.
            if (esmc_kv_swap_evict(swap, pid, src) != ESMC_OK) { ::close(rwfd); esmc_kv_swap_destroy(swap); return -1; }
            if (esmc_kv_swap_restore(swap, pid, dst) != ESMC_OK) { ::close(rwfd); esmc_kv_swap_destroy(swap); return -1; }
        } else {
            if (esmc_kv_swap_restore(swap, pid, dst) != ESMC_OK) { ::close(rwfd); esmc_kv_swap_destroy(swap); return -1; }
            if (std::memcmp(src, dst, kPB) != 0) { ::close(rwfd); esmc_kv_swap_destroy(swap); return -1; }
        }
    }
    ::close(rwfd);
    esmc_kv_swap_destroy(swap);
    return 2000;
}

inline int fuzz_adaptive_and_tree_4000(uint64_t& rng) {
    const esmc_adaptive_cfg_t cfg{2u, 32u, 0.55, 0.50, 0.85, 0.85};
    for (int i = 0; i < 2000; ++i) {
        esmc_adaptive_smc_t* smc = nullptr;
        if (esmc_adaptive_create(&cfg, 4u, xorshift(rng), &smc) != ESMC_OK) return -1;
        double lw[32]{};
        uint32_t st[32]{};
        for (uint32_t k = 0; k < 4u; ++k) lw[k] = -std::log(4.0);
        const double lz = (i % 3 == 0) ? std::log(0.25) : 0.0;
        esmc_adaptive_stats_t out{};
        if (esmc_adaptive_update_and_scale(smc, lz, lw, st, nullptr, nullptr, &out) != ESMC_OK) {
            esmc_adaptive_destroy(smc); return -1;
        }
        double ws = 0.0;
        for (uint32_t k = 0; k < out.n_active; ++k) ws += std::exp(lw[k]);
        esmc_adaptive_destroy(smc);
        if (!std::isfinite(ws) || std::fabs(ws - 1.0) > 1e-10) return -1;
    }

    const float q_base[4] = {0.55f, 0.28f, 0.17f, 0.0f};
    esmc_spec_tree_t tree{};
    float dq[ESMC_TREE_MAX_NODES]{};
    if (esmc_tree_build_adaptive_draft(0u, 4u, q_base, 6u, 32u, 3u, &tree, dq) != ESMC_OK) return -1;
    float lg[ESMC_TREE_MAX_NODES * 4]{};
    uint8_t vm[ESMC_TREE_MAX_NODES * 4]{};
    uint32_t em[ESMC_TREE_MAX_NODES]{};
    uint64_t srng = 0x51525354ULL;
    for (int i = 0; i < 2000; ++i) {
        for (uint32_t n = 0; n < tree.num_nodes; ++n) {
            for (int v = 0; v < 4; ++v) {
                lg[n * 4 + v] = float(int(xorshift(rng) % 20u) - 10) * 0.3f;
                vm[n * 4 + v] = (v == 3) ? 0u : uint8_t(xorshift(rng) & 1u);
            }
        }
        esmc_tree_spec_result_t r{};
        if (esmc_tree_spec_smc_step(&tree, 4u, dq, lg, vm, nullptr, 0.0, &srng, em, &r) != ESMC_OK) return -1;
        if (!std::isfinite(r.delta_log_weight)) return -1;
        for (uint32_t k = 0; k < r.emitted_count; ++k) if (em[k] == 3u) return -1;
    }
    return 4000;
}

inline int fuzz_metrics_wraparound_4000(uint64_t& rng) {
    esmc_metrics_reset();
    constexpr int kThreads = 4;
    constexpr int kPer = 1000;
    std::vector<std::thread> ts;
    ts.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        const uint64_t seed = rng ^ (uint64_t(t + 1) * 0x9E3779B97F4A7C15ULL);
        ts.emplace_back([seed]() {
            uint64_t s = seed;
            for (int i = 0; i < kPer; ++i) {
                const esmc_stage_t st = static_cast<esmc_stage_t>(i % ESMC_STAGE_COUNT);
                esmc_metrics_record_ns(st, 100u + (xorshift(s) % 100000u));
                esmc_metrics_inc_counter(ESMC_CTR_TOKENS_GENERATED, 1u);
            }
        });
    }
    for (auto& th : ts) th.join();
    esmc_metrics_counters_t cs{};
    if (esmc_metrics_get_counters(&cs) != ESMC_OK || cs.tokens_generated != 4000u) return -1;
    esmc_stage_stats_t ss{};
    if (esmc_metrics_stage_percentiles(ESMC_STAGE_PREFILL, &ss) != ESMC_OK) return -1;
    return (ss.p50_us <= ss.p95_us && ss.p95_us <= ss.p99_us) ? 4000 : -1;
}

}

#endif
