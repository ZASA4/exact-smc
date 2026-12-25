#ifndef EXACT_SMC_BENCH_PHASE8_HPP
#define EXACT_SMC_BENCH_PHASE8_HPP

#include "exact_smc_adaptive.h"
#include "exact_smc_ed25519.h"
#include "exact_smc_gguf.h"
#include "exact_smc_kv_swap.h"
#include "exact_smc_prefill.h"
#include "exact_smc_ternary.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

namespace bench {

struct Phase8Metrics {
    double tvd_adaptive_smc = 0.0;
    double adaptive_smc_compute_savings_pct = 0.0;
    double bitnet_tq1_0_cpu_lut_gbs = 0.0;
    double bitnet_tq2_0_cpu_lut_gbs = 0.0;
    double bitnet_tq2_0_metal_gbs = 0.0;
    double bitnet_tq1_0_compression_vs_fp32 = 0.0;
    double chunked_prefill_max_abs_err = 0.0;
    double kv_swap_verify_us = 0.0;
    double kv_swap_corruption_detection_rate = 0.0;
    double ed25519_batch16_per_sig_us = 0.0;
};

inline Phase8Metrics measure_phase8() {
    Phase8Metrics m{};

    // 1. Adaptive-N ExactSMC (2048 mixed-difficulty trials).
    uint32_t viol = 0;
    esmc_adaptive_eval_mixed_chain(0x20261224ULL, 2048u, &m.tvd_adaptive_smc, &m.adaptive_smc_compute_savings_pct, &viol);

    // 2. BitNet 1.58-bit Ternary (TQ1_0 / TQ2_0) CPU LUT + Metal bandwidth + compression.
    constexpr size_t kRows = 1024u, kCols = 2048u, kBlks = kCols / 256u;
    std::vector<esmc_block_tq1_0_t> w1(kRows * kBlks);
    std::vector<esmc_block_tq2_0_t> w2(kRows * kBlks);
    int8_t trits[256];
    const uint16_t d16 = esmc_fp32_to_fp16(0.015625f);
    for (size_t r = 0; r < kRows; ++r) {
        for (size_t b = 0; b < kBlks; ++b) {
            for (int k = 0; k < 256; ++k) trits[k] = int8_t(int((r * 7u + b * 11u + size_t(k)) % 3u) - 1);
            esmc_pack_tq1_0(trits, d16, &w1[r * kBlks + b]);
            esmc_pack_tq2_0(trits, d16, &w2[r * kBlks + b]);
        }
    }
    std::vector<float> x(kCols, 0.1f), y(kRows, 0.0f);
    const double b1 = double(w1.size() * sizeof(esmc_block_tq1_0_t));
    const double b2 = double(w2.size() * sizeof(esmc_block_tq2_0_t));
    const auto t1a = std::chrono::steady_clock::now();
    for (int i = 0; i < 4; ++i) esmc_gemv_tq1_0_lut_mt(w1.data(), x.data(), y.data(), kRows, kCols);
    const double dt1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1a).count();
    m.bitnet_tq1_0_cpu_lut_gbs = (dt1 > 0.0) ? (b1 * 4.0 / dt1 / 1e9) : 0.0;
    const auto t2a = std::chrono::steady_clock::now();
    for (int i = 0; i < 4; ++i) esmc_gemv_tq2_0_lut_mt(w2.data(), x.data(), y.data(), kRows, kCols);
    const double dt2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2a).count();
    m.bitnet_tq2_0_cpu_lut_gbs = (dt2 > 0.0) ? (b2 * 4.0 / dt2 / 1e9) : 0.0;
    esmc_metal_bench_ternary(0, w2.data(), x.data(), y.data(), kRows, kCols, 4u, 16u, &m.bitnet_tq2_0_metal_gbs);
    m.bitnet_tq1_0_compression_vs_fp32 = double(256u * sizeof(float)) / double(sizeof(esmc_block_tq1_0_t));

    // 3. Chunked Prefill exact parity (cs=64 vs naive cs=1, len=128).
    esmc_prefill_cfg_t pcfg{64u, 32u, 128u, 4u, 2u, 16u, 1e-5f, 10000.0f, 64u};
    std::vector<float> r1(64, 1.0f), r2(64, 1.0f), px(128 * 64), o_ref(128 * 64), o_c(128 * 64);
    for (size_t i = 0; i < px.size(); ++i) px[i] = std::sin(float(i) * 0.03f) * 0.1f;
    auto mkq8 = [&](size_t rows, size_t cols) {
        std::vector<uint8_t> buf(rows * (cols / 32u) * 34u, 0u);
        for (size_t r = 0; r < rows; ++r) for (size_t b = 0; b < cols / 32u; ++b) {
            uint8_t* p = buf.data() + (r * (cols / 32u) + b) * 34u;
            std::memcpy(p, &d16, 2);
            for (size_t j = 0; j < 32u; ++j) p[2 + j] = uint8_t(int8_t(int((r + b + j) % 9u) - 4));
        }
        return buf;
    };
    auto wq = mkq8(64, 64), wk = mkq8(32, 64), wv = mkq8(32, 64), wo = mkq8(64, 64);
    auto wg = mkq8(128, 64), wu = mkq8(128, 64), wd = mkq8(64, 128);
    esmc_prefill_layer_t pl{r1.data(), r2.data(), wq.data(), wk.data(), wv.data(),
                            wo.data(), wg.data(), wu.data(), wd.data()};
    esmc_kv_pool_t* pr = nullptr; esmc_kv_pool_t* pc = nullptr;
    if (esmc_kv_pool_create(32u, 16u, 32u, &pr) == ESMC_OK && esmc_kv_pool_create(32u, 16u, 32u, &pc) == ESMC_OK) {
        uint32_t s1 = 0, s2 = 0;
        esmc_kv_create_sequence(pr, &s1); esmc_kv_create_sequence(pc, &s2);
        esmc_chunked_prefill_layer(&pcfg, &pl, pr, s1, px.data(), 128u, 1u, o_ref.data());
        esmc_chunked_prefill_layer(&pcfg, &pl, pc, s2, px.data(), 128u, 64u, o_c.data());
        double merr = 0.0;
        for (size_t i = 0; i < o_ref.size(); ++i) merr = std::max(merr, std::fabs(double(o_ref[i] - o_c[i])));
        m.chunked_prefill_max_abs_err = merr;
        esmc_kv_release_sequence(pr, s1); esmc_kv_release_sequence(pc, s2);
    }
    if (pr) esmc_kv_pool_destroy(pr);
    if (pc) esmc_kv_pool_destroy(pc);

    // 4. SHA-256 NVMe Cold-Page KV Swap verify latency & tamper detection rate.
    char tmpl[] = "/tmp/esmc_bench_swap_XXXXXX";
    const int tfd = ::mkstemp(tmpl);
    if (tfd >= 0) {
        ::close(tfd);
        esmc_kv_swap_t* sw = nullptr;
        if (esmc_kv_swap_create(tmpl, 4096u, 16u, &sw) == ESMC_OK) {
            std::vector<uint8_t> pg(4096u, 0x5Au), dst(4096u, 0u);
            double tot_us = 0.0;
            for (uint32_t i = 0; i < 16u; ++i) esmc_kv_swap_evict(sw, i, pg.data());
            const auto sv0 = std::chrono::steady_clock::now();
            for (uint32_t i = 0; i < 16u; ++i) esmc_kv_swap_restore(sw, i, dst.data());
            tot_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - sv0).count();
            m.kv_swap_verify_us = tot_us / 16.0;
            int det = 0;
            for (uint32_t i = 0; i < 16u; ++i) {
                esmc_kv_swap_evict(sw, 100u + i, pg.data());
                uint64_t off = 0; esmc_kv_swap_file_offset(sw, 100u + i, &off);
                const int rfd = ::open(tmpl, O_RDWR);
                if (rfd >= 0) {
                    uint8_t bv = 0;
                    if (::pread(rfd, &bv, 1, off_t(off + i)) == 1) {
                        bv ^= 1u;
                        if (::pwrite(rfd, &bv, 1, off_t(off + i)) != 1) { ::close(rfd); break; }
                    }
                    ::close(rfd);
                }
                if (esmc_kv_swap_restore(sw, 100u + i, dst.data()) == ESMC_ERR_CORRUPT) ++det;
            }
            m.kv_swap_corruption_detection_rate = double(det) / 16.0;
            esmc_kv_swap_destroy(sw);
        }
    }

    // 5. Ed25519 batch-16 per-signature verification latency.
    constexpr size_t kB = 16;
    uint8_t pks[kB][32], sks[kB][64], sigs[kB][64], msgs[kB][32];
    const uint8_t* mptrs[kB]; size_t mlens[kB];
    const uint8_t* pkptrs[kB]; const uint8_t* sigptrs[kB];
    for (size_t i = 0; i < kB; ++i) {
        uint8_t sd[32]; for (int j = 0; j < 32; ++j) { sd[j] = uint8_t(i * 17u + j); msgs[i][j] = uint8_t(i + j); }
        esmc_ed25519_keypair(sd, pks[i], sks[i]);
        esmc_ed25519_sign(msgs[i], 32, sks[i], sigs[i]);
        mptrs[i] = msgs[i]; mlens[i] = 32; pkptrs[i] = pks[i]; sigptrs[i] = sigs[i];
    }
    size_t fbad = 0;
    const auto eb0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 5; ++it) esmc_ed25519_verify_batch(mptrs, mlens, pkptrs, sigptrs, kB, &fbad);
    m.ed25519_batch16_per_sig_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - eb0).count() / (5.0 * double(kB));
    return m;
}

}

#endif
