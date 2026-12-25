#ifndef EXACT_SMC_TEST_FUZZ_HELPERS_HPP
#define EXACT_SMC_TEST_FUZZ_HELPERS_HPP

#include "exact_smc_arch.h"
#include "exact_smc_ed25519.h"
#include "exact_smc_extra_quants.h"
#include "exact_smc_gguf.h"
#include "exact_smc_kquants.h"
#include "exact_smc_kv_quant.h"
#include "exact_smc_pcec.h"
#include "exact_smc_scheduler.h"
#include "exact_smc_tree_spec.h"
#include "exact_smc_trie_mask.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace fuzz_p7 {

inline uint64_t xorshift(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

inline int fuzz_gguf_5000(uint64_t& rng) {
    std::vector<uint8_t> buf(256);
    for (int i = 0; i < 5000; ++i) {
        const size_t sz = (i % 7 == 0) ? size_t(xorshift(rng) % 24u) : (32u + size_t(xorshift(rng) % 200u));
        buf.resize(sz);
        for (auto& b : buf) b = uint8_t(xorshift(rng) & 0xFFu);
        if (i % 3 == 0 && sz >= 8) {
            const uint32_t magic = ESMC_GGUF_MAGIC;
            const uint32_t ver = (i % 9 == 0) ? 2u : 3u;
            std::memcpy(buf.data(), &magic, 4);
            std::memcpy(buf.data() + 4, &ver, 4);
        }
        if (i % 5 == 0 && sz >= 24) {
            const uint64_t huge = 0xFFFFFFFFFFFFFFF0ULL;
            std::memcpy(buf.data() + 8, &huge, 8);
        }
        esmc_gguf_t* g = nullptr;
        if (esmc_gguf_open_buffer(buf.data(), buf.size(), &g) == ESMC_OK && g) esmc_gguf_close(g);
    }
    return 5000;
}

inline int fuzz_quants_4000(uint64_t& rng) {
    constexpr size_t kRows = 4, kCols = 256;
    std::vector<float> x(kCols), f32(kRows * kCols), yr(kRows), ym(kRows);
    std::vector<uint16_t> f16(kRows * kCols);
    std::vector<uint8_t> q4(kRows * 8u * 18u), q8(kRows * 8u * 34u);
    std::vector<esmc_block_q5_0_t> q5(kRows * 8u);
    std::vector<esmc_block_q4_K_t> q4k(kRows);
    std::vector<esmc_block_q5_K_t> q5k(kRows);
    std::vector<esmc_block_q6_K_t> q6k(kRows);

    for (int i = 0; i < 4000; ++i) {
        const uint16_t d = esmc_fp32_to_fp16(0.005f + 0.001f * float(xorshift(rng) % 16u));
        const uint16_t dm = esmc_fp32_to_fp16(0.002f + 0.001f * float(xorshift(rng) % 8u));
        for (size_t c = 0; c < kCols; ++c) x[c] = float(int(xorshift(rng) % 21u) - 10) * 0.05f;
        const int fmt = i & 7;
        if (fmt == 0) {
            for (auto& v : f32) v = float(int(xorshift(rng) % 21u) - 10) * 0.1f;
            for (size_t r = 0; r < kRows; ++r) {
                float s = 0.0f;
                for (size_t c = 0; c < kCols; ++c) s += f32[r * kCols + c] * x[c];
                yr[r] = s;
            }
            esmc_gemv_f32_simd(f32.data(), x.data(), ym.data(), kRows, kCols);
        } else if (fmt == 1) {
            for (auto& v : f16) v = esmc_fp32_to_fp16(float(int(xorshift(rng) % 21u) - 10) * 0.1f);
            esmc_gemv_f16_scalar(f16.data(), x.data(), yr.data(), kRows, kCols);
            esmc_gemv_f16_mt(f16.data(), x.data(), ym.data(), kRows, kCols);
        } else if (fmt == 2) {
            for (size_t b = 0; b < kRows * 8u; ++b) {
                uint8_t* p = q4.data() + b * 18u;
                std::memcpy(p, &d, 2);
                for (int j = 0; j < 16; ++j) p[2 + j] = uint8_t(xorshift(rng) & 0xFFu);
            }
            esmc_gemv_q4_0_scalar(q4.data(), x.data(), yr.data(), kRows, kCols);
            esmc_gemv_q4_0_mt(q4.data(), x.data(), ym.data(), kRows, kCols);
        } else if (fmt == 3) {
            for (auto& b : q5) {
                b.d = d;
                for (int j = 0; j < 4; ++j) b.qh[j] = uint8_t(xorshift(rng) & 0xFFu);
                for (int j = 0; j < 16; ++j) b.qs[j] = uint8_t(xorshift(rng) & 0xFFu);
            }
            esmc_gemv_q5_0_scalar(q5.data(), x.data(), yr.data(), kRows, kCols);
            esmc_gemv_q5_0_mt(q5.data(), x.data(), ym.data(), kRows, kCols);
        } else if (fmt == 4) {
            for (size_t b = 0; b < kRows * 8u; ++b) {
                uint8_t* p = q8.data() + b * 34u;
                std::memcpy(p, &d, 2);
                for (int j = 0; j < 32; ++j) p[2 + j] = uint8_t(int8_t(int(xorshift(rng) % 21u) - 10));
            }
            esmc_gemv_q8_0_scalar(q8.data(), x.data(), yr.data(), kRows, kCols);
            esmc_gemv_q8_0_mt(q8.data(), x.data(), ym.data(), kRows, kCols);
        } else if (fmt == 5) {
            for (auto& b : q4k) {
                b.d = d; b.dmin = dm;
                for (int j = 0; j < 12; ++j) b.scales[j] = uint8_t(xorshift(rng) & 0x3Fu);
                for (int j = 0; j < 128; ++j) b.qs[j] = uint8_t(xorshift(rng) & 0xFFu);
            }
            esmc_gemv_q4_k_scalar(q4k.data(), x.data(), yr.data(), kRows, kCols);
            esmc_gemv_q4_k_mt(q4k.data(), x.data(), ym.data(), kRows, kCols);
        } else if (fmt == 6) {
            for (auto& b : q5k) {
                b.d = d; b.dmin = dm;
                for (int j = 0; j < 12; ++j) b.scales[j] = uint8_t(xorshift(rng) & 0x3Fu);
                for (int j = 0; j < 32; ++j) b.qh[j] = uint8_t(xorshift(rng) & 0xFFu);
                for (int j = 0; j < 128; ++j) b.qs[j] = uint8_t(xorshift(rng) & 0xFFu);
            }
            esmc_gemv_q5_k_scalar(q5k.data(), x.data(), yr.data(), kRows, kCols);
            esmc_gemv_q5_k_mt(q5k.data(), x.data(), ym.data(), kRows, kCols);
        } else {
            for (auto& b : q6k) {
                b.d = d;
                for (int j = 0; j < 128; ++j) b.ql[j] = uint8_t(xorshift(rng) & 0xFFu);
                for (int j = 0; j < 64; ++j) b.qh[j] = uint8_t(xorshift(rng) & 0xFFu);
                for (int j = 0; j < 16; ++j) b.scales[j] = int8_t(int(xorshift(rng) % 15u) - 7);
            }
            esmc_gemv_q6_k_scalar(q6k.data(), x.data(), yr.data(), kRows, kCols);
            esmc_gemv_q6_k_mt(q6k.data(), x.data(), ym.data(), kRows, kCols);
        }
        double err = 0.0;
        for (size_t r = 0; r < kRows; ++r) err = std::max(err, std::fabs(double(yr[r] - ym[r])));
        if (!std::isfinite(err) || err > 5e-4) return -1;
    }
    return 4000;
}

inline int fuzz_multi_arch_2000(uint64_t& rng) {
    esmc_arch_config_t cfg{};
    cfg.dim = 16; cfg.n_heads = 4; cfg.n_kv_heads = 4; cfg.head_dim = 4; cfg.kv_lora_rank = 4;
    cfg.rms_eps = 1e-5f;
    float x[16], w[16], out[16], gate[16], up[16], bq[16], bk[16], bv[16];
    float w_dkv[64], w_uk[64], w_uv[64], lcache[64]{};
    for (int i = 0; i < 64; ++i) {
        w_dkv[i] = 0.05f * float(int(xorshift(rng) % 7u) - 3);
        w_uk[i] = 0.05f * float(int(xorshift(rng) % 7u) - 3);
        w_uv[i] = 0.05f * float(int(xorshift(rng) % 7u) - 3);
    }
    for (int i = 0; i < 2000; ++i) {
        for (int d = 0; d < 16; ++d) {
            x[d] = 0.1f * float(int(xorshift(rng) % 15u) - 7);
            w[d] = 0.1f * float(int(xorshift(rng) % 9u) - 4);
            gate[d] = x[d]; up[d] = w[d]; bq[d] = 0.02f; bk[d] = -0.01f; bv[d] = 0.03f;
        }
        const int mode = i & 3;
        if (mode == 0) {
            cfg.rms_add_one = 0;
            esmc_arch_rmsnorm(&cfg, x, w, out, 16);
        } else if (mode == 1) {
            esmc_arch_qkv_add_bias(x, w, gate, bq, bk, bv, 16, 16);
            std::memcpy(out, x, sizeof(out));
        } else if (mode == 2) {
            cfg.rms_add_one = 1;
            esmc_arch_rmsnorm(&cfg, x, w, out, 16);
            esmc_arch_geglu(gate, up, out, 16);
            esmc_arch_softcap(out, 16, 30.0f);
        } else {
            double ratio = 0.0;
            if (esmc_arch_mla_compress_and_attend(&cfg, x, x, w_dkv, w_uk, w_uv, lcache, uint32_t(i & 3), out, &ratio) != ESMC_OK) return -1;
            if (ratio < 4.0) return -1;
        }
        for (float v : out) if (!std::isfinite(v)) return -1;
    }
    return 2000;
}

inline int fuzz_kv_sched_3000(uint64_t& rng) {
    constexpr uint32_t kDim = 32;
    std::vector<float> k(kDim), v(kDim), outs(2 * kDim);
    const float qs[2 * kDim]{};
    for (int i = 0; i < 2000; ++i) {
        const auto mode = (i % 2 == 0) ? ESMC_KV_Q8_0 : ESMC_KV_Q4_0;
        esmc_kv_quant_pool_t* pool = nullptr;
        if (esmc_kv_quant_pool_create(mode, kDim, 4, 2, 16, &pool) != ESMC_OK) return -1;
        uint32_t s0 = 0, s1 = 0;
        esmc_kv_quant_create_sequence(pool, &s0);
        for (int t = 0; t < 6; ++t) {
            for (uint32_t d = 0; d < kDim; ++d) {
                k[d] = float(int(xorshift(rng) % 15u) - 7) * 0.2f;
                v[d] = float(int(xorshift(rng) % 15u) - 7) * 0.2f;
            }
            esmc_kv_quant_append_token(pool, s0, k.data(), v.data());
        }
        esmc_kv_quant_fork_sequence(pool, s0, &s1);
        const uint32_t ids[2] = {s0, s1};
        esmc_flash_decode_quant_kv(pool, ids, 2, qs, 0.1767f, outs.data());
        for (float val : outs) if (!std::isfinite(val)) { esmc_kv_quant_pool_destroy(pool); return -1; }
        esmc_kv_quant_stats_t st{}; esmc_kv_quant_get_stats(pool, &st);
        esmc_kv_quant_release_sequence(pool, s0);
        esmc_kv_quant_release_sequence(pool, s1);
        esmc_kv_quant_pool_destroy(pool);
        if (st.zero_copy_bytes_copied != 0u) return -1;
    }
    const esmc_scheduler_cfg_t scfg{12u, 4u, 4u};
    const uint32_t sys[8] = {10, 11, 12, 13, 14, 15, 16, 17};
    for (int i = 0; i < 1000; ++i) {
        esmc_scheduler_t* s = nullptr;
        if (esmc_scheduler_create(&scfg, &s) != ESMC_OK) return -1;
        for (int c = 0; c < 4; ++c) esmc_scheduler_submit(s, uint64_t(c + 1), sys, 8, 4, int32_t(xorshift(rng) & 3));
        uint64_t ids[8]{}; size_t cnt = 0; esmc_scheduler_metrics_t m{};
        for (int t = 0; t < 40; ++t) {
            esmc_scheduler_step(s, ids, 8, &cnt);
            esmc_scheduler_metrics(s, &m);
            if (m.active_pages > scfg.max_kv_pages) { esmc_scheduler_destroy(s); return -1; }
            if (m.completed_requests == 4u) break;
        }
        esmc_scheduler_destroy(s);
        if (m.completed_requests != 4u || m.active_pages != 0u) return -1;
    }
    return 3000;
}

}

#endif
