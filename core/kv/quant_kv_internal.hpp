#ifndef EXACT_SMC_QUANT_KV_INTERNAL_HPP
#define EXACT_SMC_QUANT_KV_INTERNAL_HPP

#include "exact_smc_kv_quant.h"
#include "exact_smc_gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace esmc_quant_kv {

inline size_t block_bytes_for(esmc_kv_quant_mode_t m) {
    return (m == ESMC_KV_Q8_0) ? 34u : 18u;
}

inline void quantize_vec(esmc_kv_quant_mode_t mode, const float* src, uint8_t* dst, uint32_t dim) {
    const uint32_t blocks = dim / 32u;
    const size_t bb = block_bytes_for(mode);
    for (uint32_t b = 0; b < blocks; ++b) {
        const float* sb = src + b * 32u;
        uint8_t* db = dst + b * bb;
        float amax = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(sb[j]));
        const float max_q = (mode == ESMC_KV_Q8_0) ? 127.0f : 7.0f;
        const uint16_t d16 = esmc_fp32_to_fp16((amax > 0.0f) ? (amax / max_q) : 0.0f);
        const float d_rt = esmc_fp16_to_fp32(d16);
        const float id = (d_rt > 0.0f) ? (1.0f / d_rt) : 0.0f;
        std::memcpy(db, &d16, 2);
        if (mode == ESMC_KV_Q8_0) {
            for (uint32_t j = 0; j < 32u; ++j) {
                const int q = std::max(-127, std::min(127, static_cast<int>(std::lround(sb[j] * id))));
                db[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        } else {
            for (uint32_t j = 0; j < 16u; ++j) {
                const int q0 = std::max(0, std::min(15, static_cast<int>(std::lround(sb[j] * id)) + 8));
                const int q1 = std::max(0, std::min(15, static_cast<int>(std::lround(sb[j + 16u] * id)) + 8));
                db[2 + j] = static_cast<uint8_t>((q1 << 4) | q0);
            }
        }
    }
}

inline void dequantize_vec(esmc_kv_quant_mode_t mode, const uint8_t* src, float* dst, uint32_t dim) {
    const uint32_t blocks = dim / 32u;
    const size_t bb = block_bytes_for(mode);
    for (uint32_t b = 0; b < blocks; ++b) {
        const uint8_t* sb = src + b * bb;
        float* db = dst + b * 32u;
        uint16_t d16 = 0;
        std::memcpy(&d16, sb, 2);
        const float d = esmc_fp16_to_fp32(d16);
        if (mode == ESMC_KV_Q8_0) {
#if defined(__ARM_NEON)
            const float32x4_t vd = vdupq_n_f32(d);
            for (uint32_t j = 0; j < 32u; j += 8u) {
                const int16x8_t q16 = vmovl_s8(vld1_s8(reinterpret_cast<const int8_t*>(sb + 2 + j)));
                vst1q_f32(db + j, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)))));
                vst1q_f32(db + j + 4u, vmulq_f32(vd, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)))));
            }
#else
            for (uint32_t j = 0; j < 32u; ++j) {
                db[j] = d * static_cast<float>(static_cast<int8_t>(sb[2 + j]));
            }
#endif
        } else {
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t byte = sb[2 + j];
                db[j] = d * static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8);
                db[j + 16u] = d * static_cast<float>(static_cast<int>(byte >> 4) - 8);
            }
        }
    }
}

struct SinkPage { std::vector<float> data; };
struct QuantPage { std::vector<uint8_t> data; };

struct QuantSeq {
    std::shared_ptr<SinkPage> sink;
    uint32_t sink_used = 0;
    std::vector<std::shared_ptr<QuantPage>> qpages;
    uint32_t quant_used = 0;
    bool alive = false;
};

}

struct esmc_kv_quant_pool_t {
    esmc_kv_quant_mode_t mode = ESMC_KV_Q8_0;
    uint32_t head_dim = 0;
    uint32_t tokens_per_page = 0;
    uint32_t sink_tokens = 0;
    uint32_t max_pages = 0;
    size_t vec_qbytes = 0;
    size_t qpage_bytes = 0;
    uint32_t next_seq_id = 1;
    uint64_t zero_copy_bytes_copied = 0;
    uint64_t cow_bytes_copied = 0;
    mutable std::mutex mu;
    std::unordered_map<uint32_t, esmc_quant_kv::QuantSeq> seqs;
};

#endif
