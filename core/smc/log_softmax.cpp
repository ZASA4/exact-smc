#include "exact_smc_engine.h"

#include <algorithm>
#include <cmath>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

inline float find_max_logit_scalar(const float* logits, size_t n) {
    float max_val = -INFINITY;
    for (size_t i = 0; i < n; ++i) {
        if (logits[i] > max_val) {
            max_val = logits[i];
        }
    }
    return max_val;
}

inline float find_max_logit_simd(const float* logits, size_t n) {
#if defined(__aarch64__)
    size_t i = 0;
    float32x4_t vmax = vdupq_n_f32(-INFINITY);
    for (; i + 4 <= n; i += 4) {
        vmax = vmaxq_f32(vmax, vld1q_f32(logits + i));
    }
    float max_val = vmaxvq_f32(vmax);
    for (; i < n; ++i) {
        if (logits[i] > max_val) {
            max_val = logits[i];
        }
    }
    return max_val;
#else
    return find_max_logit_scalar(logits, n);
#endif
}

inline double sum_floats_simd(const float* vals, size_t n) {
#if defined(__aarch64__)
    double acc = 0.0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc += static_cast<double>(vaddvq_f32(vld1q_f32(vals + i)));
    }
    for (; i < n; ++i) {
        acc += static_cast<double>(vals[i]);
    }
    return acc;
#else
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc += static_cast<double>(vals[i]);
    }
    return acc;
#endif
}

esmc_status_t compute_log_softmax_valid(
    const float* logits,
    const uint8_t* valid_mask,
    size_t vocab_size,
    float* out_probs,
    double* out_log_z,
    bool use_simd) {
    if (logits == nullptr || valid_mask == nullptr || out_probs == nullptr ||
        out_log_z == nullptr || vocab_size == 0) {
        return ESMC_ERR_INVALID_ARG;
    }

    const float max_logit = use_simd
        ? find_max_logit_simd(logits, vocab_size)
        : find_max_logit_scalar(logits, vocab_size);

    if (!std::isfinite(max_logit)) {
        std::fill_n(out_probs, vocab_size, 0.0f);
        *out_log_z = -INFINITY;
        return ESMC_OK;
    }

    double sum_all = 0.0;
    double sum_valid = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) {
        const float lv = logits[i];
        if (!std::isfinite(lv)) {
            out_probs[i] = 0.0f;
            continue;
        }
        const double e = std::exp(static_cast<double>(lv - max_logit));
        sum_all += e;
        if (valid_mask[i] != 0) {
            out_probs[i] = static_cast<float>(e);
            sum_valid += e;
        } else {
            out_probs[i] = 0.0f;
        }
    }

    if (use_simd) {
        sum_valid = sum_floats_simd(out_probs, vocab_size);
    }

    if (!(sum_all > 0.0) || !(sum_valid > 0.0)) {
        std::fill_n(out_probs, vocab_size, 0.0f);
        *out_log_z = -INFINITY;
        return ESMC_OK;
    }

    const double inv_valid = 1.0 / sum_valid;
    for (size_t i = 0; i < vocab_size; ++i) {
        out_probs[i] = static_cast<float>(static_cast<double>(out_probs[i]) * inv_valid);
    }
    *out_log_z = std::log(sum_valid / sum_all);
    return ESMC_OK;
}

}

extern "C" esmc_status_t esmc_log_softmax_valid_scalar(
    const float* logits,
    const uint8_t* valid_mask,
    size_t vocab_size,
    float* out_probs,
    double* out_log_z) {
    return compute_log_softmax_valid(logits, valid_mask, vocab_size, out_probs, out_log_z, false);
}

extern "C" esmc_status_t esmc_log_softmax_valid(
    const float* logits,
    const uint8_t* valid_mask,
    size_t vocab_size,
    float* out_probs,
    double* out_log_z) {
    return compute_log_softmax_valid(logits, valid_mask, vocab_size, out_probs, out_log_z, true);
}
