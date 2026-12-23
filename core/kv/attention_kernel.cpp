#include "exact_smc_kv.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

extern "C" float esmc_dot_score_scalar(
    const float* q,
    const float* k,
    size_t head_dim) {
    if (q == nullptr || k == nullptr) {
        return 0.0f;
    }
    float acc = 0.0f;
    for (size_t i = 0; i < head_dim; ++i) {
        acc += q[i] * k[i];
    }
    return acc;
}

extern "C" float esmc_dot_score_simd(
    const float* q,
    const float* k,
    size_t head_dim) {
    if (q == nullptr || k == nullptr) {
        return 0.0f;
    }
#if defined(__aarch64__)
    size_t i = 0;
    float32x4_t vacc = vdupq_n_f32(0.0f);
    for (; i + 4 <= head_dim; i += 4) {
        const float32x4_t vq = vld1q_f32(q + i);
        const float32x4_t vk = vld1q_f32(k + i);
        vacc = vfmaq_f32(vacc, vq, vk);
    }
    float acc = vaddvq_f32(vacc);
    for (; i < head_dim; ++i) {
        acc += q[i] * k[i];
    }
    return acc;
#else
    return esmc_dot_score_scalar(q, k, head_dim);
#endif
}
