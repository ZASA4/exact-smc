#include "exact_smc_memory.h"

#include <cmath>
#include <cstring>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

struct esmc_mem_state_t {
    uint32_t dim = 0;
    double alpha = 0.99;
    double beta = 0.5;
    uint64_t steps = 0;
    std::vector<float> state_mat; // row-major [dim x dim]
    std::vector<float> k_hat;
    std::vector<float> sk;
    std::unordered_map<std::string, std::string> symbolic_store;
};

namespace {

bool normalize_key(const float* key_vec, float* out_hat, uint32_t dim) {
    double norm_sq = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        if (!std::isfinite(key_vec[i])) return false;
        norm_sq += static_cast<double>(key_vec[i]) * static_cast<double>(key_vec[i]);
    }
    if (!(norm_sq > 1e-12)) return false;
    const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm_sq));
    for (uint32_t i = 0; i < dim; ++i) {
        out_hat[i] = key_vec[i] * inv_norm;
    }
    return true;
}

float dot_scalar(const float* a, const float* b, uint32_t dim) {
    float acc = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) acc += a[i] * b[i];
    return acc;
}

float dot_simd(const float* a, const float* b, uint32_t dim) {
#if defined(__aarch64__)
    uint32_t i = 0;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4u <= dim; i += 4u) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(acc);
    for (; i < dim; ++i) sum += a[i] * b[i];
    return sum;
#else
    return dot_scalar(a, b, dim);
#endif
}

// Lyapunov-stable fast-weight delta rule:
// S_t = alpha * S_{t-1} * (I - beta * k_hat * k_hat^T) + beta * v * k_hat^T
//     = alpha * S_{t-1} + beta * (v - alpha * S_{t-1} * k_hat) * k_hat^T
esmc_status_t delta_update_impl(
    esmc_mem_state_t* mem, const float* key_vec, const float* val_vec, bool use_simd) {
    if (!mem || !key_vec || !val_vec) return ESMC_ERR_INVALID_ARG;
    const uint32_t d = mem->dim;
    for (uint32_t i = 0; i < d; ++i) {
        if (!std::isfinite(val_vec[i])) return ESMC_ERR_NUMERICAL;
    }
    if (!normalize_key(key_vec, mem->k_hat.data(), d)) {
        return ESMC_ERR_NUMERICAL;
    }

    const float alpha = static_cast<float>(mem->alpha);
    const float beta = static_cast<float>(mem->beta);
    const float* kh = mem->k_hat.data();

    for (uint32_t r = 0; r < d; ++r) {
        float* row = mem->state_mat.data() + static_cast<size_t>(r) * d;
        const float sk_r = use_simd ? dot_simd(row, kh, d) : dot_scalar(row, kh, d);
        const float coeff = beta * (val_vec[r] - alpha * sk_r);
#if defined(__aarch64__)
        if (use_simd) {
            const float32x4_t va = vdupq_n_f32(alpha);
            const float32x4_t vc = vdupq_n_f32(coeff);
            uint32_t c = 0;
            for (; c + 4u <= d; c += 4u) {
                const float32x4_t s = vld1q_f32(row + c);
                const float32x4_t k = vld1q_f32(kh + c);
                vst1q_f32(row + c, vfmaq_f32(vmulq_f32(va, s), vc, k));
            }
            for (; c < d; ++c) row[c] = alpha * row[c] + coeff * kh[c];
            continue;
        }
#endif
        for (uint32_t c = 0; c < d; ++c) {
            row[c] = alpha * row[c] + coeff * kh[c];
        }
    }
    ++mem->steps;
    return ESMC_OK;
}

}

extern "C" esmc_status_t esmc_mem_create(
    uint32_t dim, double alpha, double beta, esmc_mem_state_t** out_mem) {
    if (!out_mem || dim == 0 ||
        !std::isfinite(alpha) || alpha <= 0.0 || alpha >= 1.0 ||
        !std::isfinite(beta) || beta <= 0.0 || beta >= 2.0) {
        return ESMC_ERR_INVALID_ARG;
    }
    auto* m = new (std::nothrow) esmc_mem_state_t();
    if (!m) return ESMC_ERR_OUT_OF_MEMORY;
    try {
        m->dim = dim;
        m->alpha = alpha;
        m->beta = beta;
        m->state_mat.assign(static_cast<size_t>(dim) * dim, 0.0f);
        m->k_hat.assign(dim, 0.0f);
        m->sk.assign(dim, 0.0f);
    } catch (...) {
        delete m;
        return ESMC_ERR_OUT_OF_MEMORY;
    }
    *out_mem = m;
    return ESMC_OK;
}

extern "C" void esmc_mem_destroy(esmc_mem_state_t* mem) { delete mem; }

extern "C" esmc_status_t esmc_mem_put_fact(
    esmc_mem_state_t* mem, const char* key, const char* value) {
    if (!mem || !key || !value || key[0] == '\0') return ESMC_ERR_INVALID_ARG;
    mem->symbolic_store[key] = value;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_mem_get_fact(
    const esmc_mem_state_t* mem, const char* key, char* out_buf, size_t buf_cap) {
    if (!mem || !key || !out_buf || buf_cap == 0) return ESMC_ERR_INVALID_ARG;
    auto it = mem->symbolic_store.find(key);
    if (it == mem->symbolic_store.end()) return ESMC_ERR_NOT_FOUND;
    const size_t n = it->second.size() < buf_cap - 1 ? it->second.size() : buf_cap - 1;
    std::memcpy(out_buf, it->second.data(), n);
    out_buf[n] = '\0';
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_mem_delta_update_scalar(
    esmc_mem_state_t* mem, const float* key_vec, const float* val_vec) {
    return delta_update_impl(mem, key_vec, val_vec, false);
}

extern "C" esmc_status_t esmc_mem_delta_update_simd(
    esmc_mem_state_t* mem, const float* key_vec, const float* val_vec) {
    return delta_update_impl(mem, key_vec, val_vec, true);
}

extern "C" esmc_status_t esmc_mem_delta_query_scalar(
    const esmc_mem_state_t* mem, const float* query_vec, float* out_vec) {
    if (!mem || !query_vec || !out_vec) return ESMC_ERR_INVALID_ARG;
    const uint32_t d = mem->dim;
    std::vector<float> qh(d);
    if (!normalize_key(query_vec, qh.data(), d)) return ESMC_ERR_NUMERICAL;
    for (uint32_t r = 0; r < d; ++r) {
        out_vec[r] = dot_scalar(mem->state_mat.data() + static_cast<size_t>(r) * d, qh.data(), d);
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_mem_delta_query_simd(
    const esmc_mem_state_t* mem, const float* query_vec, float* out_vec) {
    if (!mem || !query_vec || !out_vec) return ESMC_ERR_INVALID_ARG;
    const uint32_t d = mem->dim;
    std::vector<float> qh(d);
    if (!normalize_key(query_vec, qh.data(), d)) return ESMC_ERR_NUMERICAL;
    for (uint32_t r = 0; r < d; ++r) {
        out_vec[r] = dot_simd(mem->state_mat.data() + static_cast<size_t>(r) * d, qh.data(), d);
    }
    return ESMC_OK;
}

extern "C" double esmc_mem_frobenius_norm(const esmc_mem_state_t* mem) {
    if (!mem) return 0.0;
    double ss = 0.0;
    for (float v : mem->state_mat) ss += static_cast<double>(v) * static_cast<double>(v);
    return std::sqrt(ss);
}

extern "C" uint64_t esmc_mem_step_count(const esmc_mem_state_t* mem) {
    return mem ? mem->steps : 0;
}

extern "C" uint32_t esmc_mem_dim(const esmc_mem_state_t* mem) {
    return mem ? mem->dim : 0;
}
