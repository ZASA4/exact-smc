#include "exact_smc_extra_quants.h"
#include "exact_smc_gguf.h"
#include "exact_smc_pool.h"

#include <cstring>

namespace {

inline void get_scale_min_k5(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = static_cast<uint8_t>(q[j] & 63u);
        *m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

float dot_row_q5_0(const uint8_t* row_ptr, const float* x, size_t blocks) {
    float acc = 0.0f;
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t* bp = row_ptr + b * 22u;
        uint16_t d16 = 0;
        uint32_t qh = 0;
        std::memcpy(&d16, bp, 2);
        std::memcpy(&qh, bp + 2, 4);
        const uint8_t* qs = bp + 6;
        const float d = esmc_fp16_to_fp32(d16);
        const float* xb = x + b * 32u;
        float bsum = 0.0f;
        for (size_t j = 0; j < 16u; ++j) {
            const uint8_t byte = qs[j];
            const int xh0 = static_cast<int>(((qh >> j) & 1u) << 4);
            const int xh1 = static_cast<int>(((qh >> (j + 16u)) & 1u) << 4);
            const int q0 = static_cast<int>((byte & 0x0Fu) | xh0) - 16;
            const int q1 = static_cast<int>((byte >> 4) | xh1) - 16;
            bsum += static_cast<float>(q0) * xb[j] + static_cast<float>(q1) * xb[j + 16u];
        }
        acc += d * bsum;
    }
    return acc;
}

float dot_row_q5_k(const esmc_block_q5_K_t* row_ptr, const float* x, size_t blocks) {
    float acc = 0.0f;
    for (size_t b = 0; b < blocks; ++b) {
        const esmc_block_q5_K_t& blk = row_ptr[b];
        const float d = esmc_fp16_to_fp32(blk.d);
        const float dmin = esmc_fp16_to_fp32(blk.dmin);
        const float* xb = x + b * 256u;
        int is = 0;
        uint8_t u1 = 1u, u2 = 2u;
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
            get_scale_min_k5(is + 0, blk.scales, &sc1, &m1);
            get_scale_min_k5(is + 1, blk.scales, &sc2, &m2);
            const float d1 = d * sc1, mm1 = dmin * m1;
            const float d2 = d * sc2, mm2 = dmin * m2;
            const uint8_t* ql = blk.qs + chunk * 32;
            const float* xc = xb + chunk * 64;
            float s1 = 0.0f, x1 = 0.0f, s2 = 0.0f, x2 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const uint8_t qlo = static_cast<uint8_t>((ql[l] & 0x0Fu) + ((blk.qh[l] & u1) ? 16u : 0u));
                const uint8_t qhi = static_cast<uint8_t>((ql[l] >> 4) + ((blk.qh[l] & u2) ? 16u : 0u));
                s1 += static_cast<float>(qlo) * xc[l];
                x1 += xc[l];
                s2 += static_cast<float>(qhi) * xc[l + 32];
                x2 += xc[l + 32];
            }
            acc += (d1 * s1 - mm1 * x1) + (d2 * s2 - mm2 * x2);
            is += 2;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
    }
    return acc;
}

float dot_row_f16(const uint16_t* row_ptr, const float* x, size_t cols) {
    float acc = 0.0f;
    for (size_t c = 0; c < cols; ++c) acc += esmc_fp16_to_fp32(row_ptr[c]) * x[c];
    return acc;
}

struct MtJob {
    const void* w;
    const float* x;
    float* y;
    size_t rows, cols, blocks;
    int kind;
};

void mt_worker(size_t start, size_t end, void* ctx) {
    auto* j = static_cast<MtJob*>(ctx);
    for (size_t idx = start; idx < end; ++idx) {
        if (j->kind == 0) {
            j->y[idx] = dot_row_q5_0(static_cast<const uint8_t*>(j->w) + idx * j->blocks * 22u, j->x, j->blocks);
        } else if (j->kind == 1) {
            j->y[idx] = dot_row_q5_k(static_cast<const esmc_block_q5_K_t*>(j->w) + idx * j->blocks, j->x, j->blocks);
        } else {
            j->y[idx] = dot_row_f16(static_cast<const uint16_t*>(j->w) + idx * j->cols, j->x, j->cols);
        }
    }
}

}

extern "C" esmc_status_t esmc_gemv_q5_0_scalar(
    const void* w, const float* x, float* y, size_t rows, size_t cols) {
    if (!w || !x || !y || cols == 0 || (cols % 32u) != 0) return ESMC_ERR_INVALID_ARG;
    const size_t blocks = cols / 32u;
    const auto* wb = static_cast<const uint8_t*>(w);
    for (size_t r = 0; r < rows; ++r) y[r] = dot_row_q5_0(wb + r * blocks * 22u, x, blocks);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gemv_q5_0_mt(
    const void* w, const float* x, float* y, size_t rows, size_t cols) {
    if (!w || !x || !y || cols == 0 || (cols % 32u) != 0) return ESMC_ERR_INVALID_ARG;
    if (rows == 0) return ESMC_OK;
    MtJob j{w, x, y, rows, cols, cols / 32u, 0};
    return esmc_parallel_for(rows, 16u, mt_worker, &j);
}

extern "C" esmc_status_t esmc_gemm_q5_0(
    const void* w, const float* x, float* y, size_t n, size_t rows, size_t cols) {
    if (!w || !x || !y || n == 0 || cols == 0 || (cols % 32u) != 0) return ESMC_ERR_INVALID_ARG;
    for (size_t p = 0; p < n; ++p) {
        const esmc_status_t rc = esmc_gemv_q5_0_mt(w, x + p * cols, y + p * rows, rows, cols);
        if (rc != ESMC_OK) return rc;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gemv_q5_k_scalar(
    const void* w, const float* x, float* y, size_t rows, size_t cols) {
    if (!w || !x || !y || cols == 0 || (cols % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    const size_t blocks = cols / 256u;
    const auto* wb = static_cast<const esmc_block_q5_K_t*>(w);
    for (size_t r = 0; r < rows; ++r) y[r] = dot_row_q5_k(wb + r * blocks, x, blocks);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gemv_q5_k_mt(
    const void* w, const float* x, float* y, size_t rows, size_t cols) {
    if (!w || !x || !y || cols == 0 || (cols % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    if (rows == 0) return ESMC_OK;
    MtJob j{w, x, y, rows, cols, cols / 256u, 1};
    return esmc_parallel_for(rows, 16u, mt_worker, &j);
}

extern "C" esmc_status_t esmc_gemm_q5_k(
    const void* w, const float* x, float* y, size_t n, size_t rows, size_t cols) {
    if (!w || !x || !y || n == 0 || cols == 0 || (cols % 256u) != 0) return ESMC_ERR_INVALID_ARG;
    for (size_t p = 0; p < n; ++p) {
        const esmc_status_t rc = esmc_gemv_q5_k_mt(w, x + p * cols, y + p * rows, rows, cols);
        if (rc != ESMC_OK) return rc;
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gemv_f16_scalar(
    const uint16_t* w, const float* x, float* y, size_t rows, size_t cols) {
    if (!w || !x || !y || cols == 0) return ESMC_ERR_INVALID_ARG;
    for (size_t r = 0; r < rows; ++r) y[r] = dot_row_f16(w + r * cols, x, cols);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gemv_f16_mt(
    const uint16_t* w, const float* x, float* y, size_t rows, size_t cols) {
    if (!w || !x || !y || cols == 0) return ESMC_ERR_INVALID_ARG;
    if (rows == 0) return ESMC_OK;
    MtJob j{w, x, y, rows, cols, 0, 2};
    return esmc_parallel_for(rows, 16u, mt_worker, &j);
}

extern "C" esmc_status_t esmc_gemm_f16(
    const uint16_t* w, const float* x, float* y, size_t n, size_t rows, size_t cols) {
    if (!w || !x || !y || n == 0 || cols == 0) return ESMC_ERR_INVALID_ARG;
    for (size_t p = 0; p < n; ++p) {
        const esmc_status_t rc = esmc_gemv_f16_mt(w, x + p * cols, y + p * rows, rows, cols);
        if (rc != ESMC_OK) return rc;
    }
    return ESMC_OK;
}
