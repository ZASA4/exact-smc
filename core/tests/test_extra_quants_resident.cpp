#include "exact_smc_extra_quants.h"
#include "exact_smc_gguf.h"
#include "exact_smc_metal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0.0;
    for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::fabs(double(a[i] - b[i])));
    return e;
}

void rmsnorm_ref(const float* x, const float* w, float* y, size_t dim, float eps) {
    float ss = 0.0f;
    for (size_t i = 0; i < dim; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / float(dim) + eps);
    for (size_t i = 0; i < dim; ++i) y[i] = x[i] * inv * w[i];
}

void fill_q8(std::vector<uint8_t>& buf, uint16_t d, uint32_t seed) {
    const size_t nblk = buf.size() / 34u;
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t* p = buf.data() + b * 34u;
        std::memcpy(p, &d, 2);
        for (size_t j = 0; j < 32u; ++j) {
            p[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((b * 7u + j * 3u + seed) % 15u) - 7));
        }
    }
}

}

int test_extra_quants_resident() {
    constexpr size_t kRows = 64, kCols = 512;
    const size_t b32 = kCols / 32u, b256 = kCols / 256u;
    const uint16_t d = esmc_fp32_to_fp16(0.015625f);
    const uint16_t dmin = esmc_fp32_to_fp16(0.0078125f);

    std::vector<esmc_block_q5_0_t> q5_0(kRows * b32);
    std::vector<esmc_block_q5_K_t> q5_k(kRows * b256);
    std::vector<uint16_t> f16(kRows * kCols);
    std::vector<float> x(kCols), y_ref(kRows), y_mt(kRows), y_gemm(2 * kRows);
    std::vector<float> x2(2 * kCols);
    for (size_t i = 0; i < kCols; ++i) {
        x[i] = std::sin(float(i) * 0.031f) * 0.25f;
        x2[i] = x[i];
        x2[kCols + i] = std::cos(float(i) * 0.027f) * 0.25f;
    }
    for (size_t i = 0; i < q5_0.size(); ++i) {
        q5_0[i].d = d;
        for (int k = 0; k < 4; ++k) q5_0[i].qh[k] = static_cast<uint8_t>((i + k * 37u) & 0xFFu);
        for (int k = 0; k < 16; ++k) q5_0[i].qs[k] = static_cast<uint8_t>((i * 5u + k * 13u) & 0xFFu);
    }
    for (size_t i = 0; i < q5_k.size(); ++i) {
        q5_k[i].d = d; q5_k[i].dmin = dmin;
        for (int k = 0; k < 12; ++k) q5_k[i].scales[k] = static_cast<uint8_t>((i + k * 3u) & 0x3Fu);
        for (int k = 0; k < 32; ++k) q5_k[i].qh[k] = static_cast<uint8_t>((i + k * 7u) & 0xFFu);
        for (int k = 0; k < 128; ++k) q5_k[i].qs[k] = static_cast<uint8_t>((i + k * 11u) & 0xFFu);
    }
    for (size_t i = 0; i < f16.size(); ++i) f16[i] = esmc_fp32_to_fp16(std::sin(float(i) * 0.01f) * 0.1f);

    if (esmc_gemv_q5_0_scalar(q5_0.data(), x.data(), y_ref.data(), kRows, kCols) != ESMC_OK) return 1;
    if (esmc_gemv_q5_0_mt(q5_0.data(), x.data(), y_mt.data(), kRows, kCols) != ESMC_OK) return 2;
    if (esmc_gemm_q5_0(q5_0.data(), x2.data(), y_gemm.data(), 2, kRows, kCols) != ESMC_OK) return 3;
    const double e50 = max_abs_diff(y_ref, y_mt);
    if (e50 > 1e-4) return 4;

    if (esmc_gemv_q5_k_scalar(q5_k.data(), x.data(), y_ref.data(), kRows, kCols) != ESMC_OK) return 5;
    if (esmc_gemv_q5_k_mt(q5_k.data(), x.data(), y_mt.data(), kRows, kCols) != ESMC_OK) return 6;
    if (esmc_gemm_q5_k(q5_k.data(), x2.data(), y_gemm.data(), 2, kRows, kCols) != ESMC_OK) return 7;
    const double e5k = max_abs_diff(y_ref, y_mt);
    if (e5k > 1e-4) return 8;

    if (esmc_gemv_f16_scalar(f16.data(), x.data(), y_ref.data(), kRows, kCols) != ESMC_OK) return 9;
    if (esmc_gemv_f16_mt(f16.data(), x.data(), y_mt.data(), kRows, kCols) != ESMC_OK) return 10;
    if (esmc_gemm_f16(f16.data(), x2.data(), y_gemm.data(), 2, kRows, kCols) != ESMC_OK) return 11;
    const double ef16 = max_abs_diff(y_ref, y_mt);
    if (ef16 > 1e-4) return 12;

    constexpr size_t kD = 128, kKV = 64, kFFN = 256;
    std::vector<float> r1(kD, 1.0f), r2(kD, 1.0f), lx(kD), out_res(kD), out_k(kKV), out_v(kKV);
    for (size_t i = 0; i < kD; ++i) lx[i] = std::cos(float(i) * 0.09f) * 0.5f;
    std::vector<uint8_t> wq(kD * (kD / 32u) * 34u), wk(kKV * (kD / 32u) * 34u), wv(kKV * (kD / 32u) * 34u);
    std::vector<uint8_t> wg(kFFN * (kD / 32u) * 34u), wu(kFFN * (kD / 32u) * 34u), wd(kD * (kFFN / 32u) * 34u);
    fill_q8(wq, d, 1); fill_q8(wk, d, 2); fill_q8(wv, d, 3);
    fill_q8(wg, d, 4); fill_q8(wu, d, 5); fill_q8(wd, d, 6);

    esmc_metal_resident_layer_t* layer = nullptr;
    if (esmc_metal_resident_layer_create(
            kD, kKV, kFFN, 1e-5f, r1.data(), r2.data(),
            wq.data(), wk.data(), wv.data(), wg.data(), wu.data(), wd.data(), &layer) != ESMC_OK) {
        return 13;
    }
    if (esmc_metal_resident_layer_step(layer, lx.data(), out_res.data(), out_k.data(), out_v.data()) != ESMC_OK) {
        esmc_metal_resident_layer_destroy(layer);
        return 14;
    }
    esmc_metal_resident_layer_destroy(layer);

    std::vector<float> xn(kD), q(kD), k(kKV), v(kKV), h1(kD), g(kFFN), u(kFFN), ffn(kFFN), dn(kD), ref_y(kD);
    rmsnorm_ref(lx.data(), r1.data(), xn.data(), kD, 1e-5f);
    esmc_gemv_q8_0_scalar(wq.data(), xn.data(), q.data(), kD, kD);
    esmc_gemv_q8_0_scalar(wk.data(), xn.data(), k.data(), kKV, kD);
    esmc_gemv_q8_0_scalar(wv.data(), xn.data(), v.data(), kKV, kD);
    for (size_t i = 0; i < kD; ++i) h1[i] = lx[i] + q[i];
    rmsnorm_ref(h1.data(), r2.data(), xn.data(), kD, 1e-5f);
    esmc_gemv_q8_0_scalar(wg.data(), xn.data(), g.data(), kFFN, kD);
    esmc_gemv_q8_0_scalar(wu.data(), xn.data(), u.data(), kFFN, kD);
    for (size_t i = 0; i < kFFN; ++i) ffn[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
    esmc_gemv_q8_0_scalar(wd.data(), ffn.data(), dn.data(), kD, kFFN);
    for (size_t i = 0; i < kD; ++i) ref_y[i] = h1[i] + dn[i];

    const double er = std::max({max_abs_diff(ref_y, out_res), max_abs_diff(k, out_k), max_abs_diff(v, out_v)});
    if (er > 5e-4) {
        std::fprintf(stderr, "FAIL: resident layer parity err=%.3e\n", er);
        return 15;
    }
    std::printf("  ExtraQuants(q5_0=%.1e q5_k=%.1e f16=%.1e) Resident1CmdBuf(err=%.1e metal=%d)\n",
                e50, e5k, ef16, er, esmc_metal_available());
    return 0;
}
