#include "exact_smc_metal.h"
#include "exact_smc_gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int test_metal() {
    char name[128]{};
    if (esmc_metal_device_name(name, sizeof(name)) != ESMC_OK || name[0] == '\0') {
        std::fprintf(stderr, "FAIL: esmc_metal_device_name returned empty\n");
        return 1;
    }
    const int avail = esmc_metal_available();
    const size_t rows = avail ? 4096u : 256u;
    const size_t cols = avail ? 4096u : 512u;
    const size_t blocks = cols / 32u;

    std::vector<uint8_t> q8(rows * blocks * 34u);
    std::vector<uint8_t> q4(rows * blocks * 18u);
    std::vector<float> x(cols), y_ref(rows), y_gpu(rows);
    for (size_t i = 0; i < cols; ++i) {
        x[i] = std::cos(static_cast<float>(i) * 0.041f) * 0.5f;
    }
    const uint16_t d = esmc_fp32_to_fp16(0.015625f);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < blocks; ++b) {
            const size_t seed = r * 17u + b * 13u;
            uint8_t* p8 = q8.data() + (r * blocks + b) * 34u;
            std::memcpy(p8, &d, 2);
            for (size_t j = 0; j < 32u; ++j) {
                p8[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((seed + j) % 21u) - 10));
            }
            uint8_t* p4 = q4.data() + (r * blocks + b) * 18u;
            std::memcpy(p4, &d, 2);
            for (size_t j = 0; j < 16u; ++j) {
                const uint8_t lo = static_cast<uint8_t>((seed + j) & 0x0Fu);
                const uint8_t hi = static_cast<uint8_t>((seed + j * 5u + 3u) & 0x0Fu);
                p4[2 + j] = static_cast<uint8_t>((hi << 4) | lo);
            }
        }
    }

    if (esmc_gemv_q8_0_scalar(q8.data(), x.data(), y_ref.data(), rows, cols) != ESMC_OK) return 2;
    if (esmc_metal_gemv_q8_0(q8.data(), x.data(), y_gpu.data(), rows, cols) != ESMC_OK) return 3;
    double err_q8 = 0.0;
    for (size_t r = 0; r < rows; ++r) {
        err_q8 = std::max(err_q8, std::fabs(static_cast<double>(y_ref[r] - y_gpu[r])));
    }
    if (err_q8 > 1e-3) {
        std::fprintf(stderr, "FAIL: metal Q8_0 max_abs_err=%.6g > 1e-3 (avail=%d)\n", err_q8, avail);
        return 4;
    }

    if (esmc_gemv_q4_0_scalar(q4.data(), x.data(), y_ref.data(), rows, cols) != ESMC_OK) return 5;
    if (esmc_metal_gemv_q4_0(q4.data(), x.data(), y_gpu.data(), rows, cols) != ESMC_OK) return 6;
    double err_q4 = 0.0;
    for (size_t r = 0; r < rows; ++r) {
        err_q4 = std::max(err_q4, std::fabs(static_cast<double>(y_ref[r] - y_gpu[r])));
    }
    if (err_q4 > 1e-3) {
        std::fprintf(stderr, "FAIL: metal Q4_0 max_abs_err=%.6g > 1e-3 (avail=%d)\n", err_q4, avail);
        return 7;
    }
    std::printf("  Metal avail=%d device=%s q8_err=%.2e q4_err=%.2e\n", avail, name, err_q8, err_q4);
    return 0;
}
