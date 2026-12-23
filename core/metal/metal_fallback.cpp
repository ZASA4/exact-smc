#include "exact_smc_metal.h"
#include "exact_smc_gguf.h"

#include <cstring>

extern "C" int esmc_metal_available(void) {
    return 0;
}

extern "C" esmc_status_t esmc_metal_device_name(char* out_buf, size_t buf_cap) {
    if (!out_buf || buf_cap == 0) {
        return ESMC_ERR_INVALID_ARG;
    }
    static const char kNone[] = "none";
    const size_t n = (buf_cap - 1u < 4u) ? (buf_cap - 1u) : 4u;
    std::memcpy(out_buf, kNone, n);
    out_buf[n] = '\0';
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_metal_gemv_q8_0(
    const void* weights, const float* x, float* y, size_t rows, size_t cols) {
    return esmc_gemv_q8_0_mt(weights, x, y, rows, cols);
}

extern "C" esmc_status_t esmc_metal_gemv_q4_0(
    const void* weights, const float* x, float* y, size_t rows, size_t cols) {
    return esmc_gemv_q4_0_mt(weights, x, y, rows, cols);
}
