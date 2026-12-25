#include "exact_smc_gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void append_bytes(std::vector<uint8_t>& buf, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    buf.insert(buf.end(), b, b + n);
}

template <typename T>
void append_le(std::vector<uint8_t>& buf, T val) {
    append_bytes(buf, &val, sizeof(val));
}

void append_str(std::vector<uint8_t>& buf, const char* s) {
    const uint64_t len = std::strlen(s);
    append_le(buf, len);
    append_bytes(buf, s, static_cast<size_t>(len));
}

std::vector<uint8_t> build_synthetic_gguf() {
    std::vector<uint8_t> buf;
    append_le<uint32_t>(buf, ESMC_GGUF_MAGIC);
    append_le<uint32_t>(buf, ESMC_GGUF_VERSION_3);
    append_le<uint64_t>(buf, 3); // tensors: f32, q8_0, q4_0
    append_le<uint64_t>(buf, 3); // kv pairs

    append_str(buf, "general.architecture");
    append_le<uint32_t>(buf, 8);
    append_str(buf, "llama");

    append_str(buf, "llama.embedding_length");
    append_le<uint32_t>(buf, 4);
    append_le<uint32_t>(buf, 64);

    append_str(buf, "llama.attention.layer_norm_rms_epsilon");
    append_le<uint32_t>(buf, 6);
    append_le<float>(buf, 1e-5f);

    uint64_t offset = 0;
    append_str(buf, "t_f32");
    append_le<uint32_t>(buf, 1);
    append_le<uint64_t>(buf, 32);
    append_le<uint32_t>(buf, ESMC_GGML_F32);
    append_le<uint64_t>(buf, offset);
    offset += 32 * 4;

    append_str(buf, "t_q8");
    append_le<uint32_t>(buf, 2);
    append_le<uint64_t>(buf, 32);
    append_le<uint64_t>(buf, 4);
    append_le<uint32_t>(buf, ESMC_GGML_Q8_0);
    append_le<uint64_t>(buf, offset);
    offset += 4 * 34;

    append_str(buf, "t_q4");
    append_le<uint32_t>(buf, 2);
    append_le<uint64_t>(buf, 32);
    append_le<uint64_t>(buf, 4);
    append_le<uint32_t>(buf, ESMC_GGML_Q4_0);
    append_le<uint64_t>(buf, offset);

    while ((buf.size() % 32u) != 0) buf.push_back(0);
    for (int i = 0; i < 32; ++i) append_le<float>(buf, static_cast<float>(i) * 0.5f);
    for (int r = 0; r < 4; ++r) {
        append_le<uint16_t>(buf, esmc_fp32_to_fp16(0.25f));
        for (int j = 0; j < 32; ++j) buf.push_back(static_cast<uint8_t>(static_cast<int8_t>(j - 16)));
    }
    for (int r = 0; r < 4; ++r) {
        append_le<uint16_t>(buf, esmc_fp32_to_fp16(0.5f));
        for (int j = 0; j < 16; ++j) buf.push_back(static_cast<uint8_t>(((j & 0x0F) << 4) | ((15 - j) & 0x0F)));
    }
    return buf;
}

int test_gguf_mmap_roundtrip() {
    auto bytes = build_synthetic_gguf();
    char path[] = "/tmp/esmc_test_XXXXXX";
    const int fd = ::mkstemp(path);
    if (fd < 0) return 1;
    ::close(fd);
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }

    esmc_gguf_t* g = nullptr;
    const esmc_status_t rc = esmc_gguf_open_mmap(path, 0, &g);
    ::unlink(path);
    if (rc != ESMC_OK || !g) return 1;

    char arch[32] = {0};
    uint32_t dim = 0;
    float eps = 0.0f;
    esmc_gguf_tensor_info_t t8, t4;
    const bool ok = (esmc_gguf_version(g) == 3) &&
                    (esmc_gguf_tensor_count(g) == 3) &&
                    (esmc_gguf_kv_count(g) == 3) &&
                    (esmc_gguf_get_str(g, "general.architecture", arch, sizeof(arch)) == ESMC_OK) &&
                    (std::strcmp(arch, "llama") == 0) &&
                    (esmc_gguf_get_u32(g, "llama.embedding_length", &dim) == ESMC_OK && dim == 64) &&
                    (esmc_gguf_get_f32(g, "llama.attention.layer_norm_rms_epsilon", &eps) == ESMC_OK) &&
                    (std::fabs(eps - 1e-5f) < 1e-8f) &&
                    (esmc_gguf_find_tensor(g, "t_q8", &t8) == ESMC_OK && t8.type == ESMC_GGML_Q8_0) &&
                    (esmc_gguf_find_tensor(g, "t_q4", &t4) == ESMC_OK && t4.type == ESMC_GGML_Q4_0);
    esmc_gguf_close(g);
    return ok ? 0 : 1;
}

int test_gguf_adversarial_fuzz() {
    auto base = build_synthetic_gguf();
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 200; ++i) {
        std::vector<uint8_t> mut = base;
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        if (i < 50) {
            mut.resize(rng % mut.size());
        } else if (i < 100) {
            mut[0] ^= 0xFF;
        } else {
            const size_t pos = rng % mut.size();
            mut[pos] = static_cast<uint8_t>((rng >> 8) & 0xFFu);
        }
        esmc_gguf_t* g = nullptr;
        if (esmc_gguf_open_buffer(mut.data(), mut.size(), &g) == ESMC_OK) {
            esmc_gguf_close(g);
        }
    }
    return 0;
}

int test_quant_gemv_parity() {
    constexpr size_t kRows = 13;
    constexpr size_t kCols = 96;
    const size_t blocks = kCols / 32;
    std::vector<uint8_t> q8(kRows * blocks * 34);
    std::vector<uint8_t> q4(kRows * blocks * 18);
    std::vector<float> x(kCols), ys(kRows), yv(kRows);

    for (size_t c = 0; c < kCols; ++c) x[c] = std::sin(static_cast<float>(c) * 0.17f);
    for (size_t r = 0; r < kRows; ++r) {
        for (size_t b = 0; b < blocks; ++b) {
            const uint16_t d = esmc_fp32_to_fp16(0.05f * static_cast<float>((r + b) % 7 + 1));
            uint8_t* p8 = q8.data() + (r * blocks + b) * 34;
            std::memcpy(p8, &d, 2);
            for (size_t j = 0; j < 32; ++j) {
                p8[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>((r * 3 + j) % 25) - 12));
            }
            uint8_t* p4 = q4.data() + (r * blocks + b) * 18;
            std::memcpy(p4, &d, 2);
            for (size_t j = 0; j < 16; ++j) {
                p4[2 + j] = static_cast<uint8_t>((((r + j) & 0x0F) << 4) | ((b + j * 3) & 0x0F));
            }
        }
    }

    if (esmc_gemv_q8_0_scalar(q8.data(), x.data(), ys.data(), kRows, kCols) != ESMC_OK ||
        esmc_gemv_q8_0_simd(q8.data(), x.data(), yv.data(), kRows, kCols) != ESMC_OK) {
        return 1;
    }
    for (size_t r = 0; r < kRows; ++r) {
        if (std::fabs(ys[r] - yv[r]) > 1e-4f) {
            std::fprintf(stderr, "FAIL: Q8_0 mismatch row=%zu\n", r);
            return 1;
        }
    }
    if (esmc_gemv_q4_0_scalar(q4.data(), x.data(), ys.data(), kRows, kCols) != ESMC_OK ||
        esmc_gemv_q4_0_simd(q4.data(), x.data(), yv.data(), kRows, kCols) != ESMC_OK) {
        return 1;
    }
    for (size_t r = 0; r < kRows; ++r) {
        if (std::fabs(ys[r] - yv[r]) > 1e-4f) {
            std::fprintf(stderr, "FAIL: Q4_0 mismatch row=%zu\n", r);
            return 1;
        }
    }
    return 0;
}

}

int test_gguf() {
    return (test_gguf_mmap_roundtrip() == 0 &&
            test_gguf_adversarial_fuzz() == 0 &&
            test_quant_gemv_parity() == 0) ? 0 : 1;
}
