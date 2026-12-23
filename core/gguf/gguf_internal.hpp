#ifndef EXACT_SMC_GGUF_INTERNAL_H
#define EXACT_SMC_GGUF_INTERNAL_H

#include "exact_smc_gguf.h"

#include <cstring>
#include <limits>
#include <string>
#include <sys/mman.h>
#include <unordered_map>
#include <vector>

constexpr uint64_t kGgufDefaultAlignment = 32;
constexpr uint64_t kGgufMaxStringBytes = 1u << 20;
constexpr uint64_t kGgufMaxArrayElems = 1u << 22;
constexpr uint64_t kGgufMaxEntries = 1u << 20;

enum class GgufValType : uint32_t {
    U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5,
    F32 = 6, Bool = 7, String = 8, Array = 9,
    U64 = 10, I64 = 11, F64 = 12
};

struct GgufCursor {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    bool read_bytes(void* dst, size_t n) {
        if (n > size - pos) return false;
        std::memcpy(dst, data + pos, n);
        pos += n;
        return true;
    }

    template <typename T>
    bool read_le(T* out) { return read_bytes(out, sizeof(T)); }

    bool read_string(std::string* out) {
        uint64_t len = 0;
        if (!read_le(&len) || len > kGgufMaxStringBytes || len > size - pos) return false;
        out->assign(reinterpret_cast<const char*>(data + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }

    bool skip(size_t n) {
        if (n > size - pos) return false;
        pos += n;
        return true;
    }
};

struct esmc_gguf_t {
    const uint8_t* base = nullptr;
    size_t mapped_size = 0;
    bool owns_mmap = false;
    uint32_t version = 0;
    uint64_t kv_count = 0;
    uint64_t alignment = kGgufDefaultAlignment;
    std::unordered_map<std::string, uint32_t> kv_u32;
    std::unordered_map<std::string, float> kv_f32;
    std::unordered_map<std::string, std::string> kv_str;
    std::unordered_map<std::string, std::vector<std::string>> kv_str_arr;
    std::unordered_map<std::string, std::vector<float>> kv_f32_arr;
    std::vector<esmc_gguf_tensor_info_t> tensors;
    std::unordered_map<std::string, size_t> tensor_index;

    ~esmc_gguf_t() {
        if (owns_mmap && base != nullptr && mapped_size > 0) {
            ::munmap(const_cast<uint8_t*>(base), mapped_size);
        }
    }
};

esmc_status_t esmc_gguf_parse_internal(esmc_gguf_t* g);

#endif
