#include "gguf_internal.hpp"

#include <fcntl.h>
#include <new>
#include <sys/stat.h>
#include <unistd.h>

extern "C" esmc_status_t esmc_gguf_open_buffer(
    const uint8_t* buffer, size_t size, esmc_gguf_t** out_gguf) {
    if (buffer == nullptr || size < 24 || out_gguf == nullptr) return ESMC_ERR_INVALID_ARG;
    auto* g = new (std::nothrow) esmc_gguf_t();
    if (g == nullptr) return ESMC_ERR_OUT_OF_MEMORY;
    g->base = buffer;
    g->mapped_size = size;
    const esmc_status_t rc = esmc_gguf_parse_internal(g);
    if (rc != ESMC_OK) { delete g; return rc; }
    *out_gguf = g;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gguf_open_mmap(
    const char* path, int use_nocache, esmc_gguf_t** out_gguf) {
    if (path == nullptr || out_gguf == nullptr) return ESMC_ERR_INVALID_ARG;
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return ESMC_ERR_NOT_FOUND;
#ifdef F_NOCACHE
    if (use_nocache != 0) ::fcntl(fd, F_NOCACHE, 1);
#else
    (void)use_nocache;
#endif
    struct stat st;
    if (::fstat(fd, &st) != 0 || st.st_size < 24) { ::close(fd); return ESMC_ERR_INVALID_ARG; }
    const size_t sz = static_cast<size_t>(st.st_size);
    void* map = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) return ESMC_ERR_OUT_OF_MEMORY;

    auto* g = new (std::nothrow) esmc_gguf_t();
    if (g == nullptr) { ::munmap(map, sz); return ESMC_ERR_OUT_OF_MEMORY; }
    g->base = static_cast<const uint8_t*>(map);
    g->mapped_size = sz;
    g->owns_mmap = true;
    const esmc_status_t rc = esmc_gguf_parse_internal(g);
    if (rc != ESMC_OK) { delete g; return rc; }
    *out_gguf = g;
    return ESMC_OK;
}

extern "C" void esmc_gguf_close(esmc_gguf_t* gguf) { delete gguf; }
extern "C" uint32_t esmc_gguf_version(const esmc_gguf_t* g) { return g ? g->version : 0; }
extern "C" uint64_t esmc_gguf_tensor_count(const esmc_gguf_t* g) { return g ? g->tensors.size() : 0; }
extern "C" uint64_t esmc_gguf_kv_count(const esmc_gguf_t* g) { return g ? g->kv_count : 0; }

extern "C" esmc_status_t esmc_gguf_get_u32(const esmc_gguf_t* g, const char* key, uint32_t* out) {
    if (!g || !key || !out) return ESMC_ERR_INVALID_ARG;
    auto it = g->kv_u32.find(key);
    if (it == g->kv_u32.end()) return ESMC_ERR_NOT_FOUND;
    *out = it->second;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gguf_get_f32(const esmc_gguf_t* g, const char* key, float* out) {
    if (!g || !key || !out) return ESMC_ERR_INVALID_ARG;
    auto it = g->kv_f32.find(key);
    if (it == g->kv_f32.end()) return ESMC_ERR_NOT_FOUND;
    *out = it->second;
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gguf_get_str(const esmc_gguf_t* g, const char* key, char* buf, size_t cap) {
    if (!g || !key || !buf || cap == 0) return ESMC_ERR_INVALID_ARG;
    auto it = g->kv_str.find(key);
    if (it == g->kv_str.end()) return ESMC_ERR_NOT_FOUND;
    const size_t n = it->second.size() < cap - 1 ? it->second.size() : cap - 1;
    std::memcpy(buf, it->second.data(), n);
    buf[n] = '\0';
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gguf_find_tensor(
    const esmc_gguf_t* g, const char* name, esmc_gguf_tensor_info_t* out) {
    if (!g || !name || !out) return ESMC_ERR_INVALID_ARG;
    auto it = g->tensor_index.find(name);
    if (it == g->tensor_index.end()) return ESMC_ERR_NOT_FOUND;
    *out = g->tensors[it->second];
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_gguf_tensor_at(
    const esmc_gguf_t* g, uint64_t idx, esmc_gguf_tensor_info_t* out) {
    if (!g || !out || idx >= g->tensors.size()) return ESMC_ERR_INVALID_ARG;
    *out = g->tensors[static_cast<size_t>(idx)];
    return ESMC_OK;
}
