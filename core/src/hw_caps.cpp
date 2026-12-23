#include "exact_smc_abi.h"

#include <cstddef>
#include <cstring>

#if defined(__APPLE__) && defined(__aarch64__)
#include <sys/sysctl.h>
#include <sys/types.h>
#else
#include <unistd.h>
#endif

namespace {

void copy_arch_name(char dst[32], const char* src) {
    std::memset(dst, 0, 32);
    const size_t n = std::strlen(src);
    const size_t copy_len = n < 31 ? n : 31;
    std::memcpy(dst, src, copy_len);
}

#if defined(__APPLE__) && defined(__aarch64__)
template <typename T>
bool read_sysctl(const char* name, T* out_value) {
    size_t len = sizeof(T);
    return ::sysctlbyname(name, out_value, &len, nullptr, 0) == 0 && len == sizeof(T);
}
#endif

}

extern "C" uint32_t esmc_abi_version(void) {
    return ESMC_MAKE_ABI_VERSION(
        ESMC_ABI_VERSION_MAJOR,
        ESMC_ABI_VERSION_MINOR,
        ESMC_ABI_VERSION_PATCH);
}

extern "C" esmc_status_t esmc_query_hw_caps(esmc_hw_caps_t* out_caps) {
    if (out_caps == nullptr) {
        return ESMC_ERR_INVALID_ARG;
    }

    esmc_hw_caps_t caps;
    std::memset(&caps, 0, sizeof(caps));
    caps.abi_version = esmc_abi_version();

#if defined(__APPLE__) && defined(__aarch64__)
    caps.has_neon = 1;
    caps.has_metal = 1;
    caps.is_apple_silicon = 1;
    copy_arch_name(caps.arch_name, "arm64-apple");

    uint64_t mem_bytes = 0;
    if (read_sysctl("hw.memsize", &mem_bytes)) {
        caps.unified_mem_bytes = mem_bytes;
    }
    uint64_t line_bytes = 0;
    if (read_sysctl("hw.cachelinesize", &line_bytes) && line_bytes > 0) {
        caps.cache_line_bytes = line_bytes;
    } else {
        caps.cache_line_bytes = 128;
    }
    uint32_t cores = 0;
    if (read_sysctl("hw.logicalcpu", &cores) && cores > 0) {
        caps.logical_cores = cores;
    } else {
        caps.logical_cores = 1;
    }
#else
#if defined(__aarch64__)
    caps.has_neon = 1;
    copy_arch_name(caps.arch_name, "arm64-linux");
#elif defined(__x86_64__)
    caps.has_neon = 0;
    copy_arch_name(caps.arch_name, "x86_64-linux");
#else
    caps.has_neon = 0;
    copy_arch_name(caps.arch_name, "portable");
#endif
    caps.has_metal = 0;
    caps.is_apple_silicon = 0;

    const long nproc = ::sysconf(_SC_NPROCESSORS_ONLN);
    caps.logical_cores = nproc > 0 ? static_cast<uint32_t>(nproc) : 1u;

    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_size = ::sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        caps.unified_mem_bytes =
            static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    }

    caps.cache_line_bytes = 64;
#ifdef _SC_LEVEL1_DCACHE_LINESIZE
    const long l1_line = ::sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
    if (l1_line > 0) {
        caps.cache_line_bytes = static_cast<uint64_t>(l1_line);
    }
#endif
#endif

    *out_caps = caps;
    return ESMC_OK;
}
