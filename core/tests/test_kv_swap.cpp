#include "exact_smc_kv_swap.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

int test_kv_swap() {
    constexpr size_t kPageBytes = 4096u;
    constexpr uint32_t kPages = 64u;
    char tmpl[] = "/tmp/esmc_kv_swap_XXXXXX";
    const int tmp_fd = ::mkstemp(tmpl);
    if (tmp_fd < 0) return 1;
    ::close(tmp_fd);

    esmc_kv_swap_t* swap = nullptr;
    if (esmc_kv_swap_create(tmpl, kPageBytes, kPages, &swap) != ESMC_OK) { ::unlink(tmpl); return 2; }

    std::vector<std::vector<uint8_t>> orig(kPages, std::vector<uint8_t>(kPageBytes));
    std::vector<uint32_t> pids(kPages);
    for (uint32_t p = 0; p < kPages; ++p) {
        pids[p] = 100u + p;
        for (size_t b = 0; b < kPageBytes; ++b) orig[p][b] = uint8_t((p * 37u + b * 13u + 7u) & 0xFFu);
        if (esmc_kv_swap_evict(swap, pids[p], orig[p].data()) != ESMC_OK) return 3;
    }

    // Async prefetch + bit-exact restore across all 64 pages.
    if (esmc_kv_swap_prefetch_async(swap, pids.data(), kPages) != ESMC_OK) return 4;
    std::vector<uint8_t> restored(kPageBytes);
    for (uint32_t p = 0; p < kPages; ++p) {
        if (esmc_kv_swap_restore(swap, pids[p], restored.data()) != ESMC_OK) return 5;
        if (std::memcmp(restored.data(), orig[p].data(), kPageBytes) != 0) return 6;
    }

    // Adversarial 1-bit disk corruption test: evict 16 pages, flip 1 bit in each on disk.
    uint32_t detected = 0;
    for (uint32_t p = 0; p < 16u; ++p) {
        const uint32_t pid = 900u + p;
        if (esmc_kv_swap_evict(swap, pid, orig[p].data()) != ESMC_OK) return 7;
        uint64_t off = 0;
        if (esmc_kv_swap_file_offset(swap, pid, &off) != ESMC_OK) return 8;
        const int rfd = ::open(tmpl, O_RDWR);
        if (rfd < 0) return 9;
        uint8_t byte = 0;
        if (::pread(rfd, &byte, 1, off_t(off + p * 73u)) != 1) { ::close(rfd); return 10; }
        byte ^= uint8_t(1u << (p & 7u));
        if (::pwrite(rfd, &byte, 1, off_t(off + p * 73u)) != 1) { ::close(rfd); return 11; }
        ::close(rfd);
        if (esmc_kv_swap_restore(swap, pid, restored.data()) == ESMC_ERR_CORRUPT) ++detected;
    }
    esmc_kv_swap_stats_t st{};
    esmc_kv_swap_get_stats(swap, &st);
    esmc_kv_swap_destroy(swap);
    if (detected != 16u || st.corruption_detected != 16u) {
        std::fprintf(stderr, "FAIL: kv_swap detected=%u/16\n", detected);
        return 12;
    }
    std::printf("  KvSwap(64p, nocache=%d, prefetch_hits=%llu): bit-exact=PASS corrupt=%u/16\n",
                st.nocache_enabled, static_cast<unsigned long long>(st.prefetch_hits), detected);
    return 0;
}
