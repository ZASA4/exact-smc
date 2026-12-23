#include "exact_smc_roofline.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

namespace {

double measure_stream_read_gbs() {
    constexpr size_t kBytes = 32u * 1024u * 1024u;
    std::vector<uint64_t> buf(kBytes / sizeof(uint64_t), 0x0102030405060708ULL);
    volatile uint64_t sink = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 4; ++it) {
        uint64_t acc = 0;
        for (size_t i = 0; i < buf.size(); ++i) acc += buf[i];
        sink += acc;
    }
    const auto t1 = std::chrono::steady_clock::now();
    (void)sink;
    const double secs = std::chrono::duration<double>(t1 - t0).count();
    return (secs > 0.0) ? (double(kBytes) * 4.0 / secs / 1e9) : 50.0;
}

}

extern "C" double esmc_detect_peak_bw_gbs(const char* name) {
    if (name != nullptr) {
        if (std::strstr(name, "M3 Max") != nullptr) return 400.0;
        if (std::strstr(name, "M3 Pro") != nullptr) return 150.0;
        if (std::strstr(name, "M2 Max") != nullptr) return 400.0;
        if (std::strstr(name, "M2 Pro") != nullptr) return 200.0;
        if (std::strstr(name, "M1 Max") != nullptr) return 400.0;
        if (std::strstr(name, "M1 Pro") != nullptr) return 200.0;
        if (std::strstr(name, "M4 Pro") != nullptr) return 273.0;
        if (std::strstr(name, "M4 Max") != nullptr) return 546.0;
        if (std::strstr(name, "Apple M") != nullptr) return 100.0;
    }
    return std::max(1.0, measure_stream_read_gbs());
}

extern "C" esmc_roofline_t esmc_compute_roofline(
    uint64_t bytes_moved, uint64_t flops, double elapsed_secs, double peak_bw_gbs) {
    esmc_roofline_t r{};
    r.peak_bw_gbs = peak_bw_gbs;
    r.operational_intensity = (bytes_moved > 0u) ? (double(flops) / double(bytes_moved)) : 0.0;
    if (elapsed_secs > 0.0) {
        r.achieved_gbs = double(bytes_moved) / elapsed_secs / 1e9;
        r.achieved_gflops = double(flops) / elapsed_secs / 1e9;
    }
    if (peak_bw_gbs > 0.0) {
        r.bw_utilization_pct = 100.0 * (r.achieved_gbs / peak_bw_gbs);
    }
    return r;
}
