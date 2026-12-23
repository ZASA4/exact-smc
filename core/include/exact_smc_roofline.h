#ifndef EXACT_SMC_ROOFLINE_H
#define EXACT_SMC_ROOFLINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_roofline_t {
    double achieved_gbs;
    double achieved_gflops;
    double operational_intensity;
    double peak_bw_gbs;
    double bw_utilization_pct;
} esmc_roofline_t;

double esmc_detect_peak_bw_gbs(const char* metal_device_name);

esmc_roofline_t esmc_compute_roofline(
    uint64_t bytes_moved,
    uint64_t flops,
    double elapsed_secs,
    double peak_bw_gbs);

#ifdef __cplusplus
}
#endif

#endif
