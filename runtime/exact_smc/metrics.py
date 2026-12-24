"""Python ctypes wrapper and Prometheus exposition formatter for ExactSMC telemetry."""

from __future__ import annotations

import ctypes

from .abi import check_status, load_library, query_hw_caps
from .metal import metal_available, metal_device_name

ESMC_STAGE_PREFILL = 0
ESMC_STAGE_DECODE = 1
ESMC_STAGE_MASK = 2
ESMC_STAGE_RESAMPLE = 3
ESMC_STAGE_PCEC_SIGN = 4
ESMC_STAGE_SWAP_IO = 5

ESMC_CTR_TOKENS_GENERATED = 0
ESMC_CTR_PREFIX_PAGES_REUSED = 1
ESMC_CTR_PARTICLES_SPAWNED = 2
ESMC_CTR_PARTICLES_PRUNED = 3
ESMC_CTR_PCEC_VERIFICATIONS = 4

_STAGE_NAMES = ("prefill", "decode", "mask", "resample", "pcec_sign", "swap_io")


class StageStatsStruct(ctypes.Structure):
    _fields_ = [
        ("sample_count", ctypes.c_uint64),
        ("p50_us", ctypes.c_double),
        ("p95_us", ctypes.c_double),
        ("p99_us", ctypes.c_double),
    ]


class CountersStruct(ctypes.Structure):
    _fields_ = [
        ("tokens_generated", ctypes.c_uint64),
        ("prefix_pages_reused", ctypes.c_uint64),
        ("particles_spawned", ctypes.c_uint64),
        ("particles_pruned", ctypes.c_uint64),
        ("pcec_verifications", ctypes.c_uint64),
    ]


_BOUND = False


def _lib() -> ctypes.CDLL:
    global _BOUND
    lib = load_library()
    if not _BOUND:
        lib.esmc_metrics_record_ns.argtypes = [ctypes.c_int, ctypes.c_uint64]
        lib.esmc_metrics_record_ns.restype = None
        lib.esmc_metrics_inc_counter.argtypes = [ctypes.c_int, ctypes.c_uint64]
        lib.esmc_metrics_inc_counter.restype = None
        lib.esmc_metrics_stage_percentiles.argtypes = [ctypes.c_int, ctypes.POINTER(StageStatsStruct)]
        lib.esmc_metrics_stage_percentiles.restype = ctypes.c_int
        lib.esmc_metrics_get_counters.argtypes = [ctypes.POINTER(CountersStruct)]
        lib.esmc_metrics_get_counters.restype = ctypes.c_int
        lib.esmc_metrics_reset.argtypes = []
        lib.esmc_metrics_reset.restype = None
        _BOUND = True
    return lib


def record_stage_ns(stage: int, latency_ns: int) -> None:
    _lib().esmc_metrics_record_ns(int(stage), max(0, int(latency_ns)))


def inc_counter(counter: int, delta: int = 1) -> None:
    _lib().esmc_metrics_inc_counter(int(counter), max(0, int(delta)))


def get_counters() -> dict[str, int]:
    st = CountersStruct()
    check_status(_lib().esmc_metrics_get_counters(ctypes.byref(st)), "esmc_metrics_get_counters")
    return {
        "tokens_generated": int(st.tokens_generated),
        "prefix_pages_reused": int(st.prefix_pages_reused),
        "particles_spawned": int(st.particles_spawned),
        "particles_pruned": int(st.particles_pruned),
        "pcec_verifications": int(st.pcec_verifications),
    }


def reset_metrics() -> None:
    _lib().esmc_metrics_reset()


def format_prometheus() -> str:
    lib = _lib()
    caps = query_hw_caps()
    arch = str(caps["arch_name"]).replace('"', "")
    dev = metal_device_name().replace('"', "")
    c = get_counters()
    lines = [
        "# HELP exact_smc_hardware_info Hardware metadata gauge.",
        "# TYPE exact_smc_hardware_info gauge",
        f'exact_smc_hardware_info{{arch="{arch}",metal_device="{dev}",metal_available="{int(metal_available())}"}} 1',
        "# HELP exact_smc_tokens_generated_total Total generated tokens.",
        "# TYPE exact_smc_tokens_generated_total counter",
        f"exact_smc_tokens_generated_total {c['tokens_generated']}",
        "# HELP exact_smc_prefix_pages_reused_total Total Radix KV prefix pages reused.",
        "# TYPE exact_smc_prefix_pages_reused_total counter",
        f"exact_smc_prefix_pages_reused_total {c['prefix_pages_reused']}",
        "# HELP exact_smc_particles_spawned_total Total SMC particles spawned.",
        "# TYPE exact_smc_particles_spawned_total counter",
        f"exact_smc_particles_spawned_total {c['particles_spawned']}",
        "# HELP exact_smc_particles_pruned_total Total SMC dead-end particles pruned.",
        "# TYPE exact_smc_particles_pruned_total counter",
        f"exact_smc_particles_pruned_total {c['particles_pruned']}",
        "# HELP exact_smc_pcec_verifications_total Total PCEC certificate verifications.",
        "# TYPE exact_smc_pcec_verifications_total counter",
        f"exact_smc_pcec_verifications_total {c['pcec_verifications']}",
        "# HELP exact_smc_stage_latency_us Stage latency percentiles in microseconds.",
        "# TYPE exact_smc_stage_latency_us summary",
    ]
    for idx, name in enumerate(_STAGE_NAMES):
        ss = StageStatsStruct()
        check_status(lib.esmc_metrics_stage_percentiles(idx, ctypes.byref(ss)), "stage_percentiles")
        lines.append(f'exact_smc_stage_latency_us{{stage="{name}",quantile="0.5"}} {ss.p50_us:.3f}')
        lines.append(f'exact_smc_stage_latency_us{{stage="{name}",quantile="0.95"}} {ss.p95_us:.3f}')
        lines.append(f'exact_smc_stage_latency_us{{stage="{name}",quantile="0.99"}} {ss.p99_us:.3f}')
        lines.append(f'exact_smc_stage_latency_us_count{{stage="{name}"}} {int(ss.sample_count)}')
    return "\n".join(lines) + "\n"
