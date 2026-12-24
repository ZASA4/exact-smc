"""Python ctypes wrapper for the Continuous Batching Radix-Prefix Scheduler."""

from __future__ import annotations

import ctypes
from typing import Sequence

from .abi import check_status, load_library


class SchedulerCfg(ctypes.Structure):
    _fields_ = [
        ("max_kv_pages", ctypes.c_uint32),
        ("page_size", ctypes.c_uint32),
        ("max_batch_size", ctypes.c_uint32),
    ]


class SchedulerMetrics(ctypes.Structure):
    _fields_ = [
        ("active_pages", ctypes.c_uint64),
        ("prefix_pages_reused", ctypes.c_uint64),
        ("prefix_pages_total", ctypes.c_uint64),
        ("total_pages_allocated", ctypes.c_uint64),
        ("preemptions", ctypes.c_uint64),
        ("completed_requests", ctypes.c_uint64),
        ("waiting_requests", ctypes.c_uint64),
        ("running_requests", ctypes.c_uint64),
        ("preempted_requests", ctypes.c_uint64),
        ("prefix_reuse_pct", ctypes.c_double),
    ]


_BOUND = False


def _lib() -> ctypes.CDLL:
    global _BOUND
    lib = load_library()
    if not _BOUND:
        lib.esmc_scheduler_create.argtypes = [ctypes.POINTER(SchedulerCfg), ctypes.POINTER(ctypes.c_void_p)]
        lib.esmc_scheduler_create.restype = ctypes.c_int
        lib.esmc_scheduler_destroy.argtypes = [ctypes.c_void_p]
        lib.esmc_scheduler_destroy.restype = None
        lib.esmc_scheduler_submit.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int32,
        ]
        lib.esmc_scheduler_submit.restype = ctypes.c_int
        lib.esmc_scheduler_step.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.esmc_scheduler_step.restype = ctypes.c_int
        lib.esmc_scheduler_metrics.argtypes = [ctypes.c_void_p, ctypes.POINTER(SchedulerMetrics)]
        lib.esmc_scheduler_metrics.restype = ctypes.c_int
        _BOUND = True
    return lib


class ContinuousScheduler:
    def __init__(self, max_kv_pages: int, page_size: int = 16, max_batch_size: int = 8) -> None:
        self._ptr = ctypes.c_void_p()
        cfg = SchedulerCfg(max_kv_pages=max_kv_pages, page_size=page_size, max_batch_size=max_batch_size)
        check_status(_lib().esmc_scheduler_create(ctypes.byref(cfg), ctypes.byref(self._ptr)), "esmc_scheduler_create")

    def close(self) -> None:
        if self._ptr:
            _lib().esmc_scheduler_destroy(self._ptr)
            self._ptr = ctypes.c_void_p()

    def __enter__(self) -> ContinuousScheduler:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def submit(self, req_id: int, prompt_tokens: Sequence[int], max_new_tokens: int, priority: int = 0) -> None:
        n = len(prompt_tokens)
        arr = (ctypes.c_uint32 * max(1, n))(*prompt_tokens) if n else None
        check_status(
            _lib().esmc_scheduler_submit(self._ptr, req_id, arr, n, max_new_tokens, priority),
            "esmc_scheduler_submit",
        )

    def step(self, max_out: int = 64) -> list[int]:
        ids = (ctypes.c_uint64 * max_out)()
        cnt = ctypes.c_size_t(0)
        check_status(_lib().esmc_scheduler_step(self._ptr, ids, max_out, ctypes.byref(cnt)), "esmc_scheduler_step")
        return [int(ids[i]) for i in range(cnt.value)]

    def metrics(self) -> dict[str, int | float]:
        m = SchedulerMetrics()
        check_status(_lib().esmc_scheduler_metrics(self._ptr, ctypes.byref(m)), "esmc_scheduler_metrics")
        return {
            "active_pages": int(m.active_pages),
            "prefix_pages_reused": int(m.prefix_pages_reused),
            "prefix_pages_total": int(m.prefix_pages_total),
            "total_pages_allocated": int(m.total_pages_allocated),
            "preemptions": int(m.preemptions),
            "completed_requests": int(m.completed_requests),
            "waiting_requests": int(m.waiting_requests),
            "running_requests": int(m.running_requests),
            "preempted_requests": int(m.preempted_requests),
            "prefix_reuse_pct": float(m.prefix_reuse_pct),
        }
