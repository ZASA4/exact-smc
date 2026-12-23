"""Python ctypes wrapper for Shared-Prefix Batched FlashDecoding."""

from __future__ import annotations

import ctypes
import math
from typing import Sequence

from .abi import check_status, load_library
from .kv import RadixPagedKVCache


class FlashTelemetry(ctypes.Structure):
    _fields_ = [
        ("total_page_loads", ctypes.c_uint64),
        ("unshared_page_loads", ctypes.c_uint64),
        ("shared_prefix_pages", ctypes.c_uint64),
        ("prefix_page_read_reduction_pct", ctypes.c_double),
    ]


_BOUND = False


def _lib() -> ctypes.CDLL:
    global _BOUND
    lib = load_library()
    if not _BOUND:
        lib.esmc_flash_decode_batched.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(FlashTelemetry),
        ]
        lib.esmc_flash_decode_batched.restype = ctypes.c_int

        lib.esmc_flash_decode_reference.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.esmc_flash_decode_reference.restype = ctypes.c_int
        _BOUND = True
    return lib


def _pack_queries(queries: Sequence[Sequence[float]], head_dim: int) -> ctypes.Array[ctypes.c_float]:
    n = len(queries)
    arr = (ctypes.c_float * (n * head_dim))()
    for i, q in enumerate(queries):
        if len(q) != head_dim:
            raise ValueError("each query must match kv.head_dim")
        for d in range(head_dim):
            arr[i * head_dim + d] = float(q[d])
    return arr


def flash_decode_batched(
    kv: RadixPagedKVCache,
    seq_ids: Sequence[int],
    queries: Sequence[Sequence[float]],
    inv_sqrt_d: float | None = None,
) -> tuple[list[list[float]], dict[str, float | int]]:
    n = len(seq_ids)
    if n == 0 or len(queries) != n:
        raise ValueError("seq_ids and queries must be non-empty and equal length")
    hd = kv.head_dim
    scale = (1.0 / math.sqrt(hd)) if inv_sqrt_d is None else float(inv_sqrt_d)
    c_seqs = (ctypes.c_uint32 * n)(*seq_ids)
    c_q = _pack_queries(queries, hd)
    c_out = (ctypes.c_float * (n * hd))()
    tel = FlashTelemetry()
    rc = _lib().esmc_flash_decode_batched(
        kv._handle, c_seqs, n, c_q, scale, c_out, ctypes.byref(tel)
    )
    check_status(rc, "esmc_flash_decode_batched")
    out = [[float(c_out[i * hd + d]) for d in range(hd)] for i in range(n)]
    info: dict[str, float | int] = {
        "total_page_loads": int(tel.total_page_loads),
        "unshared_page_loads": int(tel.unshared_page_loads),
        "shared_prefix_pages": int(tel.shared_prefix_pages),
        "prefix_page_read_reduction_pct": float(tel.prefix_page_read_reduction_pct),
    }
    return out, info


def flash_decode_reference(
    kv: RadixPagedKVCache,
    seq_ids: Sequence[int],
    queries: Sequence[Sequence[float]],
    inv_sqrt_d: float | None = None,
) -> list[list[float]]:
    n = len(seq_ids)
    if n == 0 or len(queries) != n:
        raise ValueError("seq_ids and queries must be non-empty and equal length")
    hd = kv.head_dim
    scale = (1.0 / math.sqrt(hd)) if inv_sqrt_d is None else float(inv_sqrt_d)
    c_seqs = (ctypes.c_uint32 * n)(*seq_ids)
    c_q = _pack_queries(queries, hd)
    c_out = (ctypes.c_float * (n * hd))()
    rc = _lib().esmc_flash_decode_reference(kv._handle, c_seqs, n, c_q, scale, c_out)
    check_status(rc, "esmc_flash_decode_reference")
    return [[float(c_out[i * hd + d]) for d in range(hd)] for i in range(n)]
