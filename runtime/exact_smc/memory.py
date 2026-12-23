"""Zero-dependency ctypes wrapper for Lyapunov-stable dual-tier memory."""

from __future__ import annotations

import ctypes
from typing import Sequence

from .abi import check_status, load_library

_CONFIGURED = False


def _ensure_memory_bindings() -> ctypes.CDLL:
    global _CONFIGURED
    lib = load_library()
    if not _CONFIGURED:
        c_vp = ctypes.c_void_p
        lib.esmc_mem_create.argtypes = [
            ctypes.c_uint32, ctypes.c_double, ctypes.c_double, ctypes.POINTER(c_vp)
        ]
        lib.esmc_mem_create.restype = ctypes.c_int
        lib.esmc_mem_destroy.argtypes = [c_vp]
        lib.esmc_mem_destroy.restype = None
        lib.esmc_mem_put_fact.argtypes = [c_vp, ctypes.c_char_p, ctypes.c_char_p]
        lib.esmc_mem_put_fact.restype = ctypes.c_int
        lib.esmc_mem_get_fact.argtypes = [
            c_vp, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t
        ]
        lib.esmc_mem_get_fact.restype = ctypes.c_int
        lib.esmc_mem_delta_update_simd.argtypes = [
            c_vp, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)
        ]
        lib.esmc_mem_delta_update_simd.restype = ctypes.c_int
        lib.esmc_mem_delta_query_simd.argtypes = [
            c_vp, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)
        ]
        lib.esmc_mem_delta_query_simd.restype = ctypes.c_int
        lib.esmc_mem_frobenius_norm.argtypes = [c_vp]
        lib.esmc_mem_frobenius_norm.restype = ctypes.c_double
        lib.esmc_mem_step_count.argtypes = [c_vp]
        lib.esmc_mem_step_count.restype = ctypes.c_uint64
        _CONFIGURED = True
    return lib


class LyapunovFastState:
    def __init__(self, dim: int, alpha: float = 0.99, beta: float = 0.5) -> None:
        self._lib = _ensure_memory_bindings()
        self.dim = dim
        h = ctypes.c_void_p()
        check_status(
            self._lib.esmc_mem_create(dim, alpha, beta, ctypes.byref(h)),
            "esmc_mem_create",
        )
        self._handle = h

    def put_fact(self, key: str, value: str) -> None:
        check_status(
            self._lib.esmc_mem_put_fact(
                self._handle, key.encode("utf-8"), value.encode("utf-8")
            ),
            "esmc_mem_put_fact",
        )

    def get_fact(self, key: str, cap: int = 256) -> str:
        buf = ctypes.create_string_buffer(cap)
        check_status(
            self._lib.esmc_mem_get_fact(self._handle, key.encode("utf-8"), buf, cap),
            "esmc_mem_get_fact",
        )
        return buf.value.decode("utf-8")

    def delta_update(self, key_vec: Sequence[float], val_vec: Sequence[float]) -> None:
        if len(key_vec) != self.dim or len(val_vec) != self.dim:
            raise ValueError("vector length must match dim")
        ck = (ctypes.c_float * self.dim)(*key_vec)
        cv = (ctypes.c_float * self.dim)(*val_vec)
        check_status(
            self._lib.esmc_mem_delta_update_simd(self._handle, ck, cv),
            "esmc_mem_delta_update_simd",
        )

    def delta_query(self, query_vec: Sequence[float]) -> list[float]:
        if len(query_vec) != self.dim:
            raise ValueError("query_vec length must match dim")
        cq = (ctypes.c_float * self.dim)(*query_vec)
        co = (ctypes.c_float * self.dim)()
        check_status(
            self._lib.esmc_mem_delta_query_simd(self._handle, cq, co),
            "esmc_mem_delta_query_simd",
        )
        return [float(co[i]) for i in range(self.dim)]

    @property
    def frobenius_norm(self) -> float:
        return float(self._lib.esmc_mem_frobenius_norm(self._handle))

    @property
    def step_count(self) -> int:
        return int(self._lib.esmc_mem_step_count(self._handle))

    def close(self) -> None:
        if self._handle:
            self._lib.esmc_mem_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> LyapunovFastState:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
