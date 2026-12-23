"""Zero-dependency ctypes wrapper for the Zero-Copy Radix-Paged KV-Cache."""

from __future__ import annotations

import ctypes
from typing import Sequence

from .abi import check_status, load_library

_CONFIGURED = False


class KvStats(ctypes.Structure):
    _fields_ = [
        ("active_pages", ctypes.c_uint64),
        ("total_allocated_pages", ctypes.c_uint64),
        ("total_reclaimed_pages", ctypes.c_uint64),
        ("zero_copy_bytes_copied", ctypes.c_uint64),
        ("cow_bytes_copied", ctypes.c_uint64),
        ("active_sequences", ctypes.c_uint64),
    ]


def _ensure_kv_bindings() -> ctypes.CDLL:
    global _CONFIGURED
    lib = load_library()
    if not _CONFIGURED:
        c_void_p = ctypes.c_void_p
        lib.esmc_kv_pool_create.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(c_void_p),
        ]
        lib.esmc_kv_pool_create.restype = ctypes.c_int

        lib.esmc_kv_pool_destroy.argtypes = [c_void_p]
        lib.esmc_kv_pool_destroy.restype = None

        lib.esmc_kv_create_sequence.argtypes = [c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        lib.esmc_kv_create_sequence.restype = ctypes.c_int

        lib.esmc_kv_fork_sequence.argtypes = [
            c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.esmc_kv_fork_sequence.restype = ctypes.c_int

        lib.esmc_kv_release_sequence.argtypes = [c_void_p, ctypes.c_uint32]
        lib.esmc_kv_release_sequence.restype = ctypes.c_int

        lib.esmc_kv_append_token.argtypes = [
            c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.esmc_kv_append_token.restype = ctypes.c_int

        lib.esmc_kv_read_token.argtypes = [
            c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.esmc_kv_read_token.restype = ctypes.c_int

        lib.esmc_kv_apply_resampling.argtypes = [
            c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
        ]
        lib.esmc_kv_apply_resampling.restype = ctypes.c_int

        lib.esmc_kv_get_stats.argtypes = [c_void_p, ctypes.POINTER(KvStats)]
        lib.esmc_kv_get_stats.restype = ctypes.c_int

        lib.esmc_dot_score_scalar.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.esmc_dot_score_scalar.restype = ctypes.c_float

        lib.esmc_dot_score_simd.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.esmc_dot_score_simd.restype = ctypes.c_float
        _CONFIGURED = True
    return lib


def dot_score_simd(q: Sequence[float], k: Sequence[float]) -> float:
    if len(q) != len(k):
        raise ValueError("q and k must have equal length")
    n = len(q)
    lib = _ensure_kv_bindings()
    cq = (ctypes.c_float * n)(*q)
    ck = (ctypes.c_float * n)(*k)
    return float(lib.esmc_dot_score_simd(cq, ck, n))


class RadixPagedKVCache:
    def __init__(self, head_dim: int, tokens_per_page: int, max_pages: int) -> None:
        self._lib = _ensure_kv_bindings()
        self.head_dim = head_dim
        handle = ctypes.c_void_p()
        rc = self._lib.esmc_kv_pool_create(
            head_dim, tokens_per_page, max_pages, ctypes.byref(handle)
        )
        check_status(rc, "esmc_kv_pool_create")
        self._handle = handle

    def close(self) -> None:
        if self._handle:
            self._lib.esmc_kv_pool_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> RadixPagedKVCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def create_sequence(self) -> int:
        sid = ctypes.c_uint32(0)
        rc = self._lib.esmc_kv_create_sequence(self._handle, ctypes.byref(sid))
        check_status(rc, "esmc_kv_create_sequence")
        return int(sid.value)

    def fork_sequence(self, parent_seq_id: int) -> int:
        cid = ctypes.c_uint32(0)
        rc = self._lib.esmc_kv_fork_sequence(
            self._handle, parent_seq_id, ctypes.byref(cid)
        )
        check_status(rc, "esmc_kv_fork_sequence")
        return int(cid.value)

    def release_sequence(self, seq_id: int) -> None:
        rc = self._lib.esmc_kv_release_sequence(self._handle, seq_id)
        check_status(rc, "esmc_kv_release_sequence")

    def append_token(
        self, seq_id: int, k_vec: Sequence[float], v_vec: Sequence[float]
    ) -> None:
        if len(k_vec) != self.head_dim or len(v_vec) != self.head_dim:
            raise ValueError("k_vec and v_vec must match head_dim")
        ck = (ctypes.c_float * self.head_dim)(*k_vec)
        cv = (ctypes.c_float * self.head_dim)(*v_vec)
        rc = self._lib.esmc_kv_append_token(self._handle, seq_id, ck, cv)
        check_status(rc, "esmc_kv_append_token")

    def read_token(self, seq_id: int, token_idx: int) -> tuple[list[float], list[float]]:
        ck = (ctypes.c_float * self.head_dim)()
        cv = (ctypes.c_float * self.head_dim)()
        rc = self._lib.esmc_kv_read_token(self._handle, seq_id, token_idx, ck, cv)
        check_status(rc, "esmc_kv_read_token")
        return (
            [float(ck[i]) for i in range(self.head_dim)],
            [float(cv[i]) for i in range(self.head_dim)],
        )

    def apply_resampling(
        self, seq_ids: Sequence[int], ancestors: Sequence[int]
    ) -> None:
        n = len(seq_ids)
        if n == 0 or len(ancestors) != n:
            raise ValueError("seq_ids and ancestors must be non-empty and equal length")
        cs = (ctypes.c_uint32 * n)(*seq_ids)
        ca = (ctypes.c_uint32 * n)(*ancestors)
        rc = self._lib.esmc_kv_apply_resampling(self._handle, cs, ca, n)
        check_status(rc, "esmc_kv_apply_resampling")

    def stats(self) -> dict[str, int]:
        st = KvStats()
        rc = self._lib.esmc_kv_get_stats(self._handle, ctypes.byref(st))
        check_status(rc, "esmc_kv_get_stats")
        return {
            "active_pages": int(st.active_pages),
            "total_allocated_pages": int(st.total_allocated_pages),
            "total_reclaimed_pages": int(st.total_reclaimed_pages),
            "zero_copy_bytes_copied": int(st.zero_copy_bytes_copied),
            "cow_bytes_copied": int(st.cow_bytes_copied),
            "active_sequences": int(st.active_sequences),
        }
