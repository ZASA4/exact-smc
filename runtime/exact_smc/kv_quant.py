"""Zero-dependency ctypes wrapper for Q8_0/Q4_0 Quantized Radix-Paged KV-Cache."""

from __future__ import annotations

import ctypes
from typing import Sequence

from .abi import check_status, load_library

ESMC_KV_Q8_0 = 0
ESMC_KV_Q4_0 = 1

_CONFIGURED = False


class KvQuantStats(ctypes.Structure):
    _fields_ = [
        ("active_sink_pages", ctypes.c_uint64),
        ("active_quant_pages", ctypes.c_uint64),
        ("zero_copy_bytes_copied", ctypes.c_uint64),
        ("cow_bytes_copied", ctypes.c_uint64),
        ("active_sequences", ctypes.c_uint64),
        ("fp32_equivalent_bytes", ctypes.c_uint64),
        ("compressed_bytes", ctypes.c_uint64),
        ("compression_ratio", ctypes.c_double),
    ]


def _ensure_bindings() -> ctypes.CDLL:
    global _CONFIGURED
    lib = load_library()
    if not _CONFIGURED:
        c_vp = ctypes.c_void_p
        c_u32 = ctypes.c_uint32
        lib.esmc_kv_quant_pool_create.argtypes = [c_u32, c_u32, c_u32, c_u32, c_u32, ctypes.POINTER(c_vp)]
        lib.esmc_kv_quant_pool_create.restype = ctypes.c_int
        lib.esmc_kv_quant_pool_destroy.argtypes = [c_vp]
        lib.esmc_kv_quant_pool_destroy.restype = None
        lib.esmc_kv_quant_create_sequence.argtypes = [c_vp, ctypes.POINTER(c_u32)]
        lib.esmc_kv_quant_create_sequence.restype = ctypes.c_int
        lib.esmc_kv_quant_fork_sequence.argtypes = [c_vp, c_u32, ctypes.POINTER(c_u32)]
        lib.esmc_kv_quant_fork_sequence.restype = ctypes.c_int
        lib.esmc_kv_quant_release_sequence.argtypes = [c_vp, c_u32]
        lib.esmc_kv_quant_release_sequence.restype = ctypes.c_int
        lib.esmc_kv_quant_append_token.argtypes = [
            c_vp, c_u32, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)
        ]
        lib.esmc_kv_quant_append_token.restype = ctypes.c_int
        lib.esmc_kv_quant_read_token.argtypes = [
            c_vp, c_u32, c_u32, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)
        ]
        lib.esmc_kv_quant_read_token.restype = ctypes.c_int
        lib.esmc_kv_quant_apply_resampling.argtypes = [
            c_vp, ctypes.POINTER(c_u32), ctypes.POINTER(c_u32), c_u32
        ]
        lib.esmc_kv_quant_apply_resampling.restype = ctypes.c_int
        lib.esmc_kv_quant_get_stats.argtypes = [c_vp, ctypes.POINTER(KvQuantStats)]
        lib.esmc_kv_quant_get_stats.restype = ctypes.c_int
        lib.esmc_flash_decode_quant_kv.argtypes = [
            c_vp, ctypes.POINTER(c_u32), c_u32,
            ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.POINTER(ctypes.c_float),
        ]
        lib.esmc_flash_decode_quant_kv.restype = ctypes.c_int
        _CONFIGURED = True
    return lib


class QuantRadixPagedKVCache:
    def __init__(
        self,
        mode: int,
        head_dim: int,
        tokens_per_page: int = 16,
        sink_tokens: int = 4,
        max_pages: int = 1024,
    ) -> None:
        self._lib = _ensure_bindings()
        self.head_dim = head_dim
        self.mode = mode
        handle = ctypes.c_void_p()
        rc = self._lib.esmc_kv_quant_pool_create(
            mode, head_dim, tokens_per_page, sink_tokens, max_pages, ctypes.byref(handle)
        )
        check_status(rc, "esmc_kv_quant_pool_create")
        self._handle = handle

    def close(self) -> None:
        if self._handle:
            self._lib.esmc_kv_quant_pool_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> QuantRadixPagedKVCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def create_sequence(self) -> int:
        sid = ctypes.c_uint32(0)
        check_status(self._lib.esmc_kv_quant_create_sequence(self._handle, ctypes.byref(sid)), "create_seq")
        return int(sid.value)

    def fork_sequence(self, parent_seq_id: int) -> int:
        cid = ctypes.c_uint32(0)
        check_status(
            self._lib.esmc_kv_quant_fork_sequence(self._handle, parent_seq_id, ctypes.byref(cid)),
            "fork_seq",
        )
        return int(cid.value)

    def release_sequence(self, seq_id: int) -> None:
        check_status(self._lib.esmc_kv_quant_release_sequence(self._handle, seq_id), "release_seq")

    def append_token(self, seq_id: int, k_vec: Sequence[float], v_vec: Sequence[float]) -> None:
        ck = (ctypes.c_float * self.head_dim)(*k_vec)
        cv = (ctypes.c_float * self.head_dim)(*v_vec)
        check_status(self._lib.esmc_kv_quant_append_token(self._handle, seq_id, ck, cv), "append_token")

    def apply_resampling(self, seq_ids: Sequence[int], ancestors: Sequence[int]) -> None:
        n = len(seq_ids)
        cs = (ctypes.c_uint32 * n)(*seq_ids)
        ca = (ctypes.c_uint32 * n)(*ancestors)
        check_status(self._lib.esmc_kv_quant_apply_resampling(self._handle, cs, ca, n), "apply_resampling")

    def flash_decode(self, seq_ids: Sequence[int], queries: Sequence[float], inv_sqrt_d: float) -> list[float]:
        n = len(seq_ids)
        cs = (ctypes.c_uint32 * n)(*seq_ids)
        cq = (ctypes.c_float * (n * self.head_dim))(*queries)
        co = (ctypes.c_float * (n * self.head_dim))()
        check_status(
            self._lib.esmc_flash_decode_quant_kv(self._handle, cs, n, cq, inv_sqrt_d, co),
            "flash_decode_quant_kv",
        )
        return [float(co[i]) for i in range(n * self.head_dim)]

    def stats(self) -> dict[str, int | float]:
        st = KvQuantStats()
        check_status(self._lib.esmc_kv_quant_get_stats(self._handle, ctypes.byref(st)), "get_stats")
        return {
            "active_sink_pages": int(st.active_sink_pages),
            "active_quant_pages": int(st.active_quant_pages),
            "zero_copy_bytes_copied": int(st.zero_copy_bytes_copied),
            "cow_bytes_copied": int(st.cow_bytes_copied),
            "active_sequences": int(st.active_sequences),
            "fp32_equivalent_bytes": int(st.fp32_equivalent_bytes),
            "compressed_bytes": int(st.compressed_bytes),
            "compression_ratio": float(st.compression_ratio),
        }
