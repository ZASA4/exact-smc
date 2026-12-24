"""Python ctypes bindings for 1.58-bit BitNet ternary (TQ1_0 / TQ2_0) kernels."""

from __future__ import annotations

import ctypes
from typing import Sequence

from .abi import check_status, load_library


class BlockTq20(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("qs", ctypes.c_uint8 * 64), ("d", ctypes.c_uint16)]


class BlockTq10(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("qs", ctypes.c_uint8 * 48), ("qh", ctypes.c_uint8 * 4), ("d", ctypes.c_uint16)]


_BOUND = False


def _lib() -> ctypes.CDLL:
    global _BOUND
    lib = load_library()
    if not _BOUND:
        lib.esmc_pack_tq2_0.argtypes = [ctypes.c_int8 * 256, ctypes.c_uint16, ctypes.POINTER(BlockTq20)]
        lib.esmc_pack_tq2_0.restype = ctypes.c_int
        lib.esmc_unpack_tq2_0.argtypes = [ctypes.POINTER(BlockTq20), ctypes.c_int8 * 256]
        lib.esmc_unpack_tq2_0.restype = None
        lib.esmc_pack_tq1_0.argtypes = [ctypes.c_int8 * 256, ctypes.c_uint16, ctypes.POINTER(BlockTq10)]
        lib.esmc_pack_tq1_0.restype = ctypes.c_int
        lib.esmc_unpack_tq1_0.argtypes = [ctypes.POINTER(BlockTq10), ctypes.c_int8 * 256]
        lib.esmc_unpack_tq1_0.restype = None
        lib.esmc_gemv_tq2_0_lut_mt.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t, ctypes.c_size_t,
        ]
        lib.esmc_gemv_tq2_0_lut_mt.restype = ctypes.c_int
        lib.esmc_gemv_tq1_0_lut_mt.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t, ctypes.c_size_t,
        ]
        lib.esmc_gemv_tq1_0_lut_mt.restype = ctypes.c_int
        _BOUND = True
    return lib


def pack_tq2_0(trits: Sequence[int], d_f16: int) -> BlockTq20:
    if len(trits) != 256:
        raise ValueError("expected 256 trits")
    arr = (ctypes.c_int8 * 256)(*trits)
    blk = BlockTq20()
    check_status(_lib().esmc_pack_tq2_0(arr, d_f16, ctypes.byref(blk)), "esmc_pack_tq2_0")
    return blk


def unpack_tq2_0(blk: BlockTq20) -> list[int]:
    out = (ctypes.c_int8 * 256)()
    _lib().esmc_unpack_tq2_0(ctypes.byref(blk), out)
    return [int(out[i]) for i in range(256)]


def pack_tq1_0(trits: Sequence[int], d_f16: int) -> BlockTq10:
    if len(trits) != 256:
        raise ValueError("expected 256 trits")
    arr = (ctypes.c_int8 * 256)(*trits)
    blk = BlockTq10()
    check_status(_lib().esmc_pack_tq1_0(arr, d_f16, ctypes.byref(blk)), "esmc_pack_tq1_0")
    return blk


def unpack_tq1_0(blk: BlockTq10) -> list[int]:
    out = (ctypes.c_int8 * 256)()
    _lib().esmc_unpack_tq1_0(ctypes.byref(blk), out)
    return [int(out[i]) for i in range(256)]


def tq1_0_compression_vs_fp32() -> float:
    return (256.0 * 4.0) / float(ctypes.sizeof(BlockTq10))


def gemv_tq2_0(weights: bytes, x: Sequence[float], rows: int, cols: int) -> list[float]:
    cx = (ctypes.c_float * cols)(*x)
    cy = (ctypes.c_float * rows)()
    check_status(_lib().esmc_gemv_tq2_0_lut_mt(weights, cx, cy, rows, cols), "esmc_gemv_tq2_0_lut_mt")
    return [float(cy[i]) for i in range(rows)]


def gemv_tq1_0(weights: bytes, x: Sequence[float], rows: int, cols: int) -> list[float]:
    cx = (ctypes.c_float * cols)(*x)
    cy = (ctypes.c_float * rows)()
    check_status(_lib().esmc_gemv_tq1_0_lut_mt(weights, cx, cy, rows, cols), "esmc_gemv_tq1_0_lut_mt")
    return [float(cy[i]) for i in range(rows)]
