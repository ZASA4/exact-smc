"""Python ctypes wrapper for the Apple Metal GPU GEMV backend (with CPU fallback)."""

from __future__ import annotations

import ctypes

from .abi import check_status, load_library

_BOUND = False


def _lib() -> ctypes.CDLL:
    global _BOUND
    lib = load_library()
    if not _BOUND:
        lib.esmc_metal_available.argtypes = []
        lib.esmc_metal_available.restype = ctypes.c_int

        lib.esmc_metal_device_name.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.esmc_metal_device_name.restype = ctypes.c_int

        lib.esmc_metal_gemv_q8_0.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        lib.esmc_metal_gemv_q8_0.restype = ctypes.c_int

        lib.esmc_metal_gemv_q4_0.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        lib.esmc_metal_gemv_q4_0.restype = ctypes.c_int
        _BOUND = True
    return lib


def metal_available() -> bool:
    return bool(_lib().esmc_metal_available())


def metal_device_name() -> str:
    buf = ctypes.create_string_buffer(128)
    check_status(_lib().esmc_metal_device_name(buf, len(buf)), "esmc_metal_device_name")
    return buf.value.decode("utf-8", errors="replace")


def gemv_q8_0(weights: bytes, x: list[float], rows: int, cols: int) -> list[float]:
    w_buf = ctypes.create_string_buffer(weights, len(weights))
    x_arr = (ctypes.c_float * cols)(*x)
    y_arr = (ctypes.c_float * rows)()
    check_status(
        _lib().esmc_metal_gemv_q8_0(w_buf, x_arr, y_arr, rows, cols),
        "esmc_metal_gemv_q8_0",
    )
    return [float(y_arr[i]) for i in range(rows)]


def gemv_q4_0(weights: bytes, x: list[float], rows: int, cols: int) -> list[float]:
    w_buf = ctypes.create_string_buffer(weights, len(weights))
    x_arr = (ctypes.c_float * cols)(*x)
    y_arr = (ctypes.c_float * rows)()
    check_status(
        _lib().esmc_metal_gemv_q4_0(w_buf, x_arr, y_arr, rows, cols),
        "esmc_metal_gemv_q4_0",
    )
    return [float(y_arr[i]) for i in range(rows)]
