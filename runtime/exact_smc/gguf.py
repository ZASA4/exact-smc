"""Zero-dependency ctypes wrapper for the zero-copy mmap GGUF v3 parser."""

from __future__ import annotations

import ctypes
from typing import Sequence

from .abi import check_status, load_library

ESMC_GGML_F32 = 0
ESMC_GGML_F16 = 1
ESMC_GGML_Q4_0 = 2
ESMC_GGML_Q8_0 = 8

_CONFIGURED = False


class GgufTensorInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 128),
        ("n_dims", ctypes.c_uint32),
        ("dims", ctypes.c_uint64 * 4),
        ("type", ctypes.c_int),
        ("offset", ctypes.c_uint64),
        ("byte_size", ctypes.c_uint64),
        ("data", ctypes.c_void_p),
    ]


def _ensure_gguf_bindings() -> ctypes.CDLL:
    global _CONFIGURED
    lib = load_library()
    if not _CONFIGURED:
        c_vp = ctypes.c_void_p
        lib.esmc_gguf_open_mmap.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(c_vp),
        ]
        lib.esmc_gguf_open_mmap.restype = ctypes.c_int
        lib.esmc_gguf_close.argtypes = [c_vp]
        lib.esmc_gguf_close.restype = None
        lib.esmc_gguf_version.argtypes = [c_vp]
        lib.esmc_gguf_version.restype = ctypes.c_uint32
        lib.esmc_gguf_tensor_count.argtypes = [c_vp]
        lib.esmc_gguf_tensor_count.restype = ctypes.c_uint64
        lib.esmc_gguf_kv_count.argtypes = [c_vp]
        lib.esmc_gguf_kv_count.restype = ctypes.c_uint64
        lib.esmc_gguf_get_u32.argtypes = [
            c_vp, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32)
        ]
        lib.esmc_gguf_get_u32.restype = ctypes.c_int
        lib.esmc_gguf_get_f32.argtypes = [
            c_vp, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float)
        ]
        lib.esmc_gguf_get_f32.restype = ctypes.c_int
        lib.esmc_gguf_get_str.argtypes = [
            c_vp, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t
        ]
        lib.esmc_gguf_get_str.restype = ctypes.c_int
        lib.esmc_gguf_find_tensor.argtypes = [
            c_vp, ctypes.c_char_p, ctypes.POINTER(GgufTensorInfo)
        ]
        lib.esmc_gguf_find_tensor.restype = ctypes.c_int
        lib.esmc_gguf_tensor_at.argtypes = [
            c_vp, ctypes.c_uint64, ctypes.POINTER(GgufTensorInfo)
        ]
        lib.esmc_gguf_tensor_at.restype = ctypes.c_int
        lib.esmc_fp32_to_fp16.argtypes = [ctypes.c_float]
        lib.esmc_fp32_to_fp16.restype = ctypes.c_uint16
        lib.esmc_gemv_q8_0_simd.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        lib.esmc_gemv_q8_0_simd.restype = ctypes.c_int
        _CONFIGURED = True
    return lib


class GgufFile:
    def __init__(self, path: str, use_nocache: bool = False) -> None:
        self._handle = ctypes.c_void_p()
        self._lib = _ensure_gguf_bindings()
        h = ctypes.c_void_p()
        rc = self._lib.esmc_gguf_open_mmap(
            path.encode("utf-8"), 1 if use_nocache else 0, ctypes.byref(h)
        )
        check_status(rc, "esmc_gguf_open_mmap")
        self._handle = h

    @property
    def handle(self) -> ctypes.c_void_p:
        return self._handle

    @property
    def version(self) -> int:
        return int(self._lib.esmc_gguf_version(self._handle))

    @property
    def tensor_count(self) -> int:
        return int(self._lib.esmc_gguf_tensor_count(self._handle))

    @property
    def kv_count(self) -> int:
        return int(self._lib.esmc_gguf_kv_count(self._handle))

    def get_u32(self, key: str) -> int:
        val = ctypes.c_uint32(0)
        check_status(
            self._lib.esmc_gguf_get_u32(self._handle, key.encode("utf-8"), ctypes.byref(val)),
            f"esmc_gguf_get_u32({key})",
        )
        return int(val.value)

    def get_f32(self, key: str) -> float:
        val = ctypes.c_float(0.0)
        check_status(
            self._lib.esmc_gguf_get_f32(self._handle, key.encode("utf-8"), ctypes.byref(val)),
            f"esmc_gguf_get_f32({key})",
        )
        return float(val.value)

    def get_str(self, key: str, cap: int = 256) -> str:
        buf = ctypes.create_string_buffer(cap)
        check_status(
            self._lib.esmc_gguf_get_str(self._handle, key.encode("utf-8"), buf, cap),
            f"esmc_gguf_get_str({key})",
        )
        return buf.value.decode("utf-8")

    def tensors(self) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for idx in range(self.tensor_count):
            info = GgufTensorInfo()
            check_status(
                self._lib.esmc_gguf_tensor_at(self._handle, idx, ctypes.byref(info)),
                "esmc_gguf_tensor_at",
            )
            out.append(
                {
                    "name": info.name.decode("utf-8"),
                    "dims": [int(info.dims[d]) for d in range(info.n_dims)],
                    "type": int(info.type),
                    "byte_size": int(info.byte_size),
                }
            )
        return out

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.esmc_gguf_close(handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> GgufFile:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def fp32_to_fp16(value: float) -> int:
    return int(_ensure_gguf_bindings().esmc_fp32_to_fp16(value))


def gemv_q8_0(weights: bytes, x: Sequence[float], rows: int, cols: int) -> list[float]:
    lib = _ensure_gguf_bindings()
    cx = (ctypes.c_float * cols)(*x)
    cy = (ctypes.c_float * rows)()
    check_status(lib.esmc_gemv_q8_0_simd(weights, cx, cy, rows, cols), "esmc_gemv_q8_0_simd")
    return [float(cy[r]) for r in range(rows)]
