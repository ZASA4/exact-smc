"""Zero-dependency ctypes bridge for the exact-smc C++20 hardware ABI."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

ESMC_OK = 0
ESMC_ERR_INVALID_ARG = 1
ESMC_ERR_OUT_OF_MEMORY = 2
ESMC_ERR_CAPACITY = 3
ESMC_ERR_NOT_FOUND = 4
ESMC_ERR_NUMERICAL = 5


class EsmcError(RuntimeError):
    """Raised when an exact-smc C ABI call returns a non-zero status."""

    def __init__(self, status: int, context: str) -> None:
        super().__init__(f"{context} failed with status={status}")
        self.status = status


class HwCaps(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("has_neon", ctypes.c_uint8),
        ("has_metal", ctypes.c_uint8),
        ("is_apple_silicon", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("unified_mem_bytes", ctypes.c_uint64),
        ("cache_line_bytes", ctypes.c_uint64),
        ("logical_cores", ctypes.c_uint32),
        ("arch_name", ctypes.c_char * 32),
    ]


_LIB_CACHE: ctypes.CDLL | None = None


def _default_lib_path() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    ext = "dylib" if sys.platform == "darwin" else "so"
    return repo_root / "build" / f"libexact_smc.{ext}"


def load_library(path: os.PathLike[str] | str | None = None) -> ctypes.CDLL:
    global _LIB_CACHE
    if path is None and _LIB_CACHE is not None:
        return _LIB_CACHE
    lib_path = Path(path) if path is not None else _default_lib_path()
    if not lib_path.exists():
        raise FileNotFoundError(f"exact-smc shared library not found: {lib_path}")
    lib = ctypes.CDLL(str(lib_path))
    lib.esmc_abi_version.argtypes = []
    lib.esmc_abi_version.restype = ctypes.c_uint32
    lib.esmc_query_hw_caps.argtypes = [ctypes.POINTER(HwCaps)]
    lib.esmc_query_hw_caps.restype = ctypes.c_int
    if path is None:
        _LIB_CACHE = lib
    return lib


def check_status(status: int, context: str) -> None:
    if status != ESMC_OK:
        raise EsmcError(status, context)


def abi_version() -> int:
    return int(load_library().esmc_abi_version())


def query_hw_caps() -> dict[str, int | bool | str]:
    caps = HwCaps()
    status = load_library().esmc_query_hw_caps(ctypes.byref(caps))
    check_status(status, "esmc_query_hw_caps")
    return {
        "abi_version": int(caps.abi_version),
        "has_neon": bool(caps.has_neon),
        "has_metal": bool(caps.has_metal),
        "is_apple_silicon": bool(caps.is_apple_silicon),
        "unified_mem_bytes": int(caps.unified_mem_bytes),
        "cache_line_bytes": int(caps.cache_line_bytes),
        "logical_cores": int(caps.logical_cores),
        "arch_name": caps.arch_name.decode("utf-8", errors="strict"),
    }
