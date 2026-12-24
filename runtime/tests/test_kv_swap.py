"""Python tests for SHA-256 verified NVMe Cold-Page KV Swap Tier."""

from __future__ import annotations

import ctypes
from pathlib import Path

from exact_smc.abi import load_library

ESMC_OK = 0
ESMC_ERR_CORRUPT = 6


def test_kv_swap_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    lib = load_library()
    lib.esmc_kv_swap_create.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)
    ]
    lib.esmc_kv_swap_create.restype = ctypes.c_int
    lib.esmc_kv_swap_destroy.argtypes = [ctypes.c_void_p]
    lib.esmc_kv_swap_evict.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    lib.esmc_kv_swap_evict.restype = ctypes.c_int
    lib.esmc_kv_swap_restore.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    lib.esmc_kv_swap_restore.restype = ctypes.c_int
    lib.esmc_kv_swap_file_offset.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64)
    ]
    lib.esmc_kv_swap_file_offset.restype = ctypes.c_int

    swap_file = tmp_path / "kv.swap"
    h = ctypes.c_void_p()
    assert lib.esmc_kv_swap_create(str(swap_file).encode(), 4096, 8, ctypes.byref(h)) == ESMC_OK
    try:
        payload = bytes([(i * 17 + 3) & 0xFF for i in range(4096)])
        assert lib.esmc_kv_swap_evict(h, 42, payload) == ESMC_OK
        out = ctypes.create_string_buffer(4096)
        assert lib.esmc_kv_swap_restore(h, 42, out) == ESMC_OK
        assert out.raw == payload

        # Flip 1 bit on disk and assert ESMC_ERR_CORRUPT.
        assert lib.esmc_kv_swap_evict(h, 99, payload) == ESMC_OK
        off = ctypes.c_uint64(0)
        assert lib.esmc_kv_swap_file_offset(h, 99, ctypes.byref(off)) == ESMC_OK
        with open(swap_file, "r+b") as f:
            f.seek(off.value + 123)
            b = f.read(1)
            f.seek(off.value + 123)
            f.write(bytes([b[0] ^ 0x01]))
        assert lib.esmc_kv_swap_restore(h, 99, out) == ESMC_ERR_CORRUPT
    finally:
        lib.esmc_kv_swap_destroy(h)
