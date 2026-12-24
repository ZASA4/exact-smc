"""Python check for UTF-8 RFC 3629 byte-level validator C ABI."""

from __future__ import annotations

import ctypes

from exact_smc.abi import load_library


class Utf8State(ctypes.Structure):
    _fields_ = [
        ("expected_cont", ctypes.c_uint8),
        ("min_cont", ctypes.c_uint8),
        ("max_cont", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
    ]


def test_utf8_arabic_and_surrogate_rejection() -> None:
    lib = load_library()
    lib.esmc_utf8_step_byte.argtypes = [ctypes.POINTER(Utf8State), ctypes.c_uint8]
    lib.esmc_utf8_step_byte.restype = ctypes.c_int

    st = Utf8State(0, 0x80, 0xBF, 0)
    for b in "مرحبا".encode("utf-8"):
        assert lib.esmc_utf8_step_byte(ctypes.byref(st), b) == 1
    assert st.expected_cont == 0

    # Reject UTF-16 surrogate ED A0 80.
    st2 = Utf8State(0, 0x80, 0xBF, 0)
    assert lib.esmc_utf8_step_byte(ctypes.byref(st2), 0xED) == 1
    assert lib.esmc_utf8_step_byte(ctypes.byref(st2), 0xA0) == 0
