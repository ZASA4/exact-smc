"""Parity tests for the Metal GPU / CPU fallback GEMV wrapper."""

from __future__ import annotations

import math
import struct

from exact_smc.metal import gemv_q4_0, gemv_q8_0, metal_available, metal_device_name


def _fp16_bytes(val: float) -> bytes:
    return struct.pack("<e", val)


def test_metal_device_info_and_parity() -> None:
    avail = metal_available()
    name = metal_device_name()
    assert isinstance(avail, bool)
    assert isinstance(name, str) and len(name) > 0

    rows, cols = 16, 64
    blocks = cols // 32
    d = 0.0625
    x = [math.sin(i * 0.13) for i in range(cols)]

    q8 = bytearray()
    q4 = bytearray()
    y_q8_ref: list[float] = []
    y_q4_ref: list[float] = []
    for r in range(rows):
        acc8 = 0.0
        acc4 = 0.0
        for b in range(blocks):
            q8.extend(_fp16_bytes(d))
            q4.extend(_fp16_bytes(d))
            for j in range(32):
                qv = ((r * 7 + b * 3 + j) % 15) - 7
                q8.append(qv & 0xFF)
                acc8 += d * qv * x[b * 32 + j]
            for j in range(16):
                lo = (r + b + j) & 0x0F
                hi = (r * 3 + b + 15 - j) & 0x0F
                q4.append((hi << 4) | lo)
                acc4 += d * (lo - 8) * x[b * 32 + j]
                acc4 += d * (hi - 8) * x[b * 32 + j + 16]
        y_q8_ref.append(acc8)
        y_q4_ref.append(acc4)

    y_q8_out = gemv_q8_0(bytes(q8), x, rows, cols)
    y_q4_out = gemv_q4_0(bytes(q4), x, rows, cols)
    for r in range(rows):
        assert abs(y_q8_out[r] - y_q8_ref[r]) <= 1e-3
        assert abs(y_q4_out[r] - y_q4_ref[r]) <= 1e-3
