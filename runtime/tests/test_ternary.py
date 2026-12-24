"""Python tests for 1.58-bit BitNet ternary (TQ1_0 / TQ2_0) packing and LUT GEMV."""

from __future__ import annotations

import ctypes

from exact_smc.gguf import fp32_to_fp16
from exact_smc.ternary import (
    BlockTq10,
    BlockTq20,
    gemv_tq1_0,
    gemv_tq2_0,
    pack_tq1_0,
    pack_tq2_0,
    tq1_0_compression_vs_fp32,
    unpack_tq1_0,
    unpack_tq2_0,
)


def test_ternary_block_sizes_and_roundtrip() -> None:
    assert ctypes.sizeof(BlockTq20) == 66
    assert ctypes.sizeof(BlockTq10) == 54
    assert tq1_0_compression_vs_fp32() >= 15.0

    trits = [(i % 3) - 1 for i in range(256)]
    d = fp32_to_fp16(0.25)
    b2 = pack_tq2_0(trits, d)
    b1 = pack_tq1_0(trits, d)
    assert unpack_tq2_0(b2) == trits
    assert unpack_tq1_0(b1) == trits


def test_ternary_lut_gemv_parity() -> None:
    d = fp32_to_fp16(0.125)
    trits = [1 if (i % 3 == 0) else (-1 if i % 3 == 1 else 0) for i in range(256)]
    w2 = bytes(pack_tq2_0(trits, d))
    w1 = bytes(pack_tq1_0(trits, d))
    x = [0.5 * ((i % 5) - 2) for i in range(256)]
    ref = 0.125 * sum(t * xv for t, xv in zip(trits, x))
    y2 = gemv_tq2_0(w2, x, 1, 256)[0]
    y1 = gemv_tq1_0(w1, x, 1, 256)[0]
    assert abs(y2 - ref) <= 2e-4
    assert abs(y1 - ref) <= 2e-4
