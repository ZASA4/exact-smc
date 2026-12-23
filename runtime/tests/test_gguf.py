"""Tests for zero-copy mmap GGUF v3 parser and Q8_0 GEMV wrapper."""

from __future__ import annotations

import struct
from pathlib import Path

from exact_smc.gguf import ESMC_GGML_Q8_0, GgufFile, fp32_to_fp16, gemv_q8_0


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def test_gguf_mmap_and_q8_gemv(tmp_path: Path) -> None:
    scale_bits = fp32_to_fp16(0.5)
    q_bytes = struct.pack("<H", scale_bits) + bytes([2] * 32)
    buf = bytearray()
    buf += struct.pack("<IIQQ", 0x46554747, 3, 1, 2)
    buf += _pack_str("general.architecture") + struct.pack("<I", 8) + _pack_str("llama")
    buf += _pack_str("llama.block_count") + struct.pack("<II", 4, 2)
    buf += _pack_str("w.q8") + struct.pack("<IQQIQ", 2, 32, 1, ESMC_GGML_Q8_0, 0)
    while len(buf) % 32 != 0:
        buf.append(0)
    buf += q_bytes

    gguf_path = tmp_path / "mini.gguf"
    gguf_path.write_bytes(bytes(buf))

    with GgufFile(str(gguf_path)) as g:
        assert g.version == 3
        assert g.kv_count == 2
        assert g.tensor_count == 1
        assert g.get_str("general.architecture") == "llama"
        assert g.get_u32("llama.block_count") == 2
        ts = g.tensors()
        assert ts[0]["name"] == "w.q8"
        assert ts[0]["dims"] == [32, 1]

    y = gemv_q8_0(q_bytes, [1.0] * 32, rows=1, cols=32)
    assert abs(y[0] - 32.0) < 1e-4
