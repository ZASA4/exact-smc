"""End-to-end quantized GGUF Transformer decode parity tests in Python."""

from __future__ import annotations

import math
import struct
from pathlib import Path

from exact_smc.gguf import ESMC_GGML_F32, ESMC_GGML_Q8_0, GgufFile, fp32_to_fp16
from exact_smc.model import GGUFTransformer


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_tiny_llama_gguf(path: Path) -> None:
    vocab, hidden, ffn, layers, heads = 8, 32, 32, 1, 2
    tensors: list[tuple[str, list[int], int, bytes]] = []

    def f32_tensor(name: str, dims: list[int], scale: float, seed: int) -> None:
        elems = 1
        for d in dims:
            elems *= d
        data = struct.pack(
            f"<{elems}f", *[scale * math.sin((i + seed) * 0.25) for i in range(elems)]
        )
        tensors.append((name, dims, ESMC_GGML_F32, data))

    def q8_tensor(name: str, cols: int, rows: int, seed: int) -> None:
        blocks = (cols // 32) * rows
        d = fp32_to_fp16(0.02)
        raw = bytearray()
        for b in range(blocks):
            raw += struct.pack("<H", d)
            raw += bytes([((b + j + seed) % 11 - 5) & 0xFF for j in range(32)])
        tensors.append((name, [cols, rows], ESMC_GGML_Q8_0, bytes(raw)))

    f32_tensor("token_embd.weight", [hidden, vocab], 0.2, 1)
    f32_tensor("output_norm.weight", [hidden], 1.0, 2)
    q8_tensor("output.weight", hidden, vocab, 3)
    f32_tensor("blk.0.attn_norm.weight", [hidden], 1.0, 4)
    q8_tensor("blk.0.attn_q.weight", hidden, hidden, 5)
    q8_tensor("blk.0.attn_k.weight", hidden, hidden, 6)
    q8_tensor("blk.0.attn_v.weight", hidden, hidden, 7)
    q8_tensor("blk.0.attn_output.weight", hidden, hidden, 8)
    f32_tensor("blk.0.ffn_norm.weight", [hidden], 1.0, 9)
    q8_tensor("blk.0.ffn_gate.weight", hidden, ffn, 10)
    q8_tensor("blk.0.ffn_up.weight", hidden, ffn, 11)
    f32_tensor("blk.0.ffn_down.weight", [ffn, hidden], 0.05, 12)

    buf = bytearray()
    buf += struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 6)
    for key, val in [
        ("llama.embedding_length", hidden),
        ("llama.feed_forward_length", ffn),
        ("llama.block_count", layers),
        ("llama.attention.head_count", heads),
        ("llama.attention.head_count_kv", heads),
        ("llama.vocab_size", vocab),
    ]:
        buf += _pack_str(key) + struct.pack("<II", 4, val)

    offset = 0
    for name, dims, ttype, data in tensors:
        buf += _pack_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ttype, offset)
        offset += len(data)
    while len(buf) % 32 != 0:
        buf.append(0)
    for _, _, _, data in tensors:
        buf += data
    path.write_bytes(bytes(buf))


def test_transformer_zero_copy_fork_parity(tmp_path: Path) -> None:
    model_path = tmp_path / "tiny_llama.gguf"
    write_tiny_llama_gguf(model_path)
    with GgufFile(str(model_path)) as gguf, GGUFTransformer(gguf, 4, 32) as model:
        s0 = model.create_seq()
        model.decode_step(s0, 1, 0)
        model.decode_step(s0, 3, 1)
        s1 = model.fork_seq(s0)
        logits_fork = model.decode_step(s1, 5, 2)

        s_ref = model.create_seq()
        model.decode_step(s_ref, 1, 0)
        model.decode_step(s_ref, 3, 1)
        logits_ref = model.decode_step(s_ref, 5, 2)

        max_err = max(abs(a - b) for a, b in zip(logits_fork, logits_ref))
        assert max_err <= 1e-4
        assert model.kv_stats()["zero_copy_bytes_copied"] == 0
        for sid in (s0, s1, s_ref):
            model.release_seq(sid)
        assert model.kv_stats()["active_pages"] == 0
