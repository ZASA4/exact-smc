"""Round-trip tests for the native GGUF BPE tokenizer and semantic vocab compiler."""

from __future__ import annotations

import struct
from pathlib import Path

from exact_smc.gguf import GgufFile
from exact_smc.semantic import IncrementalSemanticVerifier, PersistentEnv, live_env_nodes
from exact_smc.tokenizer import GgufTokenizer


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_tok_gguf(path: Path) -> None:
    tokens = [
        "<unk>", "<s>", "</s>", "l", "e", "t", " ", "h", "i",
        "le", "let", "hi", "tool:safe", "tool:blocked", ":", "int", "=", "42", ";",
    ]
    merges = ["l e", "le t", "h i"]
    buf = bytearray()
    buf.extend(struct.pack("<IIQQ", 0x46554747, 3, 0, 4))

    buf.extend(_pack_str("tokenizer.ggml.tokens"))
    buf.extend(struct.pack("<IIQ", 9, 8, len(tokens)))
    for t in tokens:
        buf.extend(_pack_str(t))

    buf.extend(_pack_str("tokenizer.ggml.merges"))
    buf.extend(struct.pack("<IIQ", 9, 8, len(merges)))
    for m in merges:
        buf.extend(_pack_str(m))

    buf.extend(_pack_str("tokenizer.ggml.bos_token_id"))
    buf.extend(struct.pack("<II", 4, 1))
    buf.extend(_pack_str("tokenizer.ggml.eos_token_id"))
    buf.extend(struct.pack("<II", 4, 2))
    while len(buf) % 32 != 0:
        buf.append(0)
    path.write_bytes(bytes(buf))


def test_tokenizer_roundtrip_and_sem_vocab(tmp_path: Path) -> None:
    p = tmp_path / "tok.gguf"
    write_tok_gguf(p)
    with GgufFile(str(p)) as g, GgufTokenizer(g) as tok:
        assert tok.vocab_size == 19
        assert tok.bos_id == 1
        assert tok.eos_id == 2
        ids = tok.encode("let hi")
        assert ids == [10, 6, 11]
        assert tok.decode(ids) == "let hi"

        sv = tok.build_sem_vocab()
        assert len(sv) == 19
        with PersistentEnv() as env:
            env.allow_tool("safe")
            with IncrementalSemanticVerifier(sv, initial_env=env) as sem:
                bm = sem.compile_bitmask()[0]
                assert ((bm >> 12) & 1) == 1
                assert ((bm >> 13) & 1) == 0
    assert live_env_nodes() == 0
