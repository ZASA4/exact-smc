"""End-to-end test for unified --run-gguf CLI pipeline and Ed25519 PCEC verification."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from exact_smc.cli import main as cli_main


def _gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_synthetic_gguf(path: Path) -> None:
    tokens = ["<s>", "</s>", "hello", " ", "world", "{", "}", "ok"]
    kv = bytearray()
    # general.architecture = "llama"
    kv += _gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str("llama")
    # tokenizer.ggml.tokens array of strings (type 9, elem type 8)
    kv += _gguf_str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens))
    for tok in tokens:
        kv += _gguf_str(tok)
    kv += _gguf_str("tokenizer.ggml.bos_token_id") + struct.pack("<II", 4, 0)
    kv += _gguf_str("tokenizer.ggml.eos_token_id") + struct.pack("<II", 4, 1)

    # Mixed quant tensors: F32 (type 0, 32 floats) + Q8_0 (type 8, 1 block = 34 bytes)
    t_info = bytearray()
    t_info += _gguf_str("blk.0.attn_norm.weight") + struct.pack("<I", 1) + struct.pack("<Q", 32)
    t_info += struct.pack("<I", 0) + struct.pack("<Q", 0)
    t_info += _gguf_str("blk.0.attn_q.weight") + struct.pack("<I", 1) + struct.pack("<Q", 32)
    t_info += struct.pack("<I", 8) + struct.pack("<Q", 128)

    header = struct.pack("<IIQQ", 0x46554747, 3, 2, 4)
    blob = bytearray(header)
    blob += kv
    blob += t_info
    while len(blob) % 32 != 0:
        blob.append(0)
    data = bytearray(128 + 34)
    struct.pack_into("<H", data, 128, 0x3C00)
    blob += data
    path.write_bytes(bytes(blob))


def test_cli_run_gguf_and_verify_cert(tmp_path: Path, capsys: object) -> None:
    model_path = tmp_path / "mini.gguf"
    cert_path = tmp_path / "receipt.json"
    _build_synthetic_gguf(model_path)

    rc = cli_main(
        [
            "--run-gguf", str(model_path),
            "--prompt", "hello world",
            "--max-tokens", "8",
            "--particles", "8",
            "--grammar", "json",
            "--cert-out", str(cert_path),
        ]
    )
    assert rc == 0
    receipt = json.loads(cert_path.read_text(encoding="utf-8"))
    assert receipt["architecture"] == "llama"
    assert "Q8_0" in receipt["quant_types"]
    assert "F32" in receipt["quant_types"]
    assert receipt["semantic_violations"] == 0
    assert receipt["text"].startswith("{ok:") and receipt["text"].endswith("}")

    assert cli_main(["--verify-cert", str(cert_path)]) == 0

    # 1-bit tamper in Ed25519 signature MUST fail verification.
    tampered = json.loads(cert_path.read_text(encoding="utf-8"))
    sig = bytearray(bytes.fromhex(tampered["ed25519_signature"]))
    sig[0] ^= 0x01
    tampered["ed25519_signature"] = sig.hex()
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    assert cli_main(["--verify-cert", str(tampered_path)]) == 1
