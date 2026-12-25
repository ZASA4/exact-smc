"""Full-stack v1.0.0 sign-off suite: C11 ABI, zero-malloc, native CLI, GGUF, HTTP/SSE, batch Ed25519, replay."""

from __future__ import annotations

import concurrent.futures
import json
import struct
import subprocess
import threading
import urllib.request
from pathlib import Path

from exact_smc.cli import main as cli_main
from exact_smc.pcec import ed25519_keypair, sign_pcec_ed25519
from exact_smc.replay import record_replay_envelope
from exact_smc.server import create_server

_ROOT = Path(__file__).resolve().parents[2]
_BUILD = _ROOT / "build"


def _gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_mixed_quant_gguf(path: Path) -> None:
    """Builds a valid GGUF v3 file with Q4_K (12), Q6_K (14), and IQ4_XS (23) tensors + BPE vocab."""
    tokens = ["<s>", "</s>", "hello", " ", "world", "{", "}", "ok"]
    kv = bytearray()
    kv += _gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str("llama")
    kv += _gguf_str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens))
    for tok in tokens:
        kv += _gguf_str(tok)
    kv += _gguf_str("tokenizer.ggml.bos_token_id") + struct.pack("<II", 4, 0)
    kv += _gguf_str("tokenizer.ggml.eos_token_id") + struct.pack("<II", 4, 1)

    # 256 elements per block: Q4_K=144B, Q6_K=210B, IQ4_XS=136B (offsets 32B aligned).
    t_info = bytearray()
    t_info += _gguf_str("blk.0.attn_q.weight") + struct.pack("<IQ", 1, 256) + struct.pack("<IQ", 12, 0)
    t_info += _gguf_str("blk.0.attn_k.weight") + struct.pack("<IQ", 1, 256) + struct.pack("<IQ", 14, 160)
    t_info += _gguf_str("blk.0.ffn_gate.weight") + struct.pack("<IQ", 1, 256) + struct.pack("<IQ", 23, 384)

    blob = bytearray(struct.pack("<IIQQ", 0x46554747, 3, 3, 4))
    blob += kv + t_info
    while len(blob) % 32 != 0:
        blob.append(0)
    data = bytearray(384 + 136)
    struct.pack_into("<H", data, 0, 0x3C00)
    struct.pack_into("<H", data, 160 + 208, 0x3C00)
    struct.pack_into("<H", data, 384, 0x3C00)
    blob += data
    path.write_bytes(bytes(blob))


def _post_json(url: str, payload: dict) -> tuple[int, dict, dict]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8")), dict(resp.headers)


def _post_sse(url: str, payload: dict) -> tuple[int, str, dict]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, resp.read().decode("utf-8"), dict(resp.headers)


def test_full_stack_production_signoff(tmp_path: Path) -> None:
    # 1. Pure C11 ABI + Zero-Malloc proof + Native CLI checks.
    assert (_BUILD / "test_c11_abi").is_file()
    assert (_BUILD / "test_zero_malloc").is_file()
    native = _BUILD / "exact-smc"
    assert native.is_file()

    subprocess.run([str(_BUILD / "test_c11_abi")], check=True, capture_output=True, text=True)
    zm = subprocess.run([str(_BUILD / "test_zero_malloc")], check=True, capture_output=True, text=True)
    assert "hot_decode_heap_allocs=0" in zm.stdout

    ver = subprocess.run([str(native), "--version"], check=True, capture_output=True, text=True)
    assert ver.stdout.strip() == "exact-smc v1.0.0"
    caps = json.loads(subprocess.run([str(native), "--hw-caps"], check=True, capture_output=True, text=True).stdout)
    assert "arch" in caps and "cores" in caps
    st = subprocess.run([str(native), "--self-test"], check=True, capture_output=True, text=True)
    assert "[PASS]" in st.stdout

    # 2. Synthetic mixed-quant GGUF v3 (Q4_K, Q6_K, IQ4_XS) end-to-end pipeline + dual verification + replay.
    model_path = tmp_path / "mixed_q4k_q6k_iq4xs.gguf"
    cert_path = tmp_path / "receipt.json"
    _build_mixed_quant_gguf(model_path)

    rc = cli_main([
        "--run-gguf", str(model_path),
        "--prompt", "hello world",
        "--max-tokens", "8",
        "--particles", "8",
        "--grammar", "json",
        "--cert-out", str(cert_path),
    ])
    assert rc == 0
    receipt = json.loads(cert_path.read_text(encoding="utf-8"))
    for qt in ("Q4_K", "Q6_K", "IQ4_XS"):
        assert qt in receipt["quant_types"], f"missing {qt} in {receipt['quant_types']}"
    assert receipt["semantic_violations"] == 0

    # Verify via BOTH Python CLI and zero-Python native binary.
    assert cli_main(["--verify-cert", str(cert_path)]) == 0
    nver = json.loads(subprocess.run([str(native), "--verify-pcec", str(cert_path)], check=True, capture_output=True, text=True).stdout)
    assert nver["valid"] is True

    # Verify bit-exact deterministic forensic replay via native CLI.
    pk, sk = ed25519_keypair(bytes(range(32)))
    env = record_replay_envelope(
        seed=2026, vocab_size=512, n_particles=16,
        gguf_header_sha256=bytes.fromhex(receipt["pcec_certificate"]["gguf_header_sha256"]),
        policy_sha256=bytes.fromhex(receipt["pcec_certificate"]["semantic_policy_sha256"]),
        prompt_tokens=[1, 2, 3, 4], max_new_tokens=8, ed25519_sk=sk,
    )
    epath = tmp_path / "replay_env.json"
    epath.write_text(json.dumps(env), encoding="utf-8")
    rres = json.loads(subprocess.run([str(native), "--replay", str(epath)], check=True, capture_output=True, text=True).stdout)
    assert rres["replay_ok"] is True

    # 3. Hardened HTTP server: 12 concurrent requests (JSON + SSE + json_schema + tools) + batch Ed25519 + Prometheus.
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    schema = {
        "type": "object",
        "required": ["action", "count"],
        "additionalProperties": False,
        "properties": {
            "action": {"type": "string", "enum": ["calc", "search"]},
            "count": {"type": "integer", "minimum": 1, "maximum": 10},
        },
    }

    def run_req(idx: int) -> dict:
        mode = idx % 3
        if mode == 0:
            code, data, hdrs = _post_json(f"{base}/v1/chat/completions", {
                "model": "exact-smc-v1",
                "messages": [{"role": "user", "content": f"schema {idx}"}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "op", "schema": schema}},
                "seed": 100 + idx,
            })
            assert code == 200 and "X-ExactSMC-Merkle-Root" in hdrs
            obj = json.loads(data["choices"][0]["message"]["content"])
            assert obj["action"] in ("calc", "search") and 1 <= obj["count"] <= 10
            cert = data["pcec_certificate"]
        elif mode == 1:
            code, data, hdrs = _post_json(f"{base}/v1/chat/completions", {
                "model": "exact-smc-v1",
                "messages": [{"role": "user", "content": f"tool {idx}"}],
                "tools": [{"type": "function", "function": {"name": "calc"}}],
                "seed": 200 + idx,
            })
            assert code == 200 and "X-ExactSMC-Merkle-Root" in hdrs
            cert = data["pcec_certificate"]
        else:
            code, sse_body, hdrs = _post_sse(f"{base}/v1/chat/completions", {
                "model": "exact-smc-v1",
                "messages": [{"role": "user", "content": f"stream {idx}"}],
                "stream": True,
                "seed": 300 + idx,
            })
            assert code == 200 and "data: [DONE]" in sse_body and "X-ExactSMC-Merkle-Root" in hdrs
            cert_line = [ln for ln in sse_body.splitlines() if ln.startswith("data: {")][-1]
            chunk = json.loads(cert_line[6:])
            cert = chunk["pcec_certificate"]
        sig = sign_pcec_ed25519(cert, sk)
        return {"pcec_certificate": cert, "ed25519_public_key": pk.hex(), "ed25519_signature": sig}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            batch_items = list(ex.map(run_req, range(12)))
        assert len(batch_items) == 12

        # Batch verify all 12 Ed25519 PCEC receipts.
        rc_b, vb, _ = _post_json(f"{base}/v1/verify-batch", {"receipts": batch_items})
        assert rc_b == 200 and vb["valid"] is True and vb["count"] == 12

        # 1-bit tamper rejection inside batch.
        tampered_items = list(batch_items)
        t_sig = tampered_items[7]["ed25519_signature"]
        tampered_items[7] = dict(tampered_items[7], ed25519_signature=t_sig[:-2] + f"{int(t_sig[-2:], 16) ^ 1:02x}")
        rc_t, vt, _ = _post_json(f"{base}/v1/verify-batch", {"receipts": tampered_items})
        assert rc_t == 200 and vt["valid"] is False and vt["first_invalid_index"] == 7

        # Prometheus /metrics check.
        with urllib.request.urlopen(f"{base}/metrics", timeout=5) as mresp:
            mtext = mresp.read().decode("utf-8")
            assert mresp.status == 200 and "exact_smc_" in mtext
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)
        assert not th.is_alive()
