"""End-to-end tests for the standalone zero-Python native CLI binary (build/exact-smc)."""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import subprocess
import tempfile

from exact_smc.pcec import build_pcec, ed25519_keypair, sign_pcec_ed25519
from exact_smc.replay import record_replay_envelope

_BIN = pathlib.Path(__file__).resolve().parents[2] / "build" / "exact-smc"


def test_native_cli_all_subcommands() -> None:
    assert _BIN.is_file(), f"missing native binary {_BIN}"

    v = subprocess.run([str(_BIN), "--version"], check=True, capture_output=True, text=True)
    assert v.stdout.strip() == "exact-smc v1.0.0"

    caps = json.loads(subprocess.run([str(_BIN), "--hw-caps"], check=True, capture_output=True, text=True).stdout)
    assert "arch" in caps and "cores" in caps

    st = subprocess.run([str(_BIN), "--self-test"], check=True, capture_output=True, text=True)
    assert "[PASS]" in st.stdout

    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        # --inspect-gguf
        gpath = p / "mini.gguf"
        buf = bytearray(struct.pack("<IIQQ", 0x46554747, 3, 0, 0))
        while len(buf) % 32 != 0:
            buf.append(0)
        gpath.write_bytes(buf)
        insp = json.loads(subprocess.run([str(_BIN), "--inspect-gguf", str(gpath)], check=True, capture_output=True, text=True).stdout)
        assert insp["version"] == 3 and insp["tensors"] == 0

        # --verify-pcec (Ed25519)
        pk, sk = ed25519_keypair(bytes(range(32)))
        leaves = [hashlib.sha256(f"leaf-{i}".encode()).digest() for i in range(6)]
        cert = build_pcec(leaves)
        cert["ed25519_public_key"] = pk.hex()
        cert["ed25519_signature"] = sign_pcec_ed25519(cert, sk)
        cpath = p / "cert.json"
        cpath.write_text(json.dumps(cert), encoding="utf-8")
        vr = json.loads(subprocess.run([str(_BIN), "--verify-pcec", str(cpath)], check=True, capture_output=True, text=True).stdout)
        assert vr["valid"] is True

        # --replay
        env = record_replay_envelope(
            seed=99, vocab_size=512, n_particles=16,
            gguf_header_sha256=leaves[0], policy_sha256=leaves[1],
            prompt_tokens=[1, 3, 5], max_new_tokens=8, ed25519_sk=sk,
        )
        epath = p / "replay.json"
        epath.write_text(json.dumps(env), encoding="utf-8")
        rr = json.loads(subprocess.run([str(_BIN), "--replay", str(epath)], check=True, capture_output=True, text=True).stdout)
        assert rr["replay_ok"] is True
