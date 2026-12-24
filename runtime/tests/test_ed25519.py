"""Python tests for pure C++20 RFC 8032 Ed25519 PCEC attestation and /v1/verify."""

from __future__ import annotations

import json
import threading
import urllib.request

from exact_smc.pcec import (
    build_pcec,
    ed25519_keypair,
    ed25519_sign,
    ed25519_verify,
    sha256_bytes,
    sign_pcec_ed25519,
    verify_pcec_batch_ed25519,
    verify_pcec_ed25519,
)
from exact_smc.server import create_server


def test_ed25519_rfc8032_vector1() -> None:
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    exp_pk = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    exp_sig = bytes.fromhex(
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    pk, sk = ed25519_keypair(seed)
    assert pk == exp_pk
    sig = ed25519_sign(b"", sk)
    assert sig == exp_sig
    assert ed25519_verify(b"", pk, sig) is True
    assert ed25519_verify(b"x", pk, sig) is False


def test_pcec_ed25519_server_verify() -> None:
    seed = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
    pk, sk = ed25519_keypair(seed)
    leaves = [sha256_bytes(f"leaf-{i}".encode()) for i in range(6)]
    cert = build_pcec(leaves)
    sig_hex = sign_pcec_ed25519(cert, sk)
    assert verify_pcec_ed25519(cert, pk.hex(), sig_hex) is True

    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        for expect_valid, s in ((True, sig_hex), (False, "00" * 64)):
            body = json.dumps(
                {
                    "pcec_certificate": cert,
                    "ed25519_public_key": pk.hex(),
                    "ed25519_signature": s,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/verify",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            assert data["valid"] is expect_valid
    finally:
        srv.shutdown()
        srv.server_close()


def test_pcec_ed25519_batch16_verify() -> None:
    receipts = []
    for i in range(16):
        seed = bytes([(i * 13 + j) & 0xFF for j in range(32)])
        pk, sk = ed25519_keypair(seed)
        leaves = [sha256_bytes(f"batch-{i}-leaf-{k}".encode()) for k in range(6)]
        cert = build_pcec(leaves)
        sig_hex = sign_pcec_ed25519(cert, sk)
        receipts.append((cert, pk.hex(), sig_hex))
    ok, idx = verify_pcec_batch_ed25519(receipts)
    assert ok is True and idx == 16
    for victim in range(16):
        bad_list = list(receipts)
        c, p, s = bad_list[victim]
        raw = bytearray(bytes.fromhex(s))
        raw[victim] ^= 0x01
        bad_list[victim] = (c, p, bytes(raw).hex())
        ok_b, idx_b = verify_pcec_batch_ed25519(bad_list)
        assert ok_b is False and idx_b == victim
