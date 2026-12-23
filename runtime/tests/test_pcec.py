"""Tests for FIPS SHA-256, RFC 4231 HMAC-SHA256, and PCEC tamper detection."""

from __future__ import annotations

from pathlib import Path

from exact_smc.pcec import (
    build_pcec,
    hmac_sha256_bytes,
    load_pcec,
    save_pcec,
    sha256_bytes,
    verify_pcec,
)


def test_sha256_and_hmac_vectors() -> None:
    assert (
        sha256_bytes(b"abc").hex()
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    assert (
        hmac_sha256_bytes(b"Jefe", b"what do ya want for nothing?").hex()
        == "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    )


def test_pcec_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    leaves = [sha256_bytes(f"leaf-{i}".encode()) for i in range(6)]
    key = b"audit-key-123"
    cert = build_pcec(leaves, hmac_key=key)
    assert verify_pcec(cert, hmac_key=key) is True
    assert verify_pcec(cert, hmac_key=b"wrong") is False

    out_path = tmp_path / "cert.json"
    save_pcec(cert, out_path)
    loaded = load_pcec(out_path)
    assert verify_pcec(loaded, hmac_key=key) is True

    # Flip 1 bit in every field and assert rejection.
    for field in list(loaded.keys()):
        raw = bytearray(bytes.fromhex(loaded[field]))
        raw[0] ^= 0x01
        bad = dict(loaded)
        bad[field] = raw.hex()
        assert verify_pcec(bad, hmac_key=key) is False
