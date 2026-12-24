"""Python ctypes wrapper for FIPS SHA-256 Merkle-DAG PCEC certificates."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Sequence

from .abi import check_status, load_library

DEFAULT_HMAC_KEY = b"exact-smc-pcec-default-v1"


class PcecStruct(ctypes.Structure):
    _fields_ = [
        ("gguf_header_sha256", ctypes.c_uint8 * 32),
        ("semantic_policy_sha256", ctypes.c_uint8 * 32),
        ("smc_config_hash", ctypes.c_uint8 * 32),
        ("ess_resampling_trace_hash", ctypes.c_uint8 * 32),
        ("output_token_ids_hash", ctypes.c_uint8 * 32),
        ("lyapunov_state_hash", ctypes.c_uint8 * 32),
        ("merkle_root", ctypes.c_uint8 * 32),
        ("auth_tag", ctypes.c_uint8 * 32),
    ]


_BOUND = False


def _lib() -> ctypes.CDLL:
    global _BOUND
    lib = load_library()
    if not _BOUND:
        lib.esmc_sha256.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8 * 32]
        lib.esmc_sha256.restype = ctypes.c_int

        lib.esmc_hmac_sha256.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint8 * 32,
        ]
        lib.esmc_hmac_sha256.restype = ctypes.c_int

        lib.esmc_pcec_build.argtypes = [
            (ctypes.c_uint8 * 32) * 6,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(PcecStruct),
        ]
        lib.esmc_pcec_build.restype = ctypes.c_int

        lib.esmc_pcec_verify.argtypes = [
            ctypes.POINTER(PcecStruct),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.esmc_pcec_verify.restype = ctypes.c_int

        lib.esmc_ed25519_keypair.argtypes = [
            ctypes.c_uint8 * 32, ctypes.c_uint8 * 32, ctypes.c_uint8 * 64
        ]
        lib.esmc_ed25519_keypair.restype = ctypes.c_int
        lib.esmc_ed25519_sign.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8 * 64, ctypes.c_uint8 * 64
        ]
        lib.esmc_ed25519_sign.restype = ctypes.c_int
        lib.esmc_ed25519_verify.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint8 * 32, ctypes.c_uint8 * 64
        ]
        lib.esmc_ed25519_verify.restype = ctypes.c_int
        lib.esmc_ed25519_verify_batch.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.esmc_ed25519_verify_batch.restype = ctypes.c_int
        lib.esmc_pcec_sign_ed25519.argtypes = [
            ctypes.POINTER(PcecStruct), ctypes.c_uint8 * 64, ctypes.c_uint8 * 64
        ]
        lib.esmc_pcec_sign_ed25519.restype = ctypes.c_int
        lib.esmc_pcec_verify_ed25519.argtypes = [
            ctypes.POINTER(PcecStruct), ctypes.c_uint8 * 32, ctypes.c_uint8 * 64
        ]
        lib.esmc_pcec_verify_ed25519.restype = ctypes.c_int
        _BOUND = True
    return lib


def sha256_bytes(data: bytes) -> bytes:
    out = (ctypes.c_uint8 * 32)()
    buf = ctypes.create_string_buffer(data, len(data)) if data else None
    check_status(_lib().esmc_sha256(buf, len(data), out), "esmc_sha256")
    return bytes(out)


def hmac_sha256_bytes(key: bytes, data: bytes) -> bytes:
    out = (ctypes.c_uint8 * 32)()
    kbuf = ctypes.create_string_buffer(key, len(key)) if key else None
    dbuf = ctypes.create_string_buffer(data, len(data)) if data else None
    check_status(
        _lib().esmc_hmac_sha256(kbuf, len(key), dbuf, len(data), out),
        "esmc_hmac_sha256",
    )
    return bytes(out)


def _field_names() -> tuple[str, ...]:
    return (
        "gguf_header_sha256",
        "semantic_policy_sha256",
        "smc_config_hash",
        "ess_resampling_trace_hash",
        "output_token_ids_hash",
        "lyapunov_state_hash",
        "merkle_root",
        "auth_tag",
    )


def build_pcec(leaves: Sequence[bytes], hmac_key: bytes = DEFAULT_HMAC_KEY) -> dict[str, str]:
    if len(leaves) != 6 or any(len(x) != 32 for x in leaves):
        raise ValueError("expected exactly 6 leaves of 32 bytes each")
    arr = ((ctypes.c_uint8 * 32) * 6)()
    for i, leaf in enumerate(leaves):
        ctypes.memmove(arr[i], leaf, 32)
    cert = PcecStruct()
    kbuf = ctypes.create_string_buffer(hmac_key, len(hmac_key)) if hmac_key else None
    check_status(
        _lib().esmc_pcec_build(arr, kbuf, len(hmac_key), ctypes.byref(cert)),
        "esmc_pcec_build",
    )
    return {name: bytes(getattr(cert, name)).hex() for name in _field_names()}


def _dict_to_struct(cert_dict: dict[str, str]) -> PcecStruct:
    cert = PcecStruct()
    for name in _field_names():
        raw = bytes.fromhex(cert_dict[name])
        if len(raw) != 32:
            raise ValueError(f"field {name} must decode to 32 bytes")
        ctypes.memmove(getattr(cert, name), raw, 32)
    return cert


def verify_pcec(cert_dict: dict[str, str], hmac_key: bytes = DEFAULT_HMAC_KEY) -> bool:
    try:
        cert = _dict_to_struct(cert_dict)
    except (KeyError, ValueError):
        return False
    kbuf = ctypes.create_string_buffer(hmac_key, len(hmac_key)) if hmac_key else None
    return bool(_lib().esmc_pcec_verify(ctypes.byref(cert), kbuf, len(hmac_key)))


def save_pcec(cert_dict: dict[str, str], path: str | Path) -> None:
    Path(path).write_text(json.dumps(cert_dict, indent=2) + "\n", encoding="utf-8")


def load_pcec(path: str | Path) -> dict[str, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("certificate JSON must be an object")
    return {str(k): str(v) for k, v in data.items()}


def ed25519_keypair(seed: bytes) -> tuple[bytes, bytes]:
    if len(seed) != 32:
        raise ValueError("seed must be 32 bytes")
    s, pk, sk = (ctypes.c_uint8 * 32)(), (ctypes.c_uint8 * 32)(), (ctypes.c_uint8 * 64)()
    ctypes.memmove(s, seed, 32)
    check_status(_lib().esmc_ed25519_keypair(s, pk, sk), "esmc_ed25519_keypair")
    return bytes(pk), bytes(sk)


def ed25519_sign(msg: bytes, sk: bytes) -> bytes:
    if len(sk) != 64:
        raise ValueError("sk must be 64 bytes")
    sk_b, sig = (ctypes.c_uint8 * 64)(), (ctypes.c_uint8 * 64)()
    ctypes.memmove(sk_b, sk, 64)
    mbuf = ctypes.create_string_buffer(msg, len(msg)) if msg else None
    check_status(_lib().esmc_ed25519_sign(mbuf, len(msg), sk_b, sig), "esmc_ed25519_sign")
    return bytes(sig)


def ed25519_verify(msg: bytes, pk: bytes, sig: bytes) -> bool:
    if len(pk) != 32 or len(sig) != 64:
        return False
    pk_b, sig_b = (ctypes.c_uint8 * 32)(), (ctypes.c_uint8 * 64)()
    ctypes.memmove(pk_b, pk, 32)
    ctypes.memmove(sig_b, sig, 64)
    mbuf = ctypes.create_string_buffer(msg, len(msg)) if msg else None
    return bool(_lib().esmc_ed25519_verify(mbuf, len(msg), pk_b, sig_b))


def ed25519_verify_batch(
    items: Sequence[tuple[bytes, bytes, bytes]],
) -> tuple[bool, int]:
    """Batch-verify (msg, pk, sig) tuples. Returns (all_valid, first_invalid_idx)."""
    count = len(items)
    if count == 0:
        return True, 0
    msg_bufs, pk_bufs, sig_bufs = [], [], []
    msg_ptrs = (ctypes.c_void_p * count)()
    msg_lens = (ctypes.c_size_t * count)()
    pk_ptrs = (ctypes.c_void_p * count)()
    sig_ptrs = (ctypes.c_void_p * count)()
    for i, (msg, pk, sig) in enumerate(items):
        if len(pk) != 32 or len(sig) != 64:
            return False, i
        mb = ctypes.create_string_buffer(msg, len(msg)) if msg else None
        pb = ctypes.create_string_buffer(pk, 32)
        sb = ctypes.create_string_buffer(sig, 64)
        msg_bufs.append(mb)
        pk_bufs.append(pb)
        sig_bufs.append(sb)
        msg_ptrs[i] = ctypes.cast(mb, ctypes.c_void_p) if mb else None
        msg_lens[i] = len(msg)
        pk_ptrs[i] = ctypes.cast(pb, ctypes.c_void_p)
        sig_ptrs[i] = ctypes.cast(sb, ctypes.c_void_p)
    first_bad = ctypes.c_size_t(count)
    ok = _lib().esmc_ed25519_verify_batch(
        msg_ptrs, msg_lens, pk_ptrs, sig_ptrs, count, ctypes.byref(first_bad)
    )
    return bool(ok), int(first_bad.value)


def verify_pcec_batch_ed25519(
    receipts: Sequence[tuple[dict[str, str], str, str]],
) -> tuple[bool, int]:
    items: list[tuple[bytes, bytes, bytes]] = []
    for i, (cert_dict, pk_hex, sig_hex) in enumerate(receipts):
        try:
            cert = _dict_to_struct(cert_dict)
            pk, sig = bytes.fromhex(pk_hex), bytes.fromhex(sig_hex)
        except (KeyError, ValueError):
            return False, i
        items.append((bytes(cert.merkle_root), pk, sig))
    return ed25519_verify_batch(items)


def sign_pcec_ed25519(cert_dict: dict[str, str], sk: bytes) -> str:
    cert = _dict_to_struct(cert_dict)
    sk_b, sig = (ctypes.c_uint8 * 64)(), (ctypes.c_uint8 * 64)()
    ctypes.memmove(sk_b, sk, 64)
    check_status(_lib().esmc_pcec_sign_ed25519(ctypes.byref(cert), sk_b, sig), "esmc_pcec_sign_ed25519")
    return bytes(sig).hex()


def verify_pcec_ed25519(cert_dict: dict[str, str], pk_hex: str, sig_hex: str) -> bool:
    try:
        cert = _dict_to_struct(cert_dict)
        pk, sig = bytes.fromhex(pk_hex), bytes.fromhex(sig_hex)
    except (KeyError, ValueError):
        return False
    if len(pk) != 32 or len(sig) != 64:
        return False
    pk_b, sig_b = (ctypes.c_uint8 * 32)(), (ctypes.c_uint8 * 64)()
    ctypes.memmove(pk_b, pk, 32)
    ctypes.memmove(sig_b, sig, 64)
    return bool(_lib().esmc_pcec_verify_ed25519(ctypes.byref(cert), pk_b, sig_b))
