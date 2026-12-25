"""Deterministic forensic replay envelope recording and verification."""

from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path

from .abi import check_status, load_library
from .pcec import PcecStruct as PcecCert


class ReplayEnvelope(ctypes.Structure):
    _fields_ = [
        ("seed", ctypes.c_uint64),
        ("vocab_size", ctypes.c_uint32),
        ("n_particles", ctypes.c_uint32),
        ("max_new_tokens", ctypes.c_uint32),
        ("prompt_len", ctypes.c_uint32),
        ("output_len", ctypes.c_uint32),
        ("gguf_header_sha256", ctypes.c_uint8 * 32),
        ("policy_sha256", ctypes.c_uint8 * 32),
        ("merkle_root", ctypes.c_uint8 * 32),
        ("ed25519_pub", ctypes.c_uint8 * 32),
        ("ed25519_sig", ctypes.c_uint8 * 64),
    ]


def _bind() -> ctypes.CDLL:
    lib = load_library()
    lib.esmc_replay_record.argtypes = [
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8 * 32, ctypes.c_uint8 * 32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t, ctypes.c_uint32,
        ctypes.c_uint8 * 64, ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(PcecCert), ctypes.POINTER(ReplayEnvelope),
    ]
    lib.esmc_replay_record.restype = ctypes.c_int
    lib.esmc_replay_verify_forensic.argtypes = [
        ctypes.POINTER(ReplayEnvelope), ctypes.POINTER(PcecCert),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.esmc_replay_verify_forensic.restype = ctypes.c_int
    return lib


def record_replay_envelope(
    seed: int, vocab_size: int, n_particles: int,
    gguf_header_sha256: bytes, policy_sha256: bytes,
    prompt_tokens: list[int], max_new_tokens: int,
    ed25519_sk: bytes,
) -> dict:
    lib = _bind()
    g_arr = (ctypes.c_uint8 * 32).from_buffer_copy(gguf_header_sha256)
    p_arr = (ctypes.c_uint8 * 32).from_buffer_copy(policy_sha256)
    sk_arr = (ctypes.c_uint8 * 64).from_buffer_copy(ed25519_sk)
    pr_arr = (ctypes.c_uint32 * max(1, len(prompt_tokens)))(*prompt_tokens) if prompt_tokens else None
    out_arr = (ctypes.c_uint32 * max_new_tokens)()
    cert = PcecCert()
    env = ReplayEnvelope()
    check_status(lib.esmc_replay_record(
        seed, vocab_size, n_particles, g_arr, p_arr, pr_arr, len(prompt_tokens),
        max_new_tokens, sk_arr, out_arr, ctypes.byref(cert), ctypes.byref(env),
    ), "esmc_replay_record")
    return {
        "seed": int(env.seed),
        "vocab_size": int(env.vocab_size),
        "n_particles": int(env.n_particles),
        "max_new_tokens": int(env.max_new_tokens),
        "prompt_tokens": list(prompt_tokens),
        "output_tokens": [int(out_arr[i]) for i in range(max_new_tokens)],
        "gguf_header_sha256": bytes(env.gguf_header_sha256).hex(),
        "policy_sha256": bytes(env.policy_sha256).hex(),
        "merkle_root": bytes(env.merkle_root).hex(),
        "ed25519_pub": bytes(env.ed25519_pub).hex(),
        "ed25519_sig": bytes(env.ed25519_sig).hex(),
        "pcec_leaves": {
            "gguf_header_sha256": bytes(cert.gguf_header_sha256).hex(),
            "semantic_policy_sha256": bytes(cert.semantic_policy_sha256).hex(),
            "smc_config_hash": bytes(cert.smc_config_hash).hex(),
            "ess_resampling_trace_hash": bytes(cert.ess_resampling_trace_hash).hex(),
            "output_token_ids_hash": bytes(cert.output_token_ids_hash).hex(),
            "lyapunov_state_hash": bytes(cert.lyapunov_state_hash).hex(),
            "merkle_root": bytes(cert.merkle_root).hex(),
            "auth_tag": bytes(cert.auth_tag).hex(),
        },
    }


def verify_replay_envelope(doc: dict) -> int:
    lib = _bind()
    leaves = doc["pcec_leaves"]
    cert = PcecCert()
    for field in (
        "gguf_header_sha256", "semantic_policy_sha256", "smc_config_hash",
        "ess_resampling_trace_hash", "output_token_ids_hash", "lyapunov_state_hash",
        "merkle_root", "auth_tag",
    ):
        raw = bytes.fromhex(leaves[field])
        ctypes.memmove(getattr(cert, field), raw, 32)
    env = ReplayEnvelope(
        seed=int(doc["seed"]),
        vocab_size=int(doc["vocab_size"]),
        n_particles=int(doc["n_particles"]),
        max_new_tokens=int(doc["max_new_tokens"]),
        prompt_len=len(doc["prompt_tokens"]),
        output_len=len(doc["output_tokens"]),
    )
    for field, size in (
        ("gguf_header_sha256", 32), ("policy_sha256", 32), ("merkle_root", 32),
        ("ed25519_pub", 32), ("ed25519_sig", 64),
    ):
        ctypes.memmove(getattr(env, field), bytes.fromhex(doc[field]), size)
    pt = doc["prompt_tokens"]
    ot = doc["output_tokens"]
    pr_arr = (ctypes.c_uint32 * max(1, len(pt)))(*pt) if pt else None
    ot_arr = (ctypes.c_uint32 * max(1, len(ot)))(*ot)
    return int(lib.esmc_replay_verify_forensic(ctypes.byref(env), ctypes.byref(cert), pr_arr, ot_arr))


def save_envelope(doc: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def default_policy_hash(policy: str = "json_schema_2020_12") -> bytes:
    return hashlib.sha256(policy.encode("utf-8")).digest()
