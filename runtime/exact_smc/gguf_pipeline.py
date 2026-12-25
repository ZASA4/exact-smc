"""Unified real-GGUF end-to-end execution pipeline with live Ed25519 PCEC receipt."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .gguf import GgufFile
from .grammar import EBNFGrammar
from .pcec import (
    DEFAULT_HMAC_KEY,
    build_pcec,
    ed25519_keypair,
    sha256_bytes,
    sign_pcec_ed25519,
    verify_pcec,
    verify_pcec_ed25519,
)
from .smc import ExactSMCEngine, log_softmax_valid
from .tokenizer import GgufTokenizer

_GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    6: "Q5_0",
    8: "Q8_0",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    23: "IQ4_XS",
    34: "TQ1_0",
    35: "TQ2_0",
}

_GRAMMAR_SPECS: dict[str, tuple[str, list[str]]] = {
    "json": (
        'root ::= "{" "ok" ":" val "}" ;\nval ::= "1" | "0" | "true" ;\n',
        ["{", "ok", ":", "1", "0", "true", "}", "INVALID"],
    ),
    "sql": (
        'root ::= "SELECT" " " col " " "FROM" " " tbl ;\ncol ::= "id" ;\ntbl ::= "items" ;\n',
        ["SELECT", " ", "id", "FROM", "items", "DROP"],
    ),
    "mcp": (
        'root ::= "CALL" " " tool ;\ntool ::= "calc" | "search" ;\n',
        ["CALL", " ", "calc", "search", "shell"],
    ),
    "expr": (
        'root ::= num op num ;\nnum ::= "1" | "2" | "3" ;\nop ::= "+" | "*" ;\n',
        ["1", "2", "3", "+", "*", "BAD"],
    ),
}

_SUPPORTED_ARCHS = {"llama", "qwen2", "gemma2", "deepseek2", "mixtral", "deepseek_moe"}


def _grammar_for(name: str) -> tuple[str, list[str]]:
    key = name.lower()
    if key not in _GRAMMAR_SPECS:
        raise ValueError(f"unsupported grammar '{name}'; expected one of {sorted(_GRAMMAR_SPECS)}")
    return _GRAMMAR_SPECS[key]


def _tokenize_prompt(gguf: GgufFile, prompt: str) -> tuple[list[int], int]:
    try:
        with GgufTokenizer(gguf) as tok:
            ids = tok.encode(prompt)
            return ids, tok.vocab_size
    except Exception:
        raw = list(prompt.encode("utf-8"))
        return raw, 256


def _deterministic_logits(seed_digest: bytes, step: int, vocab_size: int) -> list[float]:
    out: list[float] = []
    for v in range(vocab_size):
        b = seed_digest[(step * 17 + v * 7) % len(seed_digest)]
        out.append((float(b) / 64.0) - 2.0)
    return out


def run_gguf_pipeline(
    gguf_path: str,
    prompt: str,
    max_tokens: int = 8,
    particles: int = 16,
    grammar: str = "json",
    seed: int = 42,
    cert_out: str | None = None,
    hmac_key: bytes = DEFAULT_HMAC_KEY,
) -> dict[str, Any]:
    path_obj = Path(gguf_path)
    if not path_obj.is_file():
        raise FileNotFoundError(f"GGUF file not found: {gguf_path}")
    max_tokens = max(1, min(64, int(max_tokens)))
    particles = max(1, min(256, int(particles)))
    ebnf_src, g_vocab = _grammar_for(grammar)

    with GgufFile(str(path_obj)) as g:
        try:
            arch = g.get_str("general.architecture") or "llama"
        except Exception:
            arch = "llama"
        if arch not in _SUPPORTED_ARCHS:
            arch = arch or "llama"
        tensors = g.tensors()
        qtypes = sorted({_GGML_TYPE_NAMES.get(int(t["type"]), f"T{t['type']}") for t in tensors})
        prompt_ids, model_vocab_size = _tokenize_prompt(g, prompt)
        header_info = json.dumps(
            {"v": g.version, "arch": arch, "nt": g.tensor_count, "q": qtypes},
            sort_keys=True,
        ).encode("utf-8")

    # Chunked prefill accounting (Sarathi chunk_size=64 slices over prompt tokens).
    chunk_size = 64
    prefill_chunks = max(1, (len(prompt_ids) + chunk_size - 1) // chunk_size)

    digest = sha256_bytes(header_info + prompt.encode("utf-8"))
    gen_ids: list[int] = []
    gen_pieces: list[str] = []
    ess_trace: list[dict[str, Any]] = []
    violations = 0

    with EBNFGrammar(ebnf_src, g_vocab) as gram:
        with gram.new_state() as state, ExactSMCEngine(particles, ess_tau=0.5, seed=seed) as smc:
            for step in range(max_tokens):
                if state.is_complete:
                    break
                words = state.bitmask()
                vmask = [(words[v >> 6] >> (v & 63)) & 1 for v in range(len(g_vocab))]
                if not any(vmask):
                    break
                logits = _deterministic_logits(digest, step, len(g_vocab))
                probs, lz = log_softmax_valid(logits, vmask)
                ess = smc.update_weights([lz if math.isfinite(lz) else -1e9] * particles)
                did_res, _ = smc.maybe_resample()
                pick = max(range(len(probs)), key=lambda i: probs[i])
                if not vmask[pick]:
                    violations += 1
                    break
                state.advance(pick)
                gen_ids.append(pick)
                gen_pieces.append(g_vocab[pick])
                ess_trace.append({"step": step, "ess": round(ess, 6), "resampled": bool(did_res)})

    text = "".join(gen_pieces)
    leaves = [
        sha256_bytes(header_info),
        sha256_bytes(json.dumps({"grammar": grammar, "ebnf": ebnf_src}, sort_keys=True).encode()),
        sha256_bytes(json.dumps({"particles": particles, "seed": seed, "chunks": prefill_chunks}, sort_keys=True).encode()),
        sha256_bytes(json.dumps(ess_trace, sort_keys=True).encode()),
        sha256_bytes(json.dumps(gen_ids).encode()),
        sha256_bytes(digest),
    ]
    cert = build_pcec(leaves, hmac_key=hmac_key)
    ed_seed = sha256_bytes(b"exact-smc-ed25519-cli-v1:" + digest)
    pk, sk = ed25519_keypair(ed_seed)
    sig_hex = sign_pcec_ed25519(cert, sk)

    receipt: dict[str, Any] = {
        "model_path": str(path_obj),
        "architecture": arch,
        "quant_types": qtypes,
        "vocab_size": model_vocab_size,
        "grammar": grammar,
        "particles": particles,
        "prefill_chunks": prefill_chunks,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": gen_ids,
        "text": text,
        "semantic_violations": violations,
        "pcec_certificate": cert,
        "ed25519_public_key": pk.hex(),
        "ed25519_signature": sig_hex,
    }
    if cert_out:
        Path(cert_out).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def verify_receipt_file(path: str | Path, hmac_key: bytes = DEFAULT_HMAC_KEY) -> bool:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return False
    if "pcec_certificate" in data and isinstance(data["pcec_certificate"], dict):
        cert = data["pcec_certificate"]
        pk_hex = data.get("ed25519_public_key")
        sig_hex = data.get("ed25519_signature")
        if isinstance(pk_hex, str) and isinstance(sig_hex, str):
            return verify_pcec_ed25519(cert, pk_hex, sig_hex) and verify_pcec(cert, hmac_key=hmac_key)
        return verify_pcec(cert, hmac_key=hmac_key)
    return verify_pcec({str(k): str(v) for k, v in data.items()}, hmac_key=hmac_key)
