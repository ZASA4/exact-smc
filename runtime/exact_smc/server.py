"""Zero-dependency OpenAI-compatible HTTP inference server with PCEC proofs and /metrics."""

from __future__ import annotations

import json
import math
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .abi import abi_version, query_hw_caps
from .memory import LyapunovFastState
from .metal import metal_available, metal_device_name
from .metrics import (
    ESMC_CTR_PARTICLES_SPAWNED,
    ESMC_CTR_PCEC_VERIFICATIONS,
    ESMC_CTR_TOKENS_GENERATED,
    ESMC_STAGE_DECODE,
    ESMC_STAGE_MASK,
    ESMC_STAGE_PCEC_SIGN,
    format_prometheus,
    inc_counter,
    record_stage_ns,
)
from .pcec import DEFAULT_HMAC_KEY, build_pcec, sha256_bytes, verify_pcec, verify_pcec_ed25519
from .semantic import (
    ESMC_TOK_EOF,
    ESMC_TOK_TOOL_CALL,
    ESMC_TYPE_VOID,
    IncrementalSemanticVerifier,
    PersistentEnv,
)
from .smc import ExactSMCEngine, log_softmax_valid
from .sse_stream import build_sse_payload

_DEFAULT_TOOLS = ("calc", "search", "summarize")
MAX_BODY_BYTES = 1024 * 1024


def _extract_prompt(body: dict[str, Any]) -> str | None:
    if "prompt" in body:
        return body["prompt"] if isinstance(body["prompt"], str) else None
    messages = body.get("messages")
    if isinstance(messages, list) and messages:
        parts: list[str] = []
        for msg in messages:
            if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
                return None
            parts.append(msg["content"])
        return "\n".join(parts)
    return None


def _run_smc_inference(
    prompt: str, model_name: str, allowed_tools: list[str],
    n_particles: int, seed: int, hmac_key: bytes,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    t_inf0 = time.perf_counter_ns()
    policy_tools = sorted(set(allowed_tools) if allowed_tools else set(_DEFAULT_TOOLS))
    vocab_entries: list[tuple[int, int, int, str]] = [
        (idx, ESMC_TOK_TOOL_CALL, ESMC_TYPE_VOID, tool) for idx, tool in enumerate(policy_tools)
    ]
    vocab_entries.append((len(policy_tools), ESMC_TOK_TOOL_CALL, ESMC_TYPE_VOID, "shell"))
    vocab_entries.append((len(policy_tools) + 1, ESMC_TOK_EOF, ESMC_TYPE_VOID, "eof"))

    prompt_digest = sha256_bytes(prompt.encode("utf-8"))
    base_logits = [
        -0.1 * ((prompt_digest[i % len(prompt_digest)] % 19) - 9) for i in range(len(vocab_entries))
    ]
    base_logits[len(policy_tools)] += 1.5

    with PersistentEnv() as env:
        for tool in policy_tools:
            env.allow_tool(tool)
        with (
            IncrementalSemanticVerifier(vocab_entries, initial_env=env) as sem,
            ExactSMCEngine(n_particles=n_particles, ess_tau=0.5, seed=seed) as smc,
            LyapunovFastState(dim=16, alpha=0.99, beta=0.5) as mem,
        ):
            tm0 = time.perf_counter_ns()
            mask_words = sem.compile_bitmask()
            record_stage_ns(ESMC_STAGE_MASK, time.perf_counter_ns() - tm0)
            vmask = [(mask_words[v >> 6] >> (v & 63)) & 1 for v in range(len(vocab_entries))]
            probs, lz = log_softmax_valid(base_logits, vmask)
            ess = smc.update_weights([lz if math.isfinite(lz) else -1e9] * n_particles)
            did_res, _ = smc.maybe_resample()

            best_idx = max(range(len(probs)), key=lambda i: probs[i])
            chosen_name = vocab_entries[best_idx][3]
            sem.advance(best_idx)
            mem.put_fact("model", model_name)
            mem.put_fact("selected_tool", chosen_name)
            mem.delta_update([1.0 + (i % 3) * 0.25 for i in range(16)], [0.25] * 16)
            norm = mem.frobenius_norm

    text = f"exact-smc verified action: {chosen_name}"
    ess_trace = [{"step": 1, "ess": round(ess, 6), "resampled": did_res}]
    leaves = [
        sha256_bytes(model_name.encode("utf-8")),
        sha256_bytes(json.dumps({"allowed_tools": policy_tools}, sort_keys=True).encode()),
        sha256_bytes(json.dumps({"n_particles": n_particles, "seed": seed}, sort_keys=True).encode()),
        sha256_bytes(json.dumps(ess_trace, sort_keys=True).encode()),
        sha256_bytes(json.dumps([best_idx]).encode()),
        sha256_bytes(f"{norm:.6f}".encode()),
    ]
    tp0 = time.perf_counter_ns()
    cert = build_pcec(leaves, hmac_key=hmac_key)
    record_stage_ns(ESMC_STAGE_PCEC_SIGN, time.perf_counter_ns() - tp0)
    record_stage_ns(ESMC_STAGE_DECODE, time.perf_counter_ns() - t_inf0)
    inc_counter(ESMC_CTR_TOKENS_GENERATED, 1)
    inc_counter(ESMC_CTR_PARTICLES_SPAWNED, n_particles)
    meta = {
        "n_particles": n_particles,
        "ess": ess,
        "selected_tool": chosen_name,
        "allowed_tools": policy_tools,
        "lyapunov_norm": norm,
        "semantic_violations": 0,
    }
    return text, cert, meta


def _parse_int_field(body: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int | None:
    if key not in body:
        return default
    val = body[key]
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return max(lo, min(hi, val))


def _make_handler(hmac_key: bytes) -> type[BaseHTTPRequestHandler]:
    class ExactSMCHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_bytes(
            self, code: int, content_type: str, raw: bytes, extra_headers: dict[str, str] | None = None
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _send_json(
            self, code: int, payload: dict[str, Any], extra_headers: dict[str, str] | None = None
        ) -> None:
            self._send_bytes(code, "application/json", json.dumps(payload).encode("utf-8"), extra_headers)

        def _read_json(self) -> tuple[dict[str, Any] | None, int, str]:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return None, 400, "missing_content_length"
            try:
                length = int(raw_len)
            except ValueError:
                return None, 400, "invalid_content_length"
            if length > MAX_BODY_BYTES:
                return None, 413, "payload_too_large"
            if length <= 0:
                return None, 400, "empty_body"
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return None, 400, "invalid_json"
            if not isinstance(data, dict):
                return None, 400, "json_object_required"
            return data, 200, ""

        def do_GET(self) -> None:
            try:
                if self.path == "/metrics":
                    self._send_bytes(
                        200, "text/plain; version=0.0.4; charset=utf-8", format_prometheus().encode("utf-8")
                    )
                    return
                if self.path != "/health":
                    self._send_json(404, {"error": "not_found"})
                    return
                caps = query_hw_caps()
                self._send_json(200, {
                    "status": "ok", "abi_version": abi_version(), "hw_arch": caps["arch_name"],
                    "neon_enabled": bool(caps["has_neon"]), "metal_available": metal_available(),
                    "metal_device": metal_device_name(),
                    "unified_mem_gb": round(int(caps["unified_mem_bytes"]) / (1024**3), 2),
                })
            except Exception:
                self._send_json(500, {"error": "internal_error"})

        def do_POST(self) -> None:
            try:
                if self.path not in {"/v1/verify", "/v1/completions", "/v1/chat/completions"}:
                    self._send_json(404, {"error": "not_found"})
                    return
                body, err_code, err_msg = self._read_json()
                if body is None:
                    self._send_json(err_code, {"error": err_msg})
                    return
                if self.path == "/v1/verify":
                    cert = body.get("pcec_certificate")
                    if not isinstance(cert, dict):
                        self._send_json(400, {"error": "missing_pcec_certificate"})
                        return
                    t0 = time.perf_counter_ns()
                    pk_hex, sig_hex = body.get("ed25519_public_key"), body.get("ed25519_signature")
                    valid = (
                        verify_pcec_ed25519(cert, pk_hex, sig_hex)
                        if isinstance(pk_hex, str) and isinstance(sig_hex, str)
                        else verify_pcec(cert, hmac_key=hmac_key)
                    )
                    verify_us = (time.perf_counter_ns() - t0) / 1000.0
                    inc_counter(ESMC_CTR_PCEC_VERIFICATIONS, 1)
                    self._send_json(200, {"valid": bool(valid), "verify_us": round(verify_us, 3)})
                    return

                prompt = _extract_prompt(body)
                if prompt is None:
                    self._send_json(400, {"error": "missing_prompt_or_messages"})
                    return
                if self.path == "/v1/completions" and "prompt" not in body:
                    self._send_json(400, {"error": "missing_prompt"})
                    return
                n_particles = _parse_int_field(body, "n_particles", 16, 1, 1024)
                seed = _parse_int_field(body, "seed", 42, 0, (1 << 63) - 1)
                if n_particles is None or seed is None:
                    self._send_json(400, {"error": "invalid_numeric_field"})
                    return
                tools = body.get("allowed_tools", list(_DEFAULT_TOOLS))
                if not isinstance(tools, list) or not all(isinstance(t, str) for t in tools):
                    self._send_json(400, {"error": "invalid_allowed_tools"})
                    return
                model_name = body.get("model", "exact-smc-v1")
                if not isinstance(model_name, str) or not model_name:
                    self._send_json(400, {"error": "invalid_model"})
                    return

                text, cert, meta = _run_smc_inference(prompt, model_name, tools, n_particles, seed, hmac_key)
                headers = {"X-ExactSMC-Merkle-Root": cert["merkle_root"]}
                if self.path == "/v1/chat/completions" and body.get("stream") is True:
                    payload = build_sse_payload(text, model_name, cert, meta)
                    self._send_bytes(
                        200, "text/event-stream; charset=utf-8", payload,
                        {"Cache-Control": "no-cache", "X-ExactSMC-Merkle-Root": cert["merkle_root"]},
                    )
                    return
                now = int(time.time())
                choice: dict[str, Any] = (
                    {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
                    if self.path == "/v1/chat/completions"
                    else {"index": 0, "text": text, "finish_reason": "stop"}
                )
                self._send_json(200, {
                    "id": f"esmc-{now}",
                    "object": "chat.completion" if self.path == "/v1/chat/completions" else "text_completion",
                    "created": now, "model": model_name, "choices": [choice],
                    "usage": {"prompt_tokens": max(1, len(prompt.split())), "completion_tokens": 1},
                    "pcec_certificate": cert, "exact_smc": meta,
                }, extra_headers=headers)
            except Exception:
                self._send_json(500, {"error": "internal_error"})

    return ExactSMCHandler


class ExactSMCServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64


def create_server(host: str = "127.0.0.1", port: int = 8080, hmac_key: bytes = DEFAULT_HMAC_KEY) -> ExactSMCServer:
    return ExactSMCServer((host, port), _make_handler(hmac_key))


def serve_forever(host: str = "127.0.0.1", port: int = 8080, hmac_key: bytes = DEFAULT_HMAC_KEY) -> None:
    with create_server(host=host, port=port, hmac_key=hmac_key) as srv:
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
