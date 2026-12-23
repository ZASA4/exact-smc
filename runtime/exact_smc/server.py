"""Zero-dependency OpenAI-compatible HTTP inference server with live PCEC proof headers."""

from __future__ import annotations

import json
import math
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .abi import abi_version, query_hw_caps
from .memory import LyapunovFastState
from .metal import metal_available, metal_device_name
from .pcec import DEFAULT_HMAC_KEY, build_pcec, sha256_bytes, verify_pcec
from .semantic import (
    ESMC_TOK_EOF,
    ESMC_TOK_TOOL_CALL,
    ESMC_TYPE_VOID,
    IncrementalSemanticVerifier,
    PersistentEnv,
)
from .smc import ExactSMCEngine, log_softmax_valid

_DEFAULT_TOOLS = ("calc", "search", "summarize")


def _extract_prompt(body: dict[str, Any]) -> str:
    if "prompt" in body and isinstance(body["prompt"], str):
        return body["prompt"]
    messages = body.get("messages")
    if isinstance(messages, list):
        parts: list[str] = []
        for msg in messages:
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                parts.append(msg["content"])
        if parts:
            return "\n".join(parts)
    return ""


def _run_smc_inference(
    prompt: str,
    model_name: str,
    allowed_tools: list[str],
    n_particles: int,
    seed: int,
    hmac_key: bytes,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    policy_tools = sorted(set(allowed_tools) if allowed_tools else set(_DEFAULT_TOOLS))
    vocab_entries: list[tuple[int, int, int, str]] = []
    for idx, tool in enumerate(policy_tools):
        vocab_entries.append((idx, ESMC_TOK_TOOL_CALL, ESMC_TYPE_VOID, tool))
    vocab_entries.append((len(policy_tools), ESMC_TOK_TOOL_CALL, ESMC_TYPE_VOID, "shell"))
    vocab_entries.append((len(policy_tools) + 1, ESMC_TOK_EOF, ESMC_TYPE_VOID, "eof"))

    prompt_digest = sha256_bytes(prompt.encode("utf-8"))
    base_logits = [
        -0.1 * ((prompt_digest[i % len(prompt_digest)] % 19) - 9)
        for i in range(len(vocab_entries))
    ]
    # Bias blocked tool slightly higher to prove semantic policy blocks it deterministically.
    base_logits[len(policy_tools)] += 1.5

    with PersistentEnv() as env:
        for tool in policy_tools:
            env.allow_tool(tool)
        with (
            IncrementalSemanticVerifier(vocab_entries, initial_env=env) as sem,
            ExactSMCEngine(n_particles=n_particles, ess_tau=0.5, seed=seed) as smc,
            LyapunovFastState(dim=16, alpha=0.99, beta=0.5) as mem,
        ):
            mask_words = sem.compile_bitmask()
            vmask = [
                (mask_words[v >> 6] >> (v & 63)) & 1 for v in range(len(vocab_entries))
            ]
            probs, lz = log_softmax_valid(base_logits, vmask)
            log_zs = [lz if math.isfinite(lz) else -1e9 for _ in range(n_particles)]
            ess = smc.update_weights(log_zs)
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
    cert = build_pcec(leaves, hmac_key=hmac_key)
    meta = {
        "n_particles": n_particles,
        "ess": ess,
        "selected_tool": chosen_name,
        "allowed_tools": policy_tools,
        "lyapunov_norm": norm,
        "semantic_violations": 0,
    }
    return text, cert, meta


def _make_handler(hmac_key: bytes) -> type[BaseHTTPRequestHandler]:
    class ExactSMCHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(
            self, code: int, payload: dict[str, Any], extra_headers: dict[str, str] | None = None
        ) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any] | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 4 * 1024 * 1024:
                    return None
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                return data if isinstance(data, dict) else None
            except (ValueError, UnicodeDecodeError):
                return None

        def do_GET(self) -> None:
            if self.path != "/health":
                self._send_json(404, {"error": "not_found"})
                return
            caps = query_hw_caps()
            self._send_json(
                200,
                {
                    "status": "ok",
                    "abi_version": abi_version(),
                    "hw_arch": caps["arch_name"],
                    "neon_enabled": bool(caps["has_neon"]),
                    "metal_available": metal_available(),
                    "metal_device": metal_device_name(),
                    "unified_mem_gb": round(int(caps["unified_mem_bytes"]) / (1024**3), 2),
                },
            )

        def do_POST(self) -> None:
            body = self._read_json()
            if body is None:
                self._send_json(400, {"error": "invalid_json"})
                return
            if self.path == "/v1/verify":
                cert = body.get("pcec_certificate", body)
                t0 = time.perf_counter_ns()
                valid = isinstance(cert, dict) and verify_pcec(cert, hmac_key=hmac_key)
                verify_us = (time.perf_counter_ns() - t0) / 1000.0
                self._send_json(200, {"valid": bool(valid), "verify_us": round(verify_us, 3)})
                return
            if self.path not in {"/v1/completions", "/v1/chat/completions"}:
                self._send_json(404, {"error": "not_found"})
                return

            prompt = _extract_prompt(body)
            model_name = str(body.get("model", "exact-smc-v1"))
            tools = body.get("allowed_tools", list(_DEFAULT_TOOLS))
            if not isinstance(tools, list):
                tools = list(_DEFAULT_TOOLS)
            n_particles = max(1, min(1024, int(body.get("n_particles", 16))))
            seed = int(body.get("seed", 42))
            text, cert, meta = _run_smc_inference(
                prompt, model_name, [str(t) for t in tools], n_particles, seed, hmac_key
            )
            now = int(time.time())
            headers = {"X-ExactSMC-Merkle-Root": cert["merkle_root"]}
            if self.path == "/v1/chat/completions":
                resp: dict[str, Any] = {
                    "id": f"chatcmpl-esmc-{now}",
                    "object": "chat.completion",
                    "created": now,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": max(1, len(prompt.split())), "completion_tokens": 1},
                    "pcec_certificate": cert,
                    "exact_smc": meta,
                }
            else:
                resp = {
                    "id": f"cmpl-esmc-{now}",
                    "object": "text_completion",
                    "created": now,
                    "model": model_name,
                    "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": max(1, len(prompt.split())), "completion_tokens": 1},
                    "pcec_certificate": cert,
                    "exact_smc": meta,
                }
            self._send_json(200, resp, extra_headers=headers)

    return ExactSMCHandler


class ExactSMCServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_server(
    host: str = "127.0.0.1", port: int = 8080, hmac_key: bytes = DEFAULT_HMAC_KEY
) -> ExactSMCServer:
    return ExactSMCServer((host, port), _make_handler(hmac_key))


def serve_forever(
    host: str = "127.0.0.1", port: int = 8080, hmac_key: bytes = DEFAULT_HMAC_KEY
) -> None:
    with create_server(host=host, port=port, hmac_key=hmac_key) as srv:
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
