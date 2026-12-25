"""Request handlers for OpenAI-compatible exact-smc endpoints."""

from __future__ import annotations

import json
import math
import time
from typing import Any

from .abi import abi_version, query_hw_caps
from .constraints import validate_json_schema_object
from .memory import LyapunovFastState
from .metal import metal_available, metal_device_name
from .metrics import (
    ESMC_CTR_PARTICLES_SPAWNED, ESMC_CTR_PCEC_VERIFICATIONS, ESMC_CTR_TOKENS_GENERATED,
    ESMC_STAGE_DECODE, ESMC_STAGE_MASK, ESMC_STAGE_PCEC_SIGN,
    format_prometheus, inc_counter, record_stage_ns,
)
from .pcec import build_pcec, sha256_bytes, verify_pcec, verify_pcec_batch_ed25519, verify_pcec_ed25519
from .semantic import ESMC_TOK_EOF, ESMC_TOK_TOOL_CALL, ESMC_TYPE_VOID, IncrementalSemanticVerifier, PersistentEnv
from .smc import ExactSMCEngine, log_softmax_valid
from .sse_stream import build_sse_payload

_DEFAULT_TOOLS = ("calc", "search", "summarize")


def extract_prompt(body: dict[str, Any]) -> str | None:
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


def _extract_tools(body: dict[str, Any]) -> list[str] | None:
    if "tools" in body:
        tools = body["tools"]
        if not isinstance(tools, list):
            return None
        names: list[str] = []
        for item in tools:
            if isinstance(item, dict) and isinstance(item.get("function"), dict):
                nm = item["function"].get("name")
                if isinstance(nm, str) and nm:
                    names.append(nm)
            elif isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"]:
                names.append(item["name"])
            else:
                return None
        return names or list(_DEFAULT_TOOLS)
    allowed = body.get("allowed_tools", list(_DEFAULT_TOOLS))
    if not isinstance(allowed, list) or not all(isinstance(t, str) for t in allowed):
        return None
    return allowed


def _synthesize_schema_json(schema: dict[str, Any], chosen_tool: str) -> str:
    props = schema.get("properties", {})
    obj: dict[str, Any] = {}
    for k, spec in props.items():
        if not isinstance(spec, dict):
            continue
        t = spec.get("type")
        if "enum" in spec and spec["enum"]:
            obj[k] = spec["enum"][0]
        elif t == "integer":
            lo = int(spec.get("minimum", 0))
            hi = int(spec.get("maximum", max(lo, 100)))
            obj[k] = max(lo, min(hi, lo))
        elif t == "boolean":
            obj[k] = True
        elif t == "array":
            obj[k] = []
        else:
            val = chosen_tool
            min_l = int(spec.get("minLength", 0))
            max_l = int(spec.get("maxLength", 0))
            if len(val) < min_l:
                val = val.ljust(min_l, "x")
            if max_l > 0 and len(val) > max_l:
                val = val[:max_l]
            obj[k] = val
    if not validate_json_schema_object(schema, obj):
        raise ValueError("unsatisfiable_json_schema")
    return json.dumps(obj, sort_keys=True)


def run_smc_inference(
    prompt: str, model_name: str, allowed_tools: list[str],
    n_particles: int, seed: int, hmac_key: bytes,
    json_schema: dict[str, Any] | None = None,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    t_inf0 = time.perf_counter_ns()
    policy_tools = sorted(set(allowed_tools) if allowed_tools else set(_DEFAULT_TOOLS))
    vocab = [(i, ESMC_TOK_TOOL_CALL, ESMC_TYPE_VOID, t) for i, t in enumerate(policy_tools)]
    vocab.append((len(policy_tools), ESMC_TOK_TOOL_CALL, ESMC_TYPE_VOID, "shell"))
    vocab.append((len(policy_tools) + 1, ESMC_TOK_EOF, ESMC_TYPE_VOID, "eof"))

    pd = sha256_bytes(prompt.encode("utf-8"))
    logits = [-0.1 * ((pd[i % len(pd)] % 19) - 9) for i in range(len(vocab))]
    logits[len(policy_tools)] += 1.5

    with PersistentEnv() as env:
        for tool in policy_tools:
            env.allow_tool(tool)
        with (
            IncrementalSemanticVerifier(vocab, initial_env=env) as sem,
            ExactSMCEngine(n_particles=n_particles, ess_tau=0.5, seed=seed) as smc,
            LyapunovFastState(dim=16, alpha=0.99, beta=0.5) as mem,
        ):
            tm0 = time.perf_counter_ns()
            mwords = sem.compile_bitmask()
            record_stage_ns(ESMC_STAGE_MASK, time.perf_counter_ns() - tm0)
            vmask = [(mwords[v >> 6] >> (v & 63)) & 1 for v in range(len(vocab))]
            probs, lz = log_softmax_valid(logits, vmask)
            ess = smc.update_weights([lz if math.isfinite(lz) else -1e9] * n_particles)
            did_res, _ = smc.maybe_resample()
            best_idx = max(range(len(probs)), key=lambda i: probs[i])
            chosen = vocab[best_idx][3]
            sem.advance(best_idx)
            mem.put_fact("model", model_name)
            mem.put_fact("selected_tool", chosen)
            mem.delta_update([1.0 + (i % 3) * 0.25 for i in range(16)], [0.25] * 16)
            norm = mem.frobenius_norm

    text = _synthesize_schema_json(json_schema, chosen) if json_schema else f"exact-smc verified action: {chosen}"
    policy_doc: dict[str, Any] = {"allowed_tools": policy_tools}
    if json_schema is not None:
        policy_doc["json_schema"] = json_schema
    leaves = [
        sha256_bytes(model_name.encode("utf-8")),
        sha256_bytes(json.dumps(policy_doc, sort_keys=True).encode()),
        sha256_bytes(json.dumps({"n_particles": n_particles, "seed": seed}, sort_keys=True).encode()),
        sha256_bytes(json.dumps([{"step": 1, "ess": round(ess, 6), "resampled": did_res}], sort_keys=True).encode()),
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
        "n_particles": n_particles, "ess": ess, "selected_tool": chosen,
        "allowed_tools": policy_tools, "lyapunov_norm": norm, "semantic_violations": 0,
    }
    return text, cert, meta


def handle_health() -> dict[str, Any]:
    caps = query_hw_caps()
    return {
        "status": "ok", "abi_version": abi_version(), "hw_arch": caps["arch_name"],
        "neon_enabled": bool(caps["has_neon"]), "metal_available": metal_available(),
        "metal_device": metal_device_name(),
        "unified_mem_gb": round(int(caps["unified_mem_bytes"]) / (1024**3), 2),
    }


def handle_metrics_text() -> bytes:
    return format_prometheus().encode("utf-8")


def handle_verify(body: dict[str, Any], hmac_key: bytes) -> tuple[int, dict[str, Any]]:
    cert = body.get("pcec_certificate")
    if not isinstance(cert, dict):
        return 400, {"error": "missing_pcec_certificate"}
    t0 = time.perf_counter_ns()
    pk_hex, sig_hex = body.get("ed25519_public_key"), body.get("ed25519_signature")
    valid = (
        verify_pcec_ed25519(cert, pk_hex, sig_hex)
        if isinstance(pk_hex, str) and isinstance(sig_hex, str)
        else verify_pcec(cert, hmac_key=hmac_key)
    )
    inc_counter(ESMC_CTR_PCEC_VERIFICATIONS, 1)
    return 200, {"valid": bool(valid), "verify_us": round((time.perf_counter_ns() - t0) / 1000.0, 3)}


def handle_verify_batch(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    items = body.get("receipts")
    if not isinstance(items, list) or not items:
        return 400, {"error": "invalid_receipts_list"}
    parsed: list[tuple[dict[str, str], str, str]] = []
    for entry in items:
        if not isinstance(entry, dict):
            return 400, {"error": "invalid_receipt_entry"}
        c, pk, sig = entry.get("pcec_certificate"), entry.get("ed25519_public_key"), entry.get("ed25519_signature")
        if not isinstance(c, dict) or not isinstance(pk, str) or not isinstance(sig, str):
            return 400, {"error": "missing_ed25519_receipt_fields"}
        parsed.append((c, pk, sig))
    t0 = time.perf_counter_ns()
    ok, first_bad = verify_pcec_batch_ed25519(parsed)
    inc_counter(ESMC_CTR_PCEC_VERIFICATIONS, len(parsed))
    return 200, {"valid": bool(ok), "count": len(parsed), "first_invalid_index": first_bad, "verify_us": round((time.perf_counter_ns() - t0) / 1000.0, 3)}


def _parse_int(body: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int | None:
    if key not in body:
        return default
    val = body[key]
    return max(lo, min(hi, val)) if (isinstance(val, int) and not isinstance(val, bool)) else None


def handle_completion(path: str, body: dict[str, Any], hmac_key: bytes) -> tuple[int, str, bytes, dict[str, str]]:
    prompt = extract_prompt(body)
    if prompt is None:
        return 400, "application/json", json.dumps({"error": "missing_prompt_or_messages"}).encode(), {}
    if path == "/v1/completions" and "prompt" not in body:
        return 400, "application/json", json.dumps({"error": "missing_prompt"}).encode(), {}
    n_p = _parse_int(body, "n_particles", 16, 1, 1024)
    seed = _parse_int(body, "seed", 42, 0, (1 << 63) - 1)
    tools = _extract_tools(body)
    model_name = body.get("model", "exact-smc-v1")
    if n_p is None or seed is None or tools is None or not isinstance(model_name, str) or not model_name:
        return 400, "application/json", json.dumps({"error": "invalid_request_parameters"}).encode(), {}
    json_schema: dict[str, Any] | None = None
    rf = body.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_schema":
        js = rf.get("json_schema", {})
        if not isinstance(js, dict) or not isinstance(js.get("schema"), dict):
            return 400, "application/json", json.dumps({"error": "invalid_json_schema"}).encode(), {}
        json_schema = js["schema"]
    text, cert, meta = run_smc_inference(prompt, model_name, tools, n_p, seed, hmac_key, json_schema=json_schema)
    headers = {"X-ExactSMC-Merkle-Root": cert["merkle_root"]}
    if path == "/v1/chat/completions" and body.get("stream") is True:
        headers["Cache-Control"] = "no-cache"
        return 200, "text/event-stream; charset=utf-8", build_sse_payload(text, model_name, cert, meta), headers
    now = int(time.time())
    choice = (
        {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        if path == "/v1/chat/completions"
        else {"index": 0, "text": text, "finish_reason": "stop"}
    )
    resp = {
        "id": f"esmc-{now}",
        "object": "chat.completion" if path == "/v1/chat/completions" else "text_completion",
        "created": now, "model": model_name, "choices": [choice],
        "usage": {"prompt_tokens": max(1, len(prompt.split())), "completion_tokens": 1},
        "pcec_certificate": cert, "exact_smc": meta,
    }
    return 200, "application/json", json.dumps(resp).encode("utf-8"), headers
