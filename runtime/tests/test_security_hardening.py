"""Security hardening and OpenAI json_schema/tools/verify-batch server tests."""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request

from exact_smc.pcec import ed25519_keypair, sign_pcec_ed25519
from exact_smc.server import create_server


def _post(url: str, payload: dict, headers: dict[str, str] | None = None) -> tuple[int, dict, dict]:
    raw = json.dumps(payload).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=raw, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8")), dict(e.headers)


def test_security_guards_and_openai_features() -> None:
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 415 Unsupported Media Type
        req_bad_ct = urllib.request.Request(
            f"{base}/v1/completions", data=b'{"prompt":"hi"}',
            headers={"Content-Type": "text/plain"}, method="POST",
        )
        try:
            urllib.request.urlopen(req_bad_ct, timeout=5)
            raise AssertionError("expected 415")
        except urllib.error.HTTPError as e:
            assert e.code == 415

        # 400 path traversal guard
        try:
            urllib.request.urlopen(f"{base}/../../etc/passwd", timeout=5)
            raise AssertionError("expected 400")
        except urllib.error.HTTPError as e:
            assert e.code == 400

        # OpenAI response_format json_schema + tools
        schema = {
            "type": "object",
            "required": ["action", "count"],
            "additionalProperties": False,
            "properties": {
                "action": {"type": "string", "enum": ["calc", "search"]},
                "count": {"type": "integer", "minimum": 1, "maximum": 10},
            },
        }
        code, data, hdrs = _post(f"{base}/v1/chat/completions", {
            "model": "exact-smc-v1",
            "messages": [{"role": "user", "content": "run calc"}],
            "tools": [{"type": "function", "function": {"name": "calc"}}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "act", "schema": schema}},
        })
        assert code == 200
        assert "X-ExactSMC-Merkle-Root" in hdrs
        parsed = json.loads(data["choices"][0]["message"]["content"])
        assert parsed["action"] in ("calc", "search") and 1 <= parsed["count"] <= 10

        # /v1/verify-batch with Ed25519 + tamper detection
        pk, sk = ed25519_keypair(bytes(range(32)))
        cert = data["pcec_certificate"]
        sig = sign_pcec_ed25519(cert, sk)
        rc, vb, _ = _post(f"{base}/v1/verify-batch", {
            "receipts": [{"pcec_certificate": cert, "ed25519_public_key": pk.hex(), "ed25519_signature": sig}] * 4
        })
        assert rc == 200 and vb["valid"] is True and vb["count"] == 4

        bad_sig = sig[:-2] + f"{int(sig[-2:], 16) ^ 1:02x}"
        rc2, vb2, _ = _post(f"{base}/v1/verify-batch", {
            "receipts": [
                {"pcec_certificate": cert, "ed25519_public_key": pk.hex(), "ed25519_signature": sig},
                {"pcec_certificate": cert, "ed25519_public_key": pk.hex(), "ed25519_signature": bad_sig},
            ]
        })
        assert rc2 == 200 and vb2["valid"] is False and vb2["first_invalid_index"] == 1

        # Optional Bearer API key guard (401)
        os.environ["EXACT_SMC_API_KEY"] = "secret-v1"
        try:
            c401, _, _ = _post(f"{base}/v1/completions", {"prompt": "hi"})
            assert c401 == 401
            c200, _, _ = _post(f"{base}/v1/completions", {"prompt": "hi"}, {"Authorization": "Bearer secret-v1"})
            assert c200 == 200
        finally:
            os.environ.pop("EXACT_SMC_API_KEY", None)
    finally:
        srv.shutdown()
        srv.server_close()
