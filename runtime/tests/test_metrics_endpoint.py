"""Live HTTP tests for Prometheus GET /metrics endpoint and counter increments."""

from __future__ import annotations

import json
import threading
import urllib.request

from exact_smc.metrics import get_counters, reset_metrics
from exact_smc.server import create_server


def test_prometheus_metrics_endpoint() -> None:
    reset_metrics()
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        chat_body = json.dumps(
            {"model": "exact-smc-v1", "messages": [{"role": "user", "content": "hi"}]}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=chat_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cert = data["pcec_certificate"]

        vreq = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/verify",
            data=json.dumps({"pcec_certificate": cert}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(vreq, timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8"))["valid"] is True

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as resp:
            assert resp.status == 200
            ctype = resp.headers.get("Content-Type", "")
            assert "text/plain; version=0.0.4" in ctype
            text = resp.read().decode("utf-8")

        assert "# TYPE exact_smc_tokens_generated_total counter" in text
        assert "exact_smc_tokens_generated_total 1" in text
        assert "exact_smc_pcec_verifications_total 1" in text
        assert 'exact_smc_stage_latency_us{stage="decode",quantile="0.5"}' in text
        assert get_counters()["tokens_generated"] == 1
        assert get_counters()["pcec_verifications"] == 1
    finally:
        srv.shutdown()
        srv.server_close()
