"""SSE streaming + PCEC Merkle receipt verification tests."""

from __future__ import annotations

import json
import threading
import urllib.request

from exact_smc.server import create_server


def test_sse_streaming_pcec_receipt() -> None:
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        req_body = json.dumps(
            {
                "model": "exact-smc-v1",
                "messages": [{"role": "user", "content": "run calc"}],
                "allowed_tools": ["calc", "search"],
                "stream": True,
                "n_particles": 8,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            raw = resp.read().decode("utf-8")

        assert "event: pcec_receipt" in raw
        assert "data: [DONE]" in raw
        receipt_data = None
        for block in raw.strip().split("\n\n"):
            if block.startswith("event: pcec_receipt\ndata: "):
                receipt_data = json.loads(block.split("data: ", 1)[1])
        assert receipt_data is not None
        cert = receipt_data["pcec_certificate"]

        def verify(c: dict[str, object]) -> bool:
            vr = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/verify",
                data=json.dumps({"pcec_certificate": c}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(vr, timeout=5) as resp:
                return bool(json.loads(resp.read().decode("utf-8"))["valid"])

        assert verify(cert) is True
        tampered = dict(cert)
        mr = str(tampered["merkle_root"])
        tampered["merkle_root"] = ("0" if mr[0] != "0" else "1") + mr[1:]
        assert verify(tampered) is False
    finally:
        srv.shutdown()
        srv.server_close()
