import json
import threading
import urllib.request

from exact_smc.server import create_server


def _req(url: str, payload: dict | None = None) -> tuple[int, dict, dict[str, str]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8")), dict(resp.headers)


def test_openai_server_and_pcec_verify():
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        code, health, _ = _req(f"{base}/health")
        assert code == 200
        assert health["status"] == "ok"
        assert "hw_arch" in health
        assert "metal_available" in health

        code, chat, hdrs = _req(
            f"{base}/v1/chat/completions",
            {
                "model": "exact-smc-v1",
                "messages": [{"role": "user", "content": "check policy"}],
                "allowed_tools": ["search", "calc"],
                "n_particles": 16,
            },
        )
        assert code == 200
        assert chat["object"] == "chat.completion"
        assert chat["exact_smc"]["selected_tool"] in {"search", "calc"}
        assert chat["exact_smc"]["semantic_violations"] == 0
        cert = chat["pcec_certificate"]
        assert hdrs["X-ExactSMC-Merkle-Root"] == cert["merkle_root"]

        code, cmpl, hdrs2 = _req(
            f"{base}/v1/completions",
            {"model": "exact-smc-v1", "prompt": "run safe tool", "n_particles": 8},
        )
        assert code == 200
        assert cmpl["object"] == "text_completion"
        assert hdrs2["X-ExactSMC-Merkle-Root"] == cmpl["pcec_certificate"]["merkle_root"]

        code, ok_ver, _ = _req(f"{base}/v1/verify", {"pcec_certificate": cert})
        assert code == 200
        assert ok_ver["valid"] is True
        assert ok_ver["verify_us"] >= 0.0

        tampered = dict(cert)
        first = tampered["merkle_root"]
        flipped = ("0" if first[0] != "0" else "1") + first[1:]
        tampered["merkle_root"] = flipped
        code, bad_ver, _ = _req(f"{base}/v1/verify", {"pcec_certificate": tampered})
        assert code == 200
        assert bad_ver["valid"] is False
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)
        assert not th.is_alive()
