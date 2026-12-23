import concurrent.futures
import http.client
import json
import threading

from exact_smc.server import MAX_BODY_BYTES, create_server


def _raw_post(port: int, path: str, body: bytes, content_type: str = "application/json") -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", path, body=body, headers={"Content-Type": content_type})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw)
    finally:
        conn.close()


def test_server_guards_and_16_concurrent_clients():
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 413 Payload Too Large (avoid blowing socket buffer; send valid Content-Length header).
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.putrequest("POST", "/v1/completions")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(MAX_BODY_BYTES + 16))
            conn.endheaders()
            resp = conn.getresponse()
            err_body = resp.read().decode("utf-8")
            assert resp.status == 413
            assert "Traceback" not in err_body
        finally:
            conn.close()

        # 400 Bad Request guards without stacktrace leaks.
        for path, payload in [
            ("/v1/chat/completions", b"{bad json"),
            ("/v1/chat/completions", b"{}"),
            ("/v1/completions", json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()),
            ("/v1/chat/completions", json.dumps({"prompt": "hi", "n_particles": "sixteen"}).encode()),
            ("/v1/verify", json.dumps({}).encode()),
        ]:
            code, err = _raw_post(port, path, payload)
            assert code == 400, (path, payload, code, err)
            assert "error" in err and "Traceback" not in json.dumps(err)

        def worker(idx: int) -> bool:
            chat_req = json.dumps({
                "model": "exact-smc-v1",
                "messages": [{"role": "user", "content": f"task {idx}"}],
                "allowed_tools": ["search", "calc"],
                "n_particles": 16,
                "seed": 100 + idx,
            }).encode()
            code, chat = _raw_post(port, "/v1/chat/completions", chat_req)
            if code != 200 or chat["exact_smc"]["semantic_violations"] != 0:
                return False
            ver_req = json.dumps({"pcec_certificate": chat["pcec_certificate"]}).encode()
            vcode, ver = _raw_post(port, "/v1/verify", ver_req)
            return vcode == 200 and ver["valid"] is True

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            results = list(ex.map(worker, range(16)))
        assert len(results) == 16 and all(results)
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)
        assert not th.is_alive()
