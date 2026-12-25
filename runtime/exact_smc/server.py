"""Zero-dependency OpenAI-compatible HTTP inference server with PCEC proofs and /metrics."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .pcec import DEFAULT_HMAC_KEY
from .server_handlers import (
    handle_completion,
    handle_health,
    handle_metrics_text,
    handle_verify,
    handle_verify_batch,
)
from .server_security import (
    MAX_BODY_BYTES,
    SOCKET_TIMEOUT_SEC,
    check_bearer_auth,
    has_path_traversal,
    read_json_body,
    send_bytes,
    send_json,
)

__all__ = ["MAX_BODY_BYTES", "ExactSMCServer", "create_server", "serve_forever"]


def _make_handler(hmac_key: bytes) -> type[BaseHTTPRequestHandler]:
    class ExactSMCHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = SOCKET_TIMEOUT_SEC

        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            try:
                if has_path_traversal(self.path):
                    send_json(self, 400, {"error": "invalid_path"})
                    return
                if self.path == "/metrics":
                    send_bytes(self, 200, "text/plain; version=0.0.4; charset=utf-8", handle_metrics_text())
                    return
                if self.path != "/health":
                    send_json(self, 404, {"error": "not_found"})
                    return
                send_json(self, 200, handle_health())
            except Exception:
                send_json(self, 500, {"error": "internal_error"})

        def do_POST(self) -> None:
            try:
                if has_path_traversal(self.path):
                    send_json(self, 400, {"error": "invalid_path"})
                    return
                if self.path not in {"/v1/verify", "/v1/verify-batch", "/v1/completions", "/v1/chat/completions"}:
                    send_json(self, 404, {"error": "not_found"})
                    return
                ok, code, msg = check_bearer_auth(self)
                if not ok:
                    send_json(self, code, {"error": msg})
                    return
                body, err_code, err_msg = read_json_body(self)
                if body is None:
                    send_json(self, err_code, {"error": err_msg})
                    return
                if self.path == "/v1/verify":
                    rc, payload = handle_verify(body, hmac_key)
                    send_json(self, rc, payload)
                    return
                if self.path == "/v1/verify-batch":
                    rc, payload = handle_verify_batch(body)
                    send_json(self, rc, payload)
                    return
                rc, ctype, raw, extra = handle_completion(self.path, body, hmac_key)
                send_bytes(self, rc, ctype, raw, extra)
            except Exception:
                send_json(self, 500, {"error": "internal_error"})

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
