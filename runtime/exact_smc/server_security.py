"""HTTP security guards for the exact-smc inference server."""

from __future__ import annotations

import hmac
import json
import os
from http.server import BaseHTTPRequestHandler
from typing import Any

MAX_BODY_BYTES = 1024 * 1024
MAX_HEADER_COUNT = 64
MAX_HEADER_BYTES = 8192
SOCKET_TIMEOUT_SEC = 10.0


def has_path_traversal(path: str) -> bool:
    lower = path.lower()
    return (".." in path) or ("%2e%2e" in lower) or ("\x00" in path) or ("\\" in path)


def check_headers(handler: BaseHTTPRequestHandler) -> tuple[bool, int, str]:
    items = list(handler.headers.items())
    if len(items) > MAX_HEADER_COUNT:
        return False, 413, "too_many_headers"
    total = sum(len(k) + len(v) for k, v in items)
    if total > MAX_HEADER_BYTES:
        return False, 413, "headers_too_large"
    return True, 200, ""


def check_bearer_auth(handler: BaseHTTPRequestHandler) -> tuple[bool, int, str]:
    required = os.environ.get("EXACT_SMC_API_KEY", "")
    if not required:
        return True, 200, ""
    auth = handler.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return False, 401, "unauthorized"
    token = auth[7:].strip()
    if not hmac.compare_digest(token, required):
        return False, 401, "unauthorized"
    return True, 200, ""


def check_json_content_type(handler: BaseHTTPRequestHandler) -> tuple[bool, int, str]:
    ctype = handler.headers.get("Content-Type", "")
    base = ctype.split(";", 1)[0].strip().lower()
    if base != "application/json":
        return False, 415, "unsupported_media_type"
    return True, 200, ""


def read_json_body(handler: BaseHTTPRequestHandler) -> tuple[dict[str, Any] | None, int, str]:
    ok, code, msg = check_headers(handler)
    if not ok:
        return None, code, msg
    ok, code, msg = check_json_content_type(handler)
    if not ok:
        return None, code, msg
    raw_len = handler.headers.get("Content-Length")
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
        data = json.loads(handler.rfile.read(length).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None, 400, "invalid_json"
    if not isinstance(data, dict):
        return None, 400, "json_object_required"
    return data, 200, ""


def send_bytes(
    handler: BaseHTTPRequestHandler,
    code: int,
    content_type: str,
    raw: bytes,
    extra_headers: dict[str, str] | None = None,
) -> None:
    handler.send_response(code)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("Connection", "close")
    if extra_headers:
        for k, v in extra_headers.items():
            handler.send_header(k, v)
    handler.end_headers()
    handler.wfile.write(raw)


def send_json(
    handler: BaseHTTPRequestHandler,
    code: int,
    payload: dict[str, Any],
    extra_headers: dict[str, str] | None = None,
) -> None:
    send_bytes(handler, code, "application/json", json.dumps(payload).encode("utf-8"), extra_headers)
