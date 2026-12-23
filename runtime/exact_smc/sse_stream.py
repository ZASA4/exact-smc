"""SSE streaming serializer for OpenAI-compatible chat completions with PCEC receipt."""

from __future__ import annotations

import json
import time
from typing import Any


def build_sse_payload(
    text: str,
    model_name: str,
    cert: dict[str, str],
    meta: dict[str, Any],
) -> bytes:
    """Serialize token chunks, a signed PCEC receipt event, and terminal DONE frame."""
    now = int(time.time())
    cid = f"esmc-{now}"
    frames: list[str] = []
    words = text.split(" ")
    for idx, word in enumerate(words):
        piece = word if idx == 0 else f" {word}"
        chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": now,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": piece} if idx == 0 else {"content": piece},
                    "finish_reason": None,
                }
            ],
        }
        frames.append(f"data: {json.dumps(chunk)}\n\n")

    final_chunk = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": now,
        "model": model_name,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    frames.append(f"data: {json.dumps(final_chunk)}\n\n")

    receipt = {"pcec_certificate": cert, "exact_smc": meta}
    frames.append(f"event: pcec_receipt\ndata: {json.dumps(receipt)}\n\n")
    frames.append("data: [DONE]\n\n")
    return "".join(frames).encode("utf-8")
