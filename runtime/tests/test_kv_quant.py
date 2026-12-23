"""Tests for Q8_0/Q4_0 Quantized Radix-Paged KV-Cache with FP32 Attention Sinks."""

from __future__ import annotations

import math

from exact_smc.kv_quant import ESMC_KV_Q4_0, ESMC_KV_Q8_0, QuantRadixPagedKVCache


def _check_mode(mode: int, min_ratio: float) -> None:
    hd = 128
    with QuantRadixPagedKVCache(mode=mode, head_dim=hd, tokens_per_page=16, sink_tokens=4) as kv:
        root = kv.create_sequence()
        for t in range(256):
            k = [math.sin((t * 7 + d) * 0.05) for d in range(hd)]
            v = [math.cos((t * 5 + d) * 0.03) for d in range(hd)]
            kv.append_token(root, k, v)
        seqs = [root] + [kv.fork_sequence(root) for _ in range(15)]
        kv.apply_resampling(seqs, [i % 4 for i in range(16)])
        st = kv.stats()
        assert st["zero_copy_bytes_copied"] == 0
        assert st["compression_ratio"] >= min_ratio
        q = [0.25] * (16 * hd)
        out = kv.flash_decode(seqs, q, 1.0 / math.sqrt(hd))
        assert len(out) == 16 * hd
        assert all(math.isfinite(x) for x in out)
        for sid in seqs:
            kv.release_sequence(sid)


def test_quant_kv_q8_and_q4() -> None:
    _check_mode(ESMC_KV_Q8_0, 3.5)
    _check_mode(ESMC_KV_Q4_0, 6.0)
