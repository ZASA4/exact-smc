"""Tests for lossless Speculative ExactSMC Python bridge."""

from __future__ import annotations

import math

from exact_smc.speculative import verify_speculative_step


def test_speculative_aligned_and_invalid_draft() -> None:
    logits = [1.0, 0.5, -0.5, 2.0] * 4
    mask = [1, 1, 1, 0] * 4
    exps = [math.exp(x) for x in [1.0, 0.5, -0.5]]
    z = sum(exps)
    p = [e / z for e in exps] + [0.0]
    res = verify_speculative_step([0, 1, 0, 2], p * 4, logits, mask, 4, seed=123)
    assert res["accepted_count"] == 4
    assert res["rewind_steps"] == 0
    assert not res["dead_end"]
    assert math.isfinite(float(res["delta_log_weight"]))

    bad = verify_speculative_step([3, 3, 3, 3], [0.0, 0.0, 0.0, 1.0] * 4, logits, mask, 4, seed=99)
    assert bad["accepted_count"] == 0
    assert bad["emitted_count"] == 1
    assert bad["emitted_tokens"][0] in {0, 1, 2}
