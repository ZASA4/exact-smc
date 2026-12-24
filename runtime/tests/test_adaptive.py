"""Python tests for Anytime Adaptive-N ExactSMC."""

from __future__ import annotations

from exact_smc.adaptive import eval_adaptive_mixed_chain


def test_adaptive_smc_savings_and_unbiased_tvd() -> None:
    res = eval_adaptive_mixed_chain(seed=0x20261224, trials=2048)
    assert res["violations"] == 0
    assert res["tvd"] < 0.015
    assert res["savings_pct"] >= 45.0
