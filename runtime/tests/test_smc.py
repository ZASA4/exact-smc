"""Convergence and dead-end stability tests for Python ExactSMCEngine wrapper."""

from __future__ import annotations

import math
import random

from exact_smc.smc import ExactSMCEngine, log_softmax_valid


def test_log_softmax_valid_and_dead_end() -> None:
    probs, log_z = log_softmax_valid([1.0, 2.0, 3.0], [1, 0, 1])
    assert math.isfinite(log_z) and log_z < 0.0
    assert probs[1] == 0.0
    assert abs(sum(probs) - 1.0) < 1e-5

    dead_probs, dead_lz = log_softmax_valid([1.0, 2.0, 3.0], [0, 0, 0])
    assert math.isinf(dead_lz) and dead_lz < 0.0
    assert dead_probs == [0.0, 0.0, 0.0]


def test_smc_tvd_beats_local_masking() -> None:
    p0 = 0.8
    p1_given_0 = 0.05
    p1_given_1 = 0.90
    true_post0 = (p0 * p1_given_0) / (p0 * p1_given_0 + (1.0 - p0) * p1_given_1)
    tvd_local = abs(p0 - true_post0)
    assert tvd_local > 0.15

    n = 1024
    rng = random.Random(12345)
    errors = []
    with ExactSMCEngine(n, ess_tau=0.5, seed=77) as eng:
        for trial in range(16):
            eng.reset(100 + trial)
            x0 = [0 if rng.random() < p0 else 1 for _ in range(n)]
            log_z = [math.log(p1_given_0 if v == 0 else p1_given_1) for v in x0]
            ess = eng.update_weights(log_z)
            assert math.isfinite(ess) and ess > 0.0
            did, anc = eng.maybe_resample()
            if did:
                x0 = [x0[a] for a in anc]
            weights = eng.norm_weights()
            p_hat0 = sum(w for v, w in zip(x0, weights) if v == 0)
            errors.append(abs(p_hat0 - true_post0))
    assert (sum(errors) / len(errors)) < 0.03


def test_dead_end_pruning() -> None:
    with ExactSMCEngine(8, ess_tau=0.5, seed=9) as eng:
        inc = [-math.inf] * 8
        inc[5] = -1.0
        ess = eng.update_weights(inc)
        assert abs(ess - 1.0) < 1e-6
        did, anc = eng.maybe_resample()
        assert did is True
        assert anc == [5] * 8
