import math
import random

from exact_smc.twisted import TwistedSMCEngine


def test_telescoping_identity_machine_precision():
    n = 16
    rng = random.Random(12345)
    expected = [0.0] * n
    with TwistedSMCEngine(n_particles=n, tau_min=0.3, tau_max=0.7, seed=99) as eng:
        for _ in range(6):
            lz = [-2.5 * rng.random() for _ in range(n)]
            lp = [(rng.random() - 0.5) * 6.0 for _ in range(n)]
            for i in range(n):
                expected[i] += lz[i]
            ess, tau = eng.step(lz, lp)
            assert math.isfinite(ess) and 0.3 <= tau <= 0.7
        eng.finalize()
        got = eng.log_weights()
        max_err = max(abs(a - b) for a, b in zip(got, expected))
        assert max_err <= 1e-12


def test_dead_end_pruning_and_unbiased_tvd():
    p_trap = 0.85
    s_trap, s_good = 0.02, 0.90
    true_trap = (p_trap * s_trap) / (p_trap * s_trap + (1.0 - p_trap) * s_good)
    psi0, psi1 = math.sqrt(s_trap), math.sqrt(s_good)
    z_tw = p_trap * psi0 + (1.0 - p_trap) * psi1
    q_trap = (p_trap * psi0) / z_tw
    log_z = math.log(z_tw)

    trials = 128
    sum_tvd = 0.0
    n = 64
    with TwistedSMCEngine(n_particles=n, tau_min=0.3, tau_max=0.8, seed=7) as eng:
        for t in range(trials):
            eng.reset(seed=1000 + t)
            rng = random.Random(5000 + t)
            xs = [0 if ((i + rng.random()) / n) < q_trap else 1 for i in range(n)]
            lps = [math.log(psi0 if x == 0 else psi1) for x in xs]
            lzs = [log_z - lp for lp in lps]
            eng.step(lzs, lps)
            did, anc = eng.maybe_resample_stratified()
            if did:
                xs = [xs[a] for a in anc]
            eng.step([math.log(s_trap if x == 0 else s_good) for x in xs], [0.0] * n)
            eng.finalize()
            ws = eng.norm_weights()
            assert abs(sum(ws) - 1.0) <= 1e-9
            p_hat = sum(w for x, w in zip(xs, ws) if x == 0)
            sum_tvd += abs(p_hat - true_trap)
    mean_tvd = sum_tvd / trials
    assert mean_tvd < abs(p_trap - true_trap) / 15.0
