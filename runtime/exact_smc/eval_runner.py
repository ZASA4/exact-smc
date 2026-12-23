"""Deterministic 3-domain evaluator comparing Greedy, Local Masking, and ExactSMC."""

from __future__ import annotations

import math
import random
from typing import Sequence

from .eval_domains import SemanticDomain, get_all_domains
from .smc import ExactSMCEngine, log_softmax_valid


def _sample_categorical(rng: random.Random, probs: Sequence[float]) -> int:
    u = rng.random()
    acc = 0.0
    last_nz = 0
    for idx, p in enumerate(probs):
        if p > 0.0:
            last_nz = idx
        acc += p
        if u <= acc:
            return idx
    return last_nz


def _tvd(p_hat: dict[tuple[str, ...], float], p_true: dict[tuple[str, ...], float]) -> float:
    keys = set(p_hat) | set(p_true)
    return 0.5 * sum(abs(p_hat.get(k, 0.0) - p_true.get(k, 0.0)) for k in keys)


def _eval_greedy(domain: SemanticDomain, p_true: dict[tuple[str, ...], float]) -> dict[str, float | int]:
    prefix: tuple[str, ...] = ()
    for _ in range(domain.max_steps):
        probs, lz = log_softmax_valid(domain.step_logits(prefix), domain.valid_mask(prefix))
        if not math.isfinite(lz):
            break
        best = max(range(len(probs)), key=lambda i: probs[i])
        prefix = prefix + (domain.vocab[best],)
    valid = domain.is_valid_sequence(prefix)
    avoided = 0.0 if (prefix and prefix[0] in domain.trap_tokens) else 1.0
    emp = {prefix: 1.0}
    return {
        "validity_rate": 1.0 if valid else 0.0,
        "semantic_violations": 0 if valid else 1,
        "trap_avoidance_rate": avoided,
        "tvd": _tvd(emp, p_true),
    }


def _eval_local_masking(
    domain: SemanticDomain, p_true: dict[tuple[str, ...], float], trials: int, seed: int
) -> dict[str, float | int]:
    rng = random.Random(seed)
    counts: dict[tuple[str, ...], float] = {}
    valid_cnt = 0
    violations = 0
    avoided = 0
    for _ in range(trials):
        prefix: tuple[str, ...] = ()
        for _ in range(domain.max_steps):
            probs, lz = log_softmax_valid(domain.step_logits(prefix), domain.valid_mask(prefix))
            if not math.isfinite(lz):
                break
            prefix = prefix + (domain.vocab[_sample_categorical(rng, probs)],)
        ok = domain.is_valid_sequence(prefix)
        if ok:
            valid_cnt += 1
        else:
            violations += 1
        if not (prefix and prefix[0] in domain.trap_tokens):
            avoided += 1
        counts[prefix] = counts.get(prefix, 0.0) + 1.0
    inv = 1.0 / float(trials)
    emp = {k: v * inv for k, v in counts.items()}
    return {
        "validity_rate": valid_cnt * inv,
        "semantic_violations": violations,
        "trap_avoidance_rate": avoided * inv,
        "tvd": _tvd(emp, p_true),
    }


def _eval_exact_smc(
    domain: SemanticDomain,
    p_true: dict[tuple[str, ...], float],
    n_particles: int,
    trials: int,
    seed: int,
) -> dict[str, float | int]:
    rng = random.Random(seed)
    emp_accum: dict[tuple[str, ...], float] = {}
    valid_weight = 0.0
    violations = 0
    avoided_weight = 0.0

    with ExactSMCEngine(n_particles=n_particles, ess_tau=0.5, seed=seed) as smc:
        for t in range(trials):
            smc.reset(seed + t * 997 + 17)
            paths: list[tuple[str, ...]] = [() for _ in range(n_particles)]
            alive = [True] * n_particles
            for _ in range(domain.max_steps):
                log_zs: list[float] = []
                next_paths: list[tuple[str, ...]] = []
                for i in range(n_particles):
                    if not alive[i]:
                        log_zs.append(-math.inf)
                        next_paths.append(paths[i])
                        continue
                    probs, lz = log_softmax_valid(
                        domain.step_logits(paths[i]), domain.valid_mask(paths[i])
                    )
                    log_zs.append(lz)
                    if not math.isfinite(lz):
                        alive[i] = False
                        next_paths.append(paths[i])
                    else:
                        tok = domain.vocab[_sample_categorical(rng, probs)]
                        next_paths.append(paths[i] + (tok,))
                paths = next_paths
                smc.update_weights(log_zs)
                did_res, ancestors = smc.maybe_resample()
                if did_res:
                    paths = [paths[a] for a in ancestors]
                    alive = [alive[a] for a in ancestors]
            weights = smc.norm_weights()
            w_sum = sum(w for w in weights if w > 0.0)
            w_inv = (1.0 / w_sum) if w_sum > 0.0 else 0.0
            trial_valid = 0.0
            trial_violations = 0
            trial_avoided = 0.0
            for p, w in zip(paths, weights):
                if w <= 0.0:
                    continue
                wn = w * w_inv
                if domain.is_valid_sequence(p):
                    trial_valid += wn
                else:
                    trial_violations += 1
                    violations += 1
                if not (p and p[0] in domain.trap_tokens):
                    trial_avoided += wn
                emp_accum[p] = emp_accum.get(p, 0.0) + wn
            valid_weight += 1.0 if (trial_violations == 0 and trial_valid > 0.0) else trial_valid
            avoided_weight += trial_avoided

    inv = 1.0 / float(trials)
    emp = {k: v * inv for k, v in emp_accum.items()}
    return {
        "validity_rate": valid_weight * inv,
        "semantic_violations": violations,
        "trap_avoidance_rate": avoided_weight * inv,
        "tvd": _tvd(emp, p_true),
    }


def evaluate_domain(
    domain: SemanticDomain, trials: int = 128, seed: int = 42
) -> dict[str, object]:
    p_true = domain.exact_posterior()
    return {
        "domain": domain.name,
        "description": domain.description,
        "num_valid_paths": len(p_true),
        "methods": {
            "greedy": _eval_greedy(domain, p_true),
            "local_masking": _eval_local_masking(domain, p_true, trials=trials, seed=seed),
            "exact_smc_n16": _eval_exact_smc(domain, p_true, n_particles=16, trials=trials, seed=seed + 101),
            "exact_smc_n64": _eval_exact_smc(domain, p_true, n_particles=64, trials=trials, seed=seed + 202),
        },
    }


def run_all_evals(trials: int = 128, seed: int = 42) -> dict[str, object]:
    domains = get_all_domains()
    results = [
        evaluate_domain(d, trials=trials, seed=seed + idx * 1009)
        for idx, d in enumerate(domains)
    ]
    return {
        "trials": trials,
        "seed": seed,
        "domains": {str(r["domain"]): r for r in results},
    }
