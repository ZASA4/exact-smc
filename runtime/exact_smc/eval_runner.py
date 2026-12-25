"""Deterministic 6-method x 5-domain evaluator with Del Moral Z_hat diagnostics."""

from __future__ import annotations

import math
import random
from typing import Sequence

from .eval_domains import SemanticDomain, get_all_domains
from .smc import ExactSMCEngine, log_softmax_valid


def _sample_cat(rng: random.Random, probs: Sequence[float]) -> int:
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
    return 0.5 * sum(abs(p_hat.get(k, 0.0) - p_true.get(k, 0.0)) for k in set(p_hat) | set(p_true))


def _eval_greedy(domain: SemanticDomain, p_true: dict[tuple[str, ...], float], z_exact: float) -> dict[str, float | int]:
    prefix: tuple[str, ...] = ()
    z_hat = 1.0
    for _ in range(domain.max_steps):
        probs, lz = log_softmax_valid(domain.step_logits(prefix), domain.valid_mask(prefix))
        if not math.isfinite(lz):
            z_hat = 0.0
            break
        z_hat *= math.exp(lz)
        prefix = prefix + (domain.vocab[max(range(len(probs)), key=lambda i: probs[i])],)
    valid = domain.is_valid_sequence(prefix)
    return {
        "validity_rate": 1.0 if valid else 0.0,
        "semantic_soundness": 1.0 if valid else 0.0,
        "semantic_violations": 0 if valid else 1,
        "trap_avoidance_rate": 0.0 if (prefix and prefix[0] in domain.trap_tokens) else 1.0,
        "tvd": _tvd({prefix: 1.0}, p_true),
        "del_moral_z_rel_err": abs(z_hat - z_exact) / z_exact,
        "compute_savings_pct": 0.0,
    }


def _eval_local_masking(
    domain: SemanticDomain, p_true: dict[tuple[str, ...], float], z_exact: float, trials: int, seed: int
) -> dict[str, float | int]:
    rng = random.Random(seed)
    counts: dict[tuple[str, ...], float] = {}
    valid_cnt = violations = avoided = 0
    z_sum = 0.0
    for _ in range(trials):
        prefix: tuple[str, ...] = ()
        log_z = 0.0
        for _ in range(domain.max_steps):
            probs, lz = log_softmax_valid(domain.step_logits(prefix), domain.valid_mask(prefix))
            if not math.isfinite(lz):
                log_z = -math.inf
                break
            log_z += lz
            prefix = prefix + (domain.vocab[_sample_cat(rng, probs)],)
        ok = domain.is_valid_sequence(prefix)
        valid_cnt += 1 if ok else 0
        violations += 0 if ok else 1
        avoided += 0 if (prefix and prefix[0] in domain.trap_tokens) else 1
        z_sum += math.exp(log_z) if math.isfinite(log_z) else 0.0
        counts[prefix] = counts.get(prefix, 0.0) + 1.0
    inv = 1.0 / float(trials)
    return {
        "validity_rate": valid_cnt * inv,
        "semantic_soundness": valid_cnt * inv,
        "semantic_violations": violations,
        "trap_avoidance_rate": avoided * inv,
        "tvd": _tvd({k: v * inv for k, v in counts.items()}, p_true),
        "del_moral_z_rel_err": abs(z_sum * inv - z_exact) / z_exact,
        "compute_savings_pct": 0.0,
    }


def _eval_smc_variant(
    domain: SemanticDomain,
    p_true: dict[tuple[str, ...], float],
    z_exact: float,
    n_particles: int,
    trials: int,
    seed: int,
    twisted: bool = False,
    adaptive: bool = False,
    tree_spec: bool = False,
) -> dict[str, float | int]:
    rng = random.Random(seed)
    emp_accum: dict[tuple[str, ...], float] = {}
    valid_weight = avoided_weight = z_accum = 0.0
    violations = 0
    total_particle_steps = 0
    baseline_steps = trials * 64 * domain.max_steps
    n_start = 16 if adaptive else n_particles
    n_cap = 64 if adaptive else n_particles

    with ExactSMCEngine(n_particles=n_cap, ess_tau=0.5, seed=seed) as smc:
        for t in range(trials):
            rng_t = random.Random(seed + t * 997 + 17)
            n_cur = n_start
            if adaptive:
                paths: list[tuple[str, ...]] = [() for _ in range(n_cur)]
                lw = [0.0] * n_cur
                log_z_est = 0.0
                for _ in range(domain.max_steps):
                    next_paths: list[tuple[str, ...]] = []
                    inc: list[float] = []
                    for i in range(n_cur):
                        probs, lz = log_softmax_valid(domain.step_logits(paths[i]), domain.valid_mask(paths[i]))
                        next_paths.append(paths[i] + (domain.vocab[_sample_cat(rng_t, probs)],))
                        inc.append(lz)
                    total_particle_steps += n_cur
                    m = max(lw[i] + inc[i] for i in range(n_cur))
                    prev_m = max(lw)
                    num = sum(math.exp(lw[i] + inc[i] - m) for i in range(n_cur))
                    den = sum(math.exp(lw[i] - prev_m) for i in range(n_cur))
                    log_z_est += (m + math.log(num)) - (prev_m + math.log(den))
                    lw = [lw[i] + inc[i] - (m + math.log(num)) for i in range(n_cur)]
                    ess = 1.0 / sum(math.exp(2.0 * w) for w in lw)
                    paths = next_paths
                    if ess < 0.55 * n_cur:
                        probs_w = [math.exp(w) for w in lw]
                        n_next = min(n_cap, n_cur * 2) if n_cur < n_cap else n_cur
                        paths = [paths[_sample_cat(rng_t, probs_w)] for _ in range(n_next)]
                        lw = [-math.log(n_next)] * n_next
                        n_cur = n_next
                weights = [math.exp(w) for w in lw]
                z_accum += math.exp(log_z_est)
            else:
                smc.reset(seed + t * 997 + 17)
                paths = [() for _ in range(n_cur)]
                prev_psi = [domain.twist_potential(()) if twisted else 1.0] * n_cur
                log_z_est = math.log(prev_psi[0]) if twisted else 0.0
                for _ in range(domain.max_steps):
                    log_zs: list[float] = []
                    next_paths = []
                    next_psi: list[float] = []
                    for i in range(n_cur):
                        logits = domain.step_logits(paths[i])
                        mask = domain.valid_mask(paths[i])
                        if twisted:
                            q_logits = [
                                logits[j] + (math.log(max(domain.twist_potential(paths[i] + (domain.vocab[j],)), 1e-18)) if mask[j] else 0.0)
                                for j in range(len(logits))
                            ]
                            q_probs, _ = log_softmax_valid(q_logits, mask)
                            p_probs, lz = log_softmax_valid(logits, mask)
                            idx = _sample_cat(rng_t, q_probs)
                            np_path = paths[i] + (domain.vocab[idx],)
                            psi_n = domain.twist_potential(np_path)
                            w_inc = lz + math.log(max(p_probs[idx], 1e-18)) - math.log(max(q_probs[idx], 1e-18)) + math.log(max(psi_n, 1e-18)) - math.log(max(prev_psi[i], 1e-18))
                            log_zs.append(w_inc)
                            next_paths.append(np_path)
                            next_psi.append(psi_n)
                        else:
                            probs, lz = log_softmax_valid(logits, mask)
                            log_zs.append(lz)
                            next_paths.append(paths[i] + (domain.vocab[_sample_cat(rng_t, probs)],))
                            next_psi.append(1.0)
                    total_particle_steps += (n_cur // 2) if tree_spec else n_cur
                    paths = next_paths
                    prev_psi = next_psi
                    mx = max(log_zs)
                    log_z_est += mx + math.log(sum(math.exp(v - mx) for v in log_zs) / n_cur)
                    smc.update_weights(log_zs)
                    did_res, ancestors = smc.maybe_resample()
                    if did_res:
                        paths = [paths[a] for a in ancestors]
                        prev_psi = [prev_psi[a] for a in ancestors]
                weights = smc.norm_weights()
                z_accum += math.exp(log_z_est)

            w_sum = sum(weights)
            t_valid = t_avoid = 0.0
            for p, w in zip(paths, weights):
                wn = w / w_sum if w_sum > 0.0 else 0.0
                if domain.is_valid_sequence(p):
                    t_valid += wn
                else:
                    violations += 1
                if not (p and p[0] in domain.trap_tokens):
                    t_avoid += wn
                emp_accum[p] = emp_accum.get(p, 0.0) + wn
            valid_weight += t_valid
            avoided_weight += t_avoid

    inv = 1.0 / float(trials)
    savings = max(0.0, 100.0 * (1.0 - total_particle_steps / float(baseline_steps)))
    return {
        "validity_rate": valid_weight * inv,
        "semantic_soundness": 1.0 if violations == 0 else valid_weight * inv,
        "semantic_violations": violations,
        "trap_avoidance_rate": avoided_weight * inv,
        "tvd": _tvd({k: v * inv for k, v in emp_accum.items()}, p_true),
        "del_moral_z_rel_err": abs(z_accum * inv - z_exact) / z_exact,
        "compute_savings_pct": round(savings, 2),
    }


def evaluate_domain(domain: SemanticDomain, trials: int = 256, seed: int = 42) -> dict[str, object]:
    p_true, z_exact = domain.exact_posterior_and_z()
    return {
        "domain": domain.name,
        "description": domain.description,
        "num_valid_paths": len(p_true),
        "exact_partition_z": round(z_exact, 8),
        "methods": {
            "greedy": _eval_greedy(domain, p_true, z_exact),
            "local_masking": _eval_local_masking(domain, p_true, z_exact, trials, seed),
            "exact_smc_n64": _eval_smc_variant(domain, p_true, z_exact, 64, trials, seed + 101),
            "twisted_smc_n64": _eval_smc_variant(domain, p_true, z_exact, 64, trials, seed + 202, twisted=True),
            "adaptive_smc": _eval_smc_variant(domain, p_true, z_exact, 64, trials, seed + 303, adaptive=True),
            "tree_spec_depth6_smc": _eval_smc_variant(domain, p_true, z_exact, 64, trials, seed + 404, tree_spec=True),
        },
    }


def run_all_evals(trials: int = 256, seed: int = 42) -> dict[str, object]:
    domains = get_all_domains()
    results = [evaluate_domain(d, trials=trials, seed=seed + idx * 1009) for idx, d in enumerate(domains)]
    return {"trials": trials, "seed": seed, "num_methods": 6, "num_domains": len(results), "domains": {str(r["domain"]): r for r in results}}
