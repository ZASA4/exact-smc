"""End-to-end integration tests for SMC + Zero-Copy Radix-Paged KV-Cache."""

from __future__ import annotations

import math

from exact_smc.kv import RadixPagedKVCache, dot_score_simd
from exact_smc.smc import ExactSMCEngine


def test_smc_kv_end_to_end_resampling() -> None:
    head_dim = 16
    n_particles = 16
    with (
        ExactSMCEngine(n_particles, ess_tau=0.5, seed=42) as smc,
        RadixPagedKVCache(head_dim=head_dim, tokens_per_page=4, max_pages=64) as kv,
    ):
        root = kv.create_sequence()
        for t in range(8):
            kv.append_token(root, [float(t)] * head_dim, [-float(t)] * head_dim)

        seqs = [root] + [kv.fork_sequence(root) for _ in range(n_particles - 1)]
        for idx, sid in enumerate(seqs):
            kv.append_token(sid, [float(idx + 10)] * head_dim, [float(-idx)] * head_dim)

        step_log_z = [-math.inf] * n_particles
        step_log_z[3] = -0.5
        smc.update_weights(step_log_z)
        did, ancestors = smc.maybe_resample()
        assert did is True
        assert ancestors == [3] * n_particles

        kv.apply_resampling(seqs, ancestors)
        st = kv.stats()
        assert st["zero_copy_bytes_copied"] == 0

        for sid in seqs:
            k_vec, v_vec = kv.read_token(sid, 8)
            assert k_vec[0] == 13.0
            assert v_vec[0] == -3.0

        for sid in seqs:
            kv.release_sequence(sid)
        final_st = kv.stats()
        assert final_st["active_pages"] == 0
        assert final_st["total_allocated_pages"] == final_st["total_reclaimed_pages"]


def test_dot_score_simd_accuracy() -> None:
    q = [float(i) * 0.25 for i in range(64)]
    k = [float(64 - i) * 0.1 for i in range(64)]
    ref = sum(a * b for a, b in zip(q, k))
    got = dot_score_simd(q, k)
    assert abs(ref - got) / max(1.0, abs(ref)) <= 1e-6
