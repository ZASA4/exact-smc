import math

from exact_smc.flash import flash_decode_batched, flash_decode_reference
from exact_smc.kv import RadixPagedKVCache


def test_flash_decode_shared_prefix_parity():
    head_dim = 64
    tpp = 16
    n_particles = 16
    with RadixPagedKVCache(head_dim=head_dim, tokens_per_page=tpp, max_pages=512) as kv:
        root = kv.create_sequence()
        for t in range(496):
            k = [math.sin((t * 13 + d * 3) * 0.02) for d in range(head_dim)]
            v = [math.cos((t * 7 + d * 5) * 0.03) for d in range(head_dim)]
            kv.append_token(root, k, v)
        seqs = [root] + [kv.fork_sequence(root) for _ in range(n_particles - 1)]
        for i, sid in enumerate(seqs):
            for t in range(16):
                k = [math.sin((i * 19 + t * 5 + d) * 0.04) for d in range(head_dim)]
                v = [math.cos((i * 11 + t * 2 + d) * 0.05) for d in range(head_dim)]
                kv.append_token(sid, k, v)
        queries = [
            [math.sin((i * 7 + d * 2) * 0.08) for d in range(head_dim)]
            for i in range(n_particles)
        ]
        got, tel = flash_decode_batched(kv, seqs, queries)
        ref = flash_decode_reference(kv, seqs, queries)
        max_err = max(
            abs(got[i][d] - ref[i][d])
            for i in range(n_particles)
            for d in range(head_dim)
        )
        assert max_err <= 1e-5
        assert tel["prefix_page_read_reduction_pct"] >= 85.0
        assert tel["shared_prefix_pages"] == 31
        for sid in seqs:
            kv.release_sequence(sid)
