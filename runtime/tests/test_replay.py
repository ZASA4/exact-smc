"""Tests for bit-exact deterministic forensic replay envelopes."""

from __future__ import annotations

import hashlib

from exact_smc.pcec import ed25519_keypair
from exact_smc.replay import record_replay_envelope, verify_replay_envelope


def test_replay_bit_exact_and_tamper_detection() -> None:
    _, sk = ed25519_keypair(bytes(range(32)))
    g_h = hashlib.sha256(b"gguf-header").digest()
    p_h = hashlib.sha256(b"policy").digest()
    doc = record_replay_envelope(
        seed=0xDEADBEEF, vocab_size=512, n_particles=16,
        gguf_header_sha256=g_h, policy_sha256=p_h,
        prompt_tokens=[1, 2, 3, 4], max_new_tokens=12, ed25519_sk=sk,
    )
    assert verify_replay_envelope(doc) == 0

    bad_seed = dict(doc, seed=doc["seed"] ^ 1)
    assert verify_replay_envelope(bad_seed) != 0

    bad_prompt = dict(doc, prompt_tokens=[1, 9, 3, 4])
    assert verify_replay_envelope(bad_prompt) != 0

    bad_out = dict(doc, output_tokens=[doc["output_tokens"][0] ^ 1] + doc["output_tokens"][1:])
    assert verify_replay_envelope(bad_out) != 0
