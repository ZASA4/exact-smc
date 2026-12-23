"""Unified runtime: GGUF v3, BPE Tokenizer, Radix KV, Semantic Verifier, SMC, Memory, and PCEC."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from .gguf import GgufFile
from .memory import LyapunovFastState
from .metal import metal_available
from .model import GGUFTransformer
from .pcec import DEFAULT_HMAC_KEY, build_pcec, sha256_bytes
from .semantic import IncrementalSemanticVerifier, PersistentEnv
from .smc import ExactSMCEngine, log_softmax_valid
from .tokenizer import GgufTokenizer


class UnifiedSMCEngine:
    def __init__(
        self,
        gguf_path: str,
        vocab: Sequence[tuple[int, int, int, str]] | None = None,
        n_particles: int = 8,
        mem_dim: int = 16,
        allowed_tools: Sequence[str] = (),
        seed: int = 42,
        ess_tau: float = 0.5,
        hmac_key: bytes = DEFAULT_HMAC_KEY,
    ) -> None:
        self._gguf_path = gguf_path
        self._gguf = GgufFile(gguf_path)
        self._model = GGUFTransformer(self._gguf, tokens_per_page=8, max_pages_per_layer=64)
        self._smc = ExactSMCEngine(n_particles=n_particles, ess_tau=ess_tau, seed=seed)
        self._mem = LyapunovFastState(dim=mem_dim, alpha=0.99, beta=0.5)
        self._root_env = PersistentEnv()
        self._allowed_tools = tuple(sorted(allowed_tools))
        for tool in self._allowed_tools:
            self._root_env.allow_tool(tool)
        if vocab is None:
            with GgufTokenizer(self._gguf) as tok:
                self._vocab = tok.build_sem_vocab()
        else:
            self._vocab = list(vocab)
        self.n_particles = n_particles
        self._seed = seed
        self._ess_tau = ess_tau
        self._hmac_key = hmac_key

    def _gguf_header_hash(self) -> bytes:
        with Path(self._gguf_path).open("rb") as fh:
            header = fh.read(4096)
        return sha256_bytes(header)

    def run_constrained(self, prompt_token: int, steps: int = 3) -> dict[str, object]:
        base_seq = self._model.create_seq()
        base_logits = self._model.decode_step(base_seq, prompt_token, 0)
        seqs = [base_seq] + [self._model.fork_seq(base_seq) for _ in range(self.n_particles - 1)]
        base_sem = IncrementalSemanticVerifier(self._vocab, initial_env=self._root_env)
        sems = [base_sem] + [base_sem.fork() for _ in range(self.n_particles - 1)]
        tokens_hist: list[list[int]] = [[prompt_token] for _ in range(self.n_particles)]
        ess_trace: list[dict[str, object]] = []

        try:
            cur_logits = [list(base_logits) for _ in range(self.n_particles)]
            for step in range(1, steps + 1):
                log_zs: list[float] = []
                for i in range(self.n_particles):
                    mask_words = sems[i].compile_bitmask()
                    vmask = [
                        (mask_words[v >> 6] >> (v & 63)) & 1
                        for v in range(len(self._vocab))
                    ]
                    probs, lz = log_softmax_valid(cur_logits[i], vmask)
                    log_zs.append(lz)
                    if math.isfinite(lz):
                        best_tok = max(range(len(probs)), key=lambda idx: probs[idx])
                        sems[i].advance(best_tok)
                        tokens_hist[i].append(best_tok)
                        if step < steps:
                            cur_logits[i] = self._model.decode_step(seqs[i], best_tok, step)
                ess = self._smc.update_weights(log_zs)
                did_resample, ancestors = self._smc.maybe_resample()
                ess_trace.append({"step": step, "ess": round(ess, 6), "resampled": did_resample})
                if did_resample:
                    self._model.resample_seqs(seqs, ancestors)
                    tokens_hist = [list(tokens_hist[a]) for a in ancestors]
                    new_sems = [sems[a].fork() for a in ancestors]
                    for s in sems:
                        s.close()
                    sems = new_sems
                key = [float((step + j) % 5 + 1) for j in range(self._mem.dim)]
                val = [ess / max(1.0, float(self.n_particles))] * self._mem.dim
                self._mem.delta_update(key, val)

            stats = self._model.kv_stats()
            mem_norm = self._mem.frobenius_norm
            out_tokens = tokens_hist[0]
            leaves = [
                self._gguf_header_hash(),
                sha256_bytes(json.dumps({"tools": self._allowed_tools, "vocab": len(self._vocab)}).encode()),
                sha256_bytes(
                    json.dumps({"seed": self._seed, "n": self.n_particles, "tau": self._ess_tau}).encode()
                ),
                sha256_bytes(json.dumps(ess_trace, sort_keys=True).encode()),
                sha256_bytes(json.dumps(out_tokens).encode()),
                sha256_bytes(f"{mem_norm:.6f}".encode()),
            ]
            pcec = build_pcec(leaves, hmac_key=self._hmac_key)
            return {
                "tokens": out_tokens,
                "zero_copy_bytes_copied": stats["zero_copy_bytes_copied"],
                "memory_norm": mem_norm,
                "ess": self._smc.ess,
                "metal_available": metal_available(),
                "pcec": pcec,
            }
        finally:
            for s in sems:
                s.close()
            for sid in seqs:
                self._model.release_seq(sid)

    def put_contract_fact(self, key: str, value: str) -> None:
        self._mem.put_fact(key, value)

    def get_contract_fact(self, key: str) -> str:
        return self._mem.get_fact(key)

    def close(self) -> None:
        self._root_env.close()
        self._mem.close()
        self._smc.close()
        self._model.close()
        self._gguf.close()

    def __enter__(self) -> UnifiedSMCEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
