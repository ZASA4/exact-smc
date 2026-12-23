"""Full-stack end-to-end integration test across all 5 runtime layers."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

from exact_smc.engine import UnifiedSMCEngine
from exact_smc.semantic import (
    ESMC_TOK_COLON,
    ESMC_TOK_EOF,
    ESMC_TOK_EQ,
    ESMC_TOK_IDENT,
    ESMC_TOK_LET,
    ESMC_TOK_LIT_INT,
    ESMC_TOK_SEMI,
    ESMC_TOK_TYPE_INT,
    ESMC_TYPE_INT,
    ESMC_TYPE_VOID,
    live_env_nodes,
)
from test_model import write_tiny_llama_gguf


def test_unified_engine_and_cli(tmp_path: Path) -> None:
    model_path = tmp_path / "e2e.gguf"
    write_tiny_llama_gguf(model_path)
    vocab = [
        (0, ESMC_TOK_LET, ESMC_TYPE_VOID, "let"),
        (1, ESMC_TOK_IDENT, ESMC_TYPE_VOID, "x"),
        (2, ESMC_TOK_COLON, ESMC_TYPE_VOID, ":"),
        (3, ESMC_TOK_TYPE_INT, ESMC_TYPE_INT, "int"),
        (4, ESMC_TOK_EQ, ESMC_TYPE_VOID, "="),
        (5, ESMC_TOK_LIT_INT, ESMC_TYPE_INT, "42"),
        (6, ESMC_TOK_SEMI, ESMC_TYPE_VOID, ";"),
        (7, ESMC_TOK_EOF, ESMC_TYPE_VOID, "eof"),
    ]
    with UnifiedSMCEngine(str(model_path), vocab, n_particles=4, mem_dim=8) as eng:
        eng.put_contract_fact("mode", "exact")
        res = eng.run_constrained(prompt_token=0, steps=3)
        assert res["zero_copy_bytes_copied"] == 0
        assert math.isfinite(float(res["memory_norm"]))
        assert len(res["tokens"]) == 4  # type: ignore[arg-type]
        assert eng.get_contract_fact("mode") == "exact"
    assert live_env_nodes() == 0

    proc = subprocess.run(
        [sys.executable, "-m", "exact_smc.cli", "--inspect-gguf", str(model_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout)
    assert info["version"] == 3
    assert info["tensor_count"] == 12
