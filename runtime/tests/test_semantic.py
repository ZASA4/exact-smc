"""Adversarial soundness tests for Python semantic verifier bindings."""

from __future__ import annotations

import math
import pytest

from exact_smc.abi import EsmcError
from exact_smc.semantic import (
    ESMC_TOK_COLON,
    ESMC_TOK_EOF,
    ESMC_TOK_EQ,
    ESMC_TOK_IDENT,
    ESMC_TOK_LET,
    ESMC_TOK_LIT_INT,
    ESMC_TOK_LIT_STR,
    ESMC_TOK_SEMI,
    ESMC_TOK_TOOL_CALL,
    ESMC_TOK_TYPE_INT,
    ESMC_TYPE_INT,
    ESMC_TYPE_STR,
    ESMC_TYPE_VOID,
    IncrementalSemanticVerifier,
    PersistentEnv,
    live_env_nodes,
)


def _sample_vocab() -> list[tuple[int, int, int, str]]:
    return [
        (0, ESMC_TOK_LET, ESMC_TYPE_VOID, "let"),
        (1, ESMC_TOK_IDENT, ESMC_TYPE_VOID, "x"),
        (2, ESMC_TOK_COLON, ESMC_TYPE_VOID, ":"),
        (3, ESMC_TOK_TYPE_INT, ESMC_TYPE_INT, "int"),
        (4, ESMC_TOK_EQ, ESMC_TYPE_VOID, "="),
        (5, ESMC_TOK_LIT_INT, ESMC_TYPE_INT, "7"),
        (6, ESMC_TOK_LIT_STR, ESMC_TYPE_STR, "bad"),
        (7, ESMC_TOK_TOOL_CALL, ESMC_TYPE_INT, "allowed_fn"),
        (8, ESMC_TOK_TOOL_CALL, ESMC_TYPE_INT, "forbidden_fn"),
        (9, ESMC_TOK_SEMI, ESMC_TYPE_VOID, ";"),
        (10, ESMC_TOK_EOF, ESMC_TYPE_VOID, "eof"),
    ]


def test_typed_verifier_blocks_type_mismatch_and_forbidden_tools() -> None:
    vocab = _sample_vocab()
    with PersistentEnv() as env:
        env.allow_tool("allowed_fn")
        with IncrementalSemanticVerifier(vocab, initial_env=env) as sem:
            masked = sem.mask_logits([1.0] * len(vocab))
            assert math.isfinite(masked[7])
            assert math.isinf(masked[8]) and masked[8] < 0.0

            for tok in (0, 1, 2, 3, 4):
                sem.advance(tok)
            expr_masked = sem.mask_logits([5.0] * len(vocab))
            assert math.isfinite(expr_masked[5])
            assert math.isinf(expr_masked[6]) and expr_masked[6] < 0.0
            with pytest.raises(EsmcError):
                sem.advance(6)
            sem.advance(5)
            sem.advance(9)
            sem.advance(10)
    assert live_env_nodes() == 0
