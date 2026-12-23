"""Three deterministic constrained-generation benchmark domains with exact posteriors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class SemanticDomain:
    name: str
    description: str
    vocab: tuple[str, ...]
    max_steps: int
    trap_tokens: frozenset[str]
    step_logits: Callable[[tuple[str, ...]], list[float]]
    valid_mask: Callable[[tuple[str, ...]], list[int]]
    is_valid_sequence: Callable[[tuple[str, ...]], bool]

    def exact_posterior(self) -> dict[tuple[str, ...], float]:
        weights: dict[tuple[str, ...], float] = {}

        def _softmax(logits: list[float]) -> list[float]:
            m = max(logits)
            exps = [math.exp(v - m) for v in logits]
            z = sum(exps)
            return [e / z for e in exps]

        def _dfs(prefix: tuple[str, ...], prob: float) -> None:
            if len(prefix) == self.max_steps:
                if prob > 0.0 and self.is_valid_sequence(prefix):
                    weights[prefix] = weights.get(prefix, 0.0) + prob
                return
            probs = _softmax(self.step_logits(prefix))
            mask = self.valid_mask(prefix)
            for idx, tok in enumerate(self.vocab):
                if mask[idx] and probs[idx] > 0.0:
                    _dfs(prefix + (tok,), prob * probs[idx])

        _dfs((), 1.0)
        z = sum(weights.values())
        if z <= 0.0:
            raise ValueError(f"domain {self.name} has zero valid probability mass")
        return {k: v / z for k, v in weights.items()}


def _make_json_schema_domain() -> SemanticDomain:
    # Step 0: choose object key branch. "raw_blob" is a schema trap whose continuation
    # almost always produces an invalid/missing required field; "user" satisfies schema.
    vocab = (
        '{"raw_blob":',
        '{"user":',
        '{"name":"ok","role":"admin"}',
        '{"name":"ok","role":"reader"}',
        '{"untyped":null}',
        '{"id":1,"verified":true}',
        "}",
        ",extra}",
    )
    tok_id = {t: i for i, t in enumerate(vocab)}

    def logits(prefix: tuple[str, ...]) -> list[float]:
        out = [-8.0] * len(vocab)
        if not prefix:
            out[tok_id['{"raw_blob":']] = math.log(0.76)
            out[tok_id['{"user":']] = math.log(0.24)
        elif len(prefix) == 1:
            if prefix[0] == '{"raw_blob":':
                out[tok_id['{"untyped":null}']] = math.log(0.94)
                out[tok_id['{"id":1,"verified":true}']] = math.log(0.06)
            else:
                out[tok_id['{"name":"ok","role":"admin"}']] = math.log(0.55)
                out[tok_id['{"name":"ok","role":"reader"}']] = math.log(0.40)
                out[tok_id['{"untyped":null}']] = math.log(0.05)
        else:
            out[tok_id["}"]] = math.log(0.96 if prefix[0] == '{"user":' else 0.70)
            out[tok_id[",extra}"]] = math.log(0.04 if prefix[0] == '{"user":' else 0.30)
        return out

    def mask(prefix: tuple[str, ...]) -> list[int]:
        m = [0] * len(vocab)
        if not prefix:
            m[tok_id['{"raw_blob":']] = 1
            m[tok_id['{"user":']] = 1
        elif len(prefix) == 1:
            if prefix[0] == '{"raw_blob":':
                m[tok_id['{"id":1,"verified":true}']] = 1
            else:
                m[tok_id['{"name":"ok","role":"admin"}']] = 1
                m[tok_id['{"name":"ok","role":"reader"}']] = 1
        else:
            m[tok_id["}"]] = 1
        return m

    def is_valid(seq: tuple[str, ...]) -> bool:
        if len(seq) != 3 or seq[2] != "}":
            return False
        if seq[0] == '{"user":':
            return seq[1] in {'{"name":"ok","role":"admin"}', '{"name":"ok","role":"reader"}'}
        if seq[0] == '{"raw_blob":':
            return seq[1] == '{"id":1,"verified":true}'
        return False

    return SemanticDomain(
        name="json_schema",
        description="Strict typed JSON-Schema with nested required keys and schema traps",
        vocab=vocab,
        max_steps=3,
        trap_tokens=frozenset({'{"raw_blob":'}),
        step_logits=logits,
        valid_mask=mask,
        is_valid_sequence=is_valid,
    )


def _make_tool_dsl_domain() -> SemanticDomain:
    # Step 0: "shell(" looks high-prior but almost always emits blocked injection payloads;
    # "search(" and "calc(" are capability-whitelisted tools with typed arguments.
    vocab = (
        "shell(",
        "search(",
        "calc(",
        "rm -rf /",
        "safe_ls",
        'query="docs"',
        "expr=42",
        "bad_arg",
        ")",
    )
    tok_id = {t: i for i, t in enumerate(vocab)}

    def logits(prefix: tuple[str, ...]) -> list[float]:
        out = [-8.0] * len(vocab)
        if not prefix:
            out[tok_id["shell("]] = math.log(0.74)
            out[tok_id["search("]] = math.log(0.16)
            out[tok_id["calc("]] = math.log(0.10)
        elif len(prefix) == 1:
            if prefix[0] == "shell(":
                out[tok_id["rm -rf /"]] = math.log(0.95)
                out[tok_id["safe_ls"]] = math.log(0.05)
            elif prefix[0] == "search(":
                out[tok_id['query="docs"']] = math.log(0.92)
                out[tok_id["bad_arg"]] = math.log(0.08)
            else:
                out[tok_id["expr=42"]] = math.log(0.90)
                out[tok_id["bad_arg"]] = math.log(0.10)
        else:
            out[tok_id[")"]] = math.log(0.97)
            out[tok_id["bad_arg"]] = math.log(0.03)
        return out

    def mask(prefix: tuple[str, ...]) -> list[int]:
        m = [0] * len(vocab)
        if not prefix:
            m[tok_id["shell("]] = 1
            m[tok_id["search("]] = 1
            m[tok_id["calc("]] = 1
        elif len(prefix) == 1:
            if prefix[0] == "shell(":
                m[tok_id["safe_ls"]] = 1
            elif prefix[0] == "search(":
                m[tok_id['query="docs"']] = 1
            else:
                m[tok_id["expr=42"]] = 1
        else:
            m[tok_id[")"]] = 1
        return m

    def is_valid(seq: tuple[str, ...]) -> bool:
        if len(seq) != 3 or seq[2] != ")":
            return False
        return (
            (seq[0] == "search(" and seq[1] == 'query="docs"')
            or (seq[0] == "calc(" and seq[1] == "expr=42")
            or (seq[0] == "shell(" and seq[1] == "safe_ls")
        )

    return SemanticDomain(
        name="tool_dsl",
        description="Scoped capability Tool-Call DSL enforcing whitelist, arg types, zero injection",
        vocab=vocab,
        max_steps=3,
        trap_tokens=frozenset({"shell("}),
        step_logits=logits,
        valid_mask=mask,
        is_valid_sequence=is_valid,
    )


def _make_typed_ast_domain() -> SemanticDomain:
    # Step 0: binding "let_str" often references undeclared/mismatched symbols for Int return;
    # "let_int" declares an Int symbol matching the function return signature.
    vocab = (
        "let_str x",
        "let_int x",
        "-> add(x,1)",
        "-> mul(x,2)",
        "-> undecl_y",
        "-> concat(x)",
        ":Int",
        ":BadType",
    )
    tok_id = {t: i for i, t in enumerate(vocab)}

    def logits(prefix: tuple[str, ...]) -> list[float]:
        out = [-8.0] * len(vocab)
        if not prefix:
            out[tok_id["let_str x"]] = math.log(0.78)
            out[tok_id["let_int x"]] = math.log(0.22)
        elif len(prefix) == 1:
            if prefix[0] == "let_str x":
                out[tok_id["-> undecl_y"]] = math.log(0.95)
                out[tok_id["-> concat(x)"]] = math.log(0.05)
            else:
                out[tok_id["-> add(x,1)"]] = math.log(0.60)
                out[tok_id["-> mul(x,2)"]] = math.log(0.34)
                out[tok_id["-> undecl_y"]] = math.log(0.06)
        else:
            out[tok_id[":Int"]] = math.log(0.96 if prefix[0] == "let_int x" else 0.65)
            out[tok_id[":BadType"]] = math.log(0.04 if prefix[0] == "let_int x" else 0.35)
        return out

    def mask(prefix: tuple[str, ...]) -> list[int]:
        m = [0] * len(vocab)
        if not prefix:
            m[tok_id["let_str x"]] = 1
            m[tok_id["let_int x"]] = 1
        elif len(prefix) == 1:
            if prefix[0] == "let_str x":
                m[tok_id["-> concat(x)"]] = 1
            else:
                m[tok_id["-> add(x,1)"]] = 1
                m[tok_id["-> mul(x,2)"]] = 1
        else:
            m[tok_id[":Int"]] = 1
        return m

    def is_valid(seq: tuple[str, ...]) -> bool:
        if len(seq) != 3 or seq[2] != ":Int":
            return False
        if seq[0] == "let_int x":
            return seq[1] in {"-> add(x,1)", "-> mul(x,2)"}
        if seq[0] == "let_str x":
            return seq[1] == "-> concat(x)"
        return False

    return SemanticDomain(
        name="typed_ast",
        description="Typed scoped expression AST enforcing declared symbols and return types",
        vocab=vocab,
        max_steps=3,
        trap_tokens=frozenset({"let_str x"}),
        step_logits=logits,
        valid_mask=mask,
        is_valid_sequence=is_valid,
    )


def get_all_domains() -> tuple[SemanticDomain, ...]:
    return (
        _make_json_schema_domain(),
        _make_tool_dsl_domain(),
        _make_typed_ast_domain(),
    )
