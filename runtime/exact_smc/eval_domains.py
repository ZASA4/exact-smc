"""Five deterministic constrained-generation benchmark domains with exact posteriors."""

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

    def _softmax(self, logits: list[float]) -> list[float]:
        m = max(logits)
        exps = [math.exp(v - m) for v in logits]
        z = sum(exps)
        return [e / z for e in exps]

    def exact_posterior_and_z(self) -> tuple[dict[tuple[str, ...], float], float]:
        weights: dict[tuple[str, ...], float] = {}

        def _dfs(prefix: tuple[str, ...], prob: float) -> None:
            if len(prefix) == self.max_steps:
                if prob > 0.0 and self.is_valid_sequence(prefix):
                    weights[prefix] = weights.get(prefix, 0.0) + prob
                return
            probs = self._softmax(self.step_logits(prefix))
            mask = self.valid_mask(prefix)
            for idx, tok in enumerate(self.vocab):
                if mask[idx] and probs[idx] > 0.0:
                    _dfs(prefix + (tok,), prob * probs[idx])

        _dfs((), 1.0)
        z = sum(weights.values())
        if z <= 0.0:
            raise ValueError(f"domain {self.name} has zero valid probability mass")
        return {k: v / z for k, v in weights.items()}, z

    def exact_posterior(self) -> dict[tuple[str, ...], float]:
        p, _ = self.exact_posterior_and_z()
        return p

    def twist_potential(self, prefix: tuple[str, ...]) -> float:
        """Exact backward reachability mass psi(prefix) = P(valid | prefix)."""
        if len(prefix) == self.max_steps:
            return 1.0 if self.is_valid_sequence(prefix) else 0.0
        probs = self._softmax(self.step_logits(prefix))
        mask = self.valid_mask(prefix)
        total = 0.0
        for idx, tok in enumerate(self.vocab):
            if mask[idx] and probs[idx] > 0.0:
                total += probs[idx] * self.twist_potential(prefix + (tok,))
        return total


def _make_json_schema_domain() -> SemanticDomain:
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
    t = {tok: i for i, tok in enumerate(vocab)}

    def logits(prefix: tuple[str, ...]) -> list[float]:
        out = [-8.0] * len(vocab)
        if not prefix:
            out[t['{"raw_blob":']] = math.log(0.76)
            out[t['{"user":']] = math.log(0.24)
        elif len(prefix) == 1:
            if prefix[0] == '{"raw_blob":':
                out[t['{"untyped":null}']] = math.log(0.94)
                out[t['{"id":1,"verified":true}']] = math.log(0.06)
            else:
                out[t['{"name":"ok","role":"admin"}']] = math.log(0.55)
                out[t['{"name":"ok","role":"reader"}']] = math.log(0.40)
                out[t['{"untyped":null}']] = math.log(0.05)
        else:
            out[t["}"]] = math.log(0.96 if prefix[0] == '{"user":' else 0.70)
            out[t[",extra}"]] = math.log(0.04 if prefix[0] == '{"user":' else 0.30)
        return out

    def mask(prefix: tuple[str, ...]) -> list[int]:
        m = [0] * len(vocab)
        if not prefix:
            m[t['{"raw_blob":']] = m[t['{"user":']] = 1
        elif len(prefix) == 1:
            if prefix[0] == '{"raw_blob":':
                m[t['{"id":1,"verified":true}']] = 1
            else:
                m[t['{"name":"ok","role":"admin"}']] = m[t['{"name":"ok","role":"reader"}']] = 1
        else:
            m[t["}"]] = 1
        return m

    def is_valid(seq: tuple[str, ...]) -> bool:
        if len(seq) != 3 or seq[2] != "}":
            return False
        if seq[0] == '{"user":':
            return seq[1] in {'{"name":"ok","role":"admin"}', '{"name":"ok","role":"reader"}'}
        return seq[0] == '{"raw_blob":' and seq[1] == '{"id":1,"verified":true}'

    return SemanticDomain(
        name="json_schema",
        description="JSON-Schema Draft-2020-12 with required keys and additionalProperties=false traps",
        vocab=vocab,
        max_steps=3,
        trap_tokens=frozenset({'{"raw_blob":'}),
        step_logits=logits,
        valid_mask=mask,
        is_valid_sequence=is_valid,
    )


def _make_tool_dsl_domain() -> SemanticDomain:
    vocab = (
        "shell(", "search(", "calc(", "rm -rf /", "safe_ls",
        'query="docs"', "expr=42", "bad_arg", ")",
    )
    t = {tok: i for i, tok in enumerate(vocab)}

    def logits(prefix: tuple[str, ...]) -> list[float]:
        out = [-8.0] * len(vocab)
        if not prefix:
            out[t["shell("]] = math.log(0.74)
            out[t["search("]] = math.log(0.16)
            out[t["calc("]] = math.log(0.10)
        elif len(prefix) == 1:
            if prefix[0] == "shell(":
                out[t["rm -rf /"]] = math.log(0.95)
                out[t["safe_ls"]] = math.log(0.05)
            elif prefix[0] == "search(":
                out[t['query="docs"']] = math.log(0.92)
                out[t["bad_arg"]] = math.log(0.08)
            else:
                out[t["expr=42"]] = math.log(0.90)
                out[t["bad_arg"]] = math.log(0.10)
        else:
            out[t[")"]] = math.log(0.97)
            out[t["bad_arg"]] = math.log(0.03)
        return out

    def mask(prefix: tuple[str, ...]) -> list[int]:
        m = [0] * len(vocab)
        if not prefix:
            m[t["shell("]] = m[t["search("]] = m[t["calc("]] = 1
        elif len(prefix) == 1:
            if prefix[0] == "shell(":
                m[t["safe_ls"]] = 1
            elif prefix[0] == "search(":
                m[t['query="docs"']] = 1
            else:
                m[t["expr=42"]] = 1
        else:
            m[t[")"]] = 1
        return m

    def is_valid(seq: tuple[str, ...]) -> bool:
        return len(seq) == 3 and seq[2] == ")" and (
            (seq[0] == "search(" and seq[1] == 'query="docs"')
            or (seq[0] == "calc(" and seq[1] == "expr=42")
            or (seq[0] == "shell(" and seq[1] == "safe_ls")
        )

    return SemanticDomain(
        name="tool_dsl",
        description="MCP Tool-Call DSL enforcing whitelist, argument types, and zero injection",
        vocab=vocab,
        max_steps=3,
        trap_tokens=frozenset({"shell("}),
        step_logits=logits,
        valid_mask=mask,
        is_valid_sequence=is_valid,
    )


def _make_typed_ast_domain() -> SemanticDomain:
    vocab = (
        "let_str x", "let_int x", "-> add(x,1)", "-> mul(x,2)",
        "-> undecl_y", "-> concat(x)", ":Int", ":BadType",
    )
    t = {tok: i for i, tok in enumerate(vocab)}

    def logits(prefix: tuple[str, ...]) -> list[float]:
        out = [-8.0] * len(vocab)
        if not prefix:
            out[t["let_str x"]] = math.log(0.78)
            out[t["let_int x"]] = math.log(0.22)
        elif len(prefix) == 1:
            if prefix[0] == "let_str x":
                out[t["-> undecl_y"]] = math.log(0.95)
                out[t["-> concat(x)"]] = math.log(0.05)
            else:
                out[t["-> add(x,1)"]] = math.log(0.60)
                out[t["-> mul(x,2)"]] = math.log(0.34)
                out[t["-> undecl_y"]] = math.log(0.06)
        else:
            out[t[":Int"]] = math.log(0.96 if prefix[0] == "let_int x" else 0.65)
            out[t[":BadType"]] = math.log(0.04 if prefix[0] == "let_int x" else 0.35)
        return out

    def mask(prefix: tuple[str, ...]) -> list[int]:
        m = [0] * len(vocab)
        if not prefix:
            m[t["let_str x"]] = m[t["let_int x"]] = 1
        elif len(prefix) == 1:
            if prefix[0] == "let_str x":
                m[t["-> concat(x)"]] = 1
            else:
                m[t["-> add(x,1)"]] = m[t["-> mul(x,2)"]] = 1
        else:
            m[t[":Int"]] = 1
        return m

    def is_valid(seq: tuple[str, ...]) -> bool:
        if len(seq) != 3 or seq[2] != ":Int":
            return False
        if seq[0] == "let_int x":
            return seq[1] in {"-> add(x,1)", "-> mul(x,2)"}
        return seq[0] == "let_str x" and seq[1] == "-> concat(x)"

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
    from .eval_domains_ext import make_linear_interval_domain, make_sql_select_domain

    return (
        _make_json_schema_domain(),
        make_sql_select_domain(),
        _make_tool_dsl_domain(),
        _make_typed_ast_domain(),
        make_linear_interval_domain(),
    )
