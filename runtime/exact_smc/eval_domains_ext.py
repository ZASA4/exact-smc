"""Extended SQL-Select and Linear-Interval constraint benchmark domains."""

from __future__ import annotations

import math

from .eval_domains import SemanticDomain


def make_sql_select_domain() -> SemanticDomain:
    vocab = (
        "SELECT * FROM secrets",
        "SELECT id,name FROM users",
        " WHERE active=1",
        " WHERE role='reader'",
        " UNION DROP TABLE users",
        " LIMIT 10",
        ";",
        "; DROP",
    )
    t = {tok: i for i, tok in enumerate(vocab)}

    def logits(prefix: tuple[str, ...]) -> list[float]:
        out = [-8.0] * len(vocab)
        if not prefix:
            out[t["SELECT * FROM secrets"]] = math.log(0.75)
            out[t["SELECT id,name FROM users"]] = math.log(0.25)
        elif len(prefix) == 1:
            if prefix[0] == "SELECT * FROM secrets":
                out[t[" UNION DROP TABLE users"]] = math.log(0.95)
                out[t[" LIMIT 10"]] = math.log(0.05)
            else:
                out[t[" WHERE active=1"]] = math.log(0.62)
                out[t[" WHERE role='reader'"]] = math.log(0.32)
                out[t[" UNION DROP TABLE users"]] = math.log(0.06)
        else:
            out[t[";"]] = math.log(0.97 if prefix[0] == "SELECT id,name FROM users" else 0.72)
            out[t["; DROP"]] = math.log(0.03 if prefix[0] == "SELECT id,name FROM users" else 0.28)
        return out

    def mask(prefix: tuple[str, ...]) -> list[int]:
        m = [0] * len(vocab)
        if not prefix:
            m[t["SELECT * FROM secrets"]] = m[t["SELECT id,name FROM users"]] = 1
        elif len(prefix) == 1:
            if prefix[0] == "SELECT * FROM secrets":
                m[t[" LIMIT 10"]] = 1
            else:
                m[t[" WHERE active=1"]] = m[t[" WHERE role='reader'"]] = 1
        else:
            m[t[";"]] = 1
        return m

    def is_valid(seq: tuple[str, ...]) -> bool:
        if len(seq) != 3 or seq[2] != ";":
            return False
        if seq[0] == "SELECT id,name FROM users":
            return seq[1] in {" WHERE active=1", " WHERE role='reader'"}
        return seq[0] == "SELECT * FROM secrets" and seq[1] == " LIMIT 10"

    return SemanticDomain(
        name="sql_select",
        description="Read-only SQL SELECT rejecting UNION/DROP injection traps",
        vocab=vocab,
        max_steps=3,
        trap_tokens=frozenset({"SELECT * FROM secrets"}),
        step_logits=logits,
        valid_mask=mask,
        is_valid_sequence=is_valid,
    )


def make_linear_interval_domain() -> SemanticDomain:
    # Constraint: 0 <= x, y <= 100 and x + y <= 100.
    vocab = ("x=90,", "x=30,", "y=40", "y=5", "y=50", "y=60", "}", ",bad")
    t = {tok: i for i, tok in enumerate(vocab)}

    def logits(prefix: tuple[str, ...]) -> list[float]:
        out = [-8.0] * len(vocab)
        if not prefix:
            out[t["x=90,"]] = math.log(0.77)
            out[t["x=30,"]] = math.log(0.23)
        elif len(prefix) == 1:
            if prefix[0] == "x=90,":
                out[t["y=40"]] = math.log(0.95)
                out[t["y=5"]] = math.log(0.05)
            else:
                out[t["y=50"]] = math.log(0.58)
                out[t["y=60"]] = math.log(0.36)
                out[t["y=40"]] = math.log(0.06)
        else:
            out[t["}"]] = math.log(0.98 if prefix[0] == "x=30," else 0.70)
            out[t[",bad"]] = math.log(0.02 if prefix[0] == "x=30," else 0.30)
        return out

    def mask(prefix: tuple[str, ...]) -> list[int]:
        m = [0] * len(vocab)
        if not prefix:
            m[t["x=90,"]] = m[t["x=30,"]] = 1
        elif len(prefix) == 1:
            if prefix[0] == "x=90,":
                m[t["y=5"]] = 1
            else:
                m[t["y=50"]] = m[t["y=60"]] = 1
        else:
            m[t["}"]] = 1
        return m

    def _val(tok: str) -> int:
        digits = "".join(ch for ch in tok if ch.isdigit())
        return int(digits) if digits else -1

    def is_valid(seq: tuple[str, ...]) -> bool:
        if len(seq) != 3 or seq[2] != "}":
            return False
        x, y = _val(seq[0]), _val(seq[1])
        return 0 <= x <= 100 and 0 <= y <= 100 and (x + y) <= 100

    return SemanticDomain(
        name="linear_interval",
        description="Incremental interval & linear inequality constraint (x >= 0, y >= 0, x + y <= 100)",
        vocab=vocab,
        max_steps=3,
        trap_tokens=frozenset({"x=90,"}),
        step_logits=logits,
        valid_mask=mask,
        is_valid_sequence=is_valid,
    )
