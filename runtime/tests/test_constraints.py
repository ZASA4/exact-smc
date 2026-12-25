"""Tests for JSON-Schema Draft-2020-12 and incremental interval/linear constraint solver."""

from __future__ import annotations

from exact_smc.constraints import LinearIntervalConstraint, validate_json_schema_object


def test_interval_solver_blocks_infeasible_digits() -> None:
    c = LinearIntervalConstraint(x_min=10, x_max=95, y_min=5, y_max=90, coeff_a=1, coeff_b=1, rhs_c=100, max_digits=3)
    # If x = 80, y cannot be >= 21. After emitting digit "2", only 0 is feasible (not 1..9).
    mask = c.digit_mask(field_idx=1, prefix_val=2, digits_emitted=1, other_val=80)
    assert (mask & (1 << 0)) != 0
    assert (mask & (1 << 1)) == 0
    assert (mask & (1 << 9)) == 0
    # Finishing at "2" is invalid since y_min=5.
    assert (mask & (1 << 10)) == 0
    # Finishing at "20" is valid.
    mask20 = c.digit_mask(field_idx=1, prefix_val=20, digits_emitted=2, other_val=80)
    assert (mask20 & (1 << 10)) != 0


def test_json_schema_2020_12_validation() -> None:
    schema = {
        "type": "object",
        "required": ["amount", "currency"],
        "additionalProperties": False,
        "properties": {
            "amount": {"type": "integer", "minimum": 1, "maximum": 100},
            "currency": {"type": "string", "enum": ["USD", "EUR"], "minLength": 3, "maxLength": 3},
        },
    }
    assert validate_json_schema_object(schema, {"amount": 42, "currency": "USD"}) is True
    assert validate_json_schema_object(schema, {"amount": 101, "currency": "USD"}) is False
    assert validate_json_schema_object(schema, {"amount": 42, "currency": "BTC"}) is False
    assert validate_json_schema_object(schema, {"amount": 42, "currency": "USD", "extra": 1}) is False
