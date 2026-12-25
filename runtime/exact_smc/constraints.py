"""Python wrapper for JSON-Schema Draft-2020-12 and incremental interval/linear constraint solver."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

from exact_smc.abi import load_library


class _LinearConstraint(ctypes.Structure):
    _fields_ = [("coeff_a", ctypes.c_int64), ("coeff_b", ctypes.c_int64), ("rhs_c", ctypes.c_int64)]


class _IntervalSolver(ctypes.Structure):
    _fields_ = [
        ("x_min", ctypes.c_int64), ("x_max", ctypes.c_int64),
        ("y_min", ctypes.c_int64), ("y_max", ctypes.c_int64),
        ("max_digits", ctypes.c_uint32), ("lin", _LinearConstraint),
        ("has_linear", ctypes.c_int),
    ]


@dataclass(frozen=True)
class LinearIntervalConstraint:
    x_min: int
    x_max: int
    y_min: int
    y_max: int
    coeff_a: int = 1
    coeff_b: int = 1
    rhs_c: int = 100
    max_digits: int = 3
    has_linear: bool = True

    def _to_c(self) -> _IntervalSolver:
        return _IntervalSolver(
            x_min=self.x_min, x_max=self.x_max, y_min=self.y_min, y_max=self.y_max,
            max_digits=self.max_digits,
            lin=_LinearConstraint(self.coeff_a, self.coeff_b, self.rhs_c),
            has_linear=1 if self.has_linear else 0,
        )

    def digit_mask(self, field_idx: int, prefix_val: int, digits_emitted: int,
                   other_val: int | None = None) -> int:
        lib = load_library()
        lib.esmc_interval_digit_mask.argtypes = [
            ctypes.POINTER(_IntervalSolver), ctypes.c_int, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int64, ctypes.c_uint32,
        ]
        lib.esmc_interval_digit_mask.restype = ctypes.c_uint32
        sol = self._to_c()
        return int(lib.esmc_interval_digit_mask(
            ctypes.byref(sol), field_idx,
            0 if other_val is None else other_val,
            0 if other_val is None else 1,
            prefix_val, digits_emitted,
        ))


def validate_json_schema_object(schema: dict, obj: dict) -> bool:
    """Validate a Python dict against JSON-Schema Draft-2020-12 subset."""
    if schema.get("type") == "object":
        if not isinstance(obj, dict):
            return False
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in obj:
                return False
        if schema.get("additionalProperties") is False:
            for k in obj:
                if k not in props:
                    return False
        for k, v in obj.items():
            if k in props and not validate_json_schema_object(props[k], v):
                return False
        return True
    if schema.get("type") == "integer":
        if isinstance(obj, bool) or not isinstance(obj, int):
            return False
        if "minimum" in schema and obj < schema["minimum"]:
            return False
        if "maximum" in schema and obj > schema["maximum"]:
            return False
    elif schema.get("type") == "string":
        if not isinstance(obj, str):
            return False
        if "minLength" in schema and len(obj) < schema["minLength"]:
            return False
        if "maxLength" in schema and len(obj) > schema["maxLength"]:
            return False
    elif schema.get("type") == "array":
        if not isinstance(obj, list):
            return False
        item_schema = schema.get("items")
        if item_schema:
            return all(validate_json_schema_object(item_schema, it) for it in obj)
    if "enum" in schema and obj not in schema["enum"]:
        return False
    return True
