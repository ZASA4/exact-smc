"""Parity tests for the Python ctypes hardware introspection ABI bridge."""

from __future__ import annotations

import platform

from exact_smc import abi_version, query_hw_caps


def test_abi_version_semantic() -> None:
    ver = abi_version()
    major = (ver >> 16) & 0xFF
    minor = (ver >> 8) & 0xFF
    patch = ver & 0xFF
    assert (major, minor, patch) == (1, 0, 0)


def test_query_hw_caps_consistency() -> None:
    first = query_hw_caps()
    second = query_hw_caps()
    assert first == second
    assert first["abi_version"] == abi_version()
    assert first["logical_cores"] >= 1
    assert first["cache_line_bytes"] >= 32
    assert first["unified_mem_bytes"] > 0
    assert isinstance(first["arch_name"], str) and len(first["arch_name"]) > 0
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        assert first["is_apple_silicon"] is True
        assert first["has_neon"] is True
        assert first["has_metal"] is True
