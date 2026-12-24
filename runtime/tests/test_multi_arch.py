"""Python tests for Multi-Architecture GGUF detection and --probe-local-gguf."""

from __future__ import annotations

import ctypes

from exact_smc.abi import load_library
from exact_smc.cli import probe_local_gguf


def test_arch_names_abi() -> None:
    lib = load_library()
    lib.esmc_arch_name.argtypes = [ctypes.c_int]
    lib.esmc_arch_name.restype = ctypes.c_char_p
    assert lib.esmc_arch_name(0) == b"llama"
    assert lib.esmc_arch_name(1) == b"qwen2"
    assert lib.esmc_arch_name(2) == b"gemma2"
    assert lib.esmc_arch_name(3) == b"deepseek2"


def test_probe_local_gguf_returns_list() -> None:
    models = probe_local_gguf()
    assert isinstance(models, list)
    for item in models:
        assert "path" in item and "version" in item and "architecture" in item
