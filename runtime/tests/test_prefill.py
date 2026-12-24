"""Python ABI smoke test for Sarathi-style Chunked Prefill + Mixed Batch Decode."""

from __future__ import annotations

import ctypes

from exact_smc.abi import load_library


def test_chunked_prefill_symbols_present() -> None:
    lib = load_library()
    assert callable(getattr(lib, "esmc_step_mixed_batch"))
    assert callable(getattr(lib, "esmc_chunked_prefill_layer"))
    # Passing null pointers must cleanly return ESMC_ERR_INVALID_ARG (1).
    lib.esmc_step_mixed_batch.restype = ctypes.c_int
    assert lib.esmc_step_mixed_batch(None, None, None, 0, 0, 0, None, None, 0, None, None) == 1
    lib.esmc_chunked_prefill_layer.restype = ctypes.c_int
    assert lib.esmc_chunked_prefill_layer(None, None, None, 0, None, 0, 64, None) == 1
