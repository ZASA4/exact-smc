"""Python ctypes wrapper for Anytime Adaptive-N ExactSMC."""

from __future__ import annotations

import ctypes

from .abi import check_status, load_library

_BOUND = False


def _lib() -> ctypes.CDLL:
    global _BOUND
    lib = load_library()
    if not _BOUND:
        lib.esmc_adaptive_eval_mixed_chain.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.esmc_adaptive_eval_mixed_chain.restype = ctypes.c_int
        _BOUND = True
    return lib


def eval_adaptive_mixed_chain(seed: int = 0x20261224, trials: int = 512) -> dict[str, float | int]:
    tvd = ctypes.c_double(0.0)
    savings = ctypes.c_double(0.0)
    viol = ctypes.c_uint32(0)
    check_status(
        _lib().esmc_adaptive_eval_mixed_chain(
            seed, trials, ctypes.byref(tvd), ctypes.byref(savings), ctypes.byref(viol)
        ),
        "esmc_adaptive_eval_mixed_chain",
    )
    return {
        "tvd": float(tvd.value),
        "savings_pct": float(savings.value),
        "violations": int(viol.value),
    }
