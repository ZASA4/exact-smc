"""Zero-dependency ctypes wrapper for Lossless Speculative ExactSMC verification."""

from __future__ import annotations

import ctypes
from typing import Sequence

from .abi import check_status, load_library

_CONFIGURED = False


class SpecResult(ctypes.Structure):
    _fields_ = [
        ("accepted_count", ctypes.c_uint32),
        ("emitted_count", ctypes.c_uint32),
        ("rewind_steps", ctypes.c_uint32),
        ("dead_end", ctypes.c_uint32),
        ("delta_log_weight", ctypes.c_double),
        ("final_log_psi", ctypes.c_double),
    ]


def _ensure_bindings() -> ctypes.CDLL:
    global _CONFIGURED
    lib = load_library()
    if not _CONFIGURED:
        lib.esmc_spec_verify_step.argtypes = [
            ctypes.c_uint32,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(SpecResult),
        ]
        lib.esmc_spec_verify_step.restype = ctypes.c_int
        _CONFIGURED = True
    return lib


def verify_speculative_step(
    draft_tokens: Sequence[int],
    draft_probs: Sequence[float],
    target_logits: Sequence[float],
    valid_masks: Sequence[int],
    vocab_size: int,
    seed: int = 42,
    twist_log_psi: Sequence[float] | None = None,
    prev_log_psi: float = 0.0,
) -> dict[str, int | float | bool | list[int]]:
    k = len(draft_tokens)
    lib = _ensure_bindings()
    ctok = (ctypes.c_uint32 * k)(*draft_tokens)
    cdraft = (ctypes.c_float * (k * vocab_size))(*draft_probs)
    ctarg = (ctypes.c_float * (k * vocab_size))(*target_logits)
    cmask = (ctypes.c_uint8 * (k * vocab_size))(*valid_masks)
    cpsi = (ctypes.c_double * k)(*twist_log_psi) if twist_log_psi is not None else None
    crng = ctypes.c_uint64(seed)
    cout = (ctypes.c_uint32 * k)()
    res = SpecResult()
    rc = lib.esmc_spec_verify_step(
        k, vocab_size, ctok, cdraft, ctarg, cmask,
        cpsi, prev_log_psi, ctypes.byref(crng), cout, ctypes.byref(res),
    )
    check_status(rc, "esmc_spec_verify_step")
    return {
        "accepted_count": int(res.accepted_count),
        "emitted_count": int(res.emitted_count),
        "rewind_steps": int(res.rewind_steps),
        "dead_end": bool(res.dead_end),
        "delta_log_weight": float(res.delta_log_weight),
        "final_log_psi": float(res.final_log_psi),
        "emitted_tokens": [int(cout[i]) for i in range(res.emitted_count)],
    }
