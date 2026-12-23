"""Zero-dependency ctypes wrapper for the Exact Twisted SMC C++20 engine."""

from __future__ import annotations

import ctypes
import math
from typing import Sequence

from .abi import check_status, load_library

_CONFIGURED = False


def _ensure_smc_bindings() -> ctypes.CDLL:
    global _CONFIGURED
    lib = load_library()
    if not _CONFIGURED:
        c_void_p = ctypes.c_void_p
        lib.esmc_smc_create.argtypes = [
            ctypes.c_uint32,
            ctypes.c_double,
            ctypes.c_uint64,
            ctypes.POINTER(c_void_p),
        ]
        lib.esmc_smc_create.restype = ctypes.c_int

        lib.esmc_smc_destroy.argtypes = [c_void_p]
        lib.esmc_smc_destroy.restype = None

        lib.esmc_smc_reset.argtypes = [c_void_p, ctypes.c_uint64]
        lib.esmc_smc_reset.restype = ctypes.c_int

        lib.esmc_log_softmax_valid.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.esmc_log_softmax_valid.restype = ctypes.c_int

        lib.esmc_smc_update_weights.argtypes = [
            c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.esmc_smc_update_weights.restype = ctypes.c_int

        lib.esmc_smc_maybe_resample.argtypes = [
            c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.esmc_smc_maybe_resample.restype = ctypes.c_int

        lib.esmc_smc_get_ess.argtypes = [c_void_p]
        lib.esmc_smc_get_ess.restype = ctypes.c_double

        lib.esmc_smc_get_norm_weights.argtypes = [
            c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_uint32,
        ]
        lib.esmc_smc_get_norm_weights.restype = ctypes.c_int
        _CONFIGURED = True
    return lib


def log_softmax_valid(
    logits: Sequence[float], valid_mask: Sequence[int]
) -> tuple[list[float], float]:
    n = len(logits)
    if n == 0 or len(valid_mask) != n:
        raise ValueError("logits and valid_mask must be non-empty and equal length")
    lib = _ensure_smc_bindings()
    c_logits = (ctypes.c_float * n)(*logits)
    c_mask = (ctypes.c_uint8 * n)(*valid_mask)
    c_probs = (ctypes.c_float * n)()
    c_log_z = ctypes.c_double(0.0)
    rc = lib.esmc_log_softmax_valid(c_logits, c_mask, n, c_probs, ctypes.byref(c_log_z))
    check_status(rc, "esmc_log_softmax_valid")
    return [float(c_probs[i]) for i in range(n)], float(c_log_z.value)


class ExactSMCEngine:
    def __init__(self, n_particles: int, ess_tau: float = 0.5, seed: int = 1) -> None:
        self._lib = _ensure_smc_bindings()
        self.n_particles = n_particles
        handle = ctypes.c_void_p()
        rc = self._lib.esmc_smc_create(
            n_particles, ess_tau, seed, ctypes.byref(handle)
        )
        check_status(rc, "esmc_smc_create")
        self._handle = handle

    def close(self) -> None:
        if self._handle:
            self._lib.esmc_smc_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> ExactSMCEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def reset(self, seed: int) -> None:
        check_status(self._lib.esmc_smc_reset(self._handle, seed), "esmc_smc_reset")

    def update_weights(self, step_log_z: Sequence[float]) -> float:
        if len(step_log_z) != self.n_particles:
            raise ValueError("step_log_z length must match n_particles")
        c_inc = (ctypes.c_double * self.n_particles)(*step_log_z)
        c_ess = ctypes.c_double(0.0)
        rc = self._lib.esmc_smc_update_weights(
            self._handle, c_inc, self.n_particles, ctypes.byref(c_ess)
        )
        check_status(rc, "esmc_smc_update_weights")
        return float(c_ess.value)

    def maybe_resample(self) -> tuple[bool, list[int]]:
        did = ctypes.c_uint8(0)
        ancestors = (ctypes.c_uint32 * self.n_particles)()
        rc = self._lib.esmc_smc_maybe_resample(
            self._handle, ctypes.byref(did), ancestors
        )
        check_status(rc, "esmc_smc_maybe_resample")
        return bool(did.value), [int(ancestors[i]) for i in range(self.n_particles)]

    @property
    def ess(self) -> float:
        return float(self._lib.esmc_smc_get_ess(self._handle))

    def norm_weights(self) -> list[float]:
        out = (ctypes.c_double * self.n_particles)()
        rc = self._lib.esmc_smc_get_norm_weights(self._handle, out, self.n_particles)
        check_status(rc, "esmc_smc_get_norm_weights")
        return [float(out[i]) for i in range(self.n_particles)]
