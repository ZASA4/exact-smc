"""Zero-dependency ctypes wrapper for the unbiased lookahead-twisted SMC engine."""

from __future__ import annotations

import ctypes

from .abi import check_status, load_library

_BOUND = False


def _bind() -> ctypes.CDLL:
    global _BOUND
    lib = load_library()
    if not _BOUND:
        c_vp = ctypes.c_void_p
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_u32p = ctypes.POINTER(ctypes.c_uint32)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        lib.esmc_twisted_smc_create.argtypes = [
            ctypes.c_uint32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint64,
            ctypes.POINTER(c_vp),
        ]
        lib.esmc_twisted_smc_create.restype = ctypes.c_int
        lib.esmc_twisted_smc_destroy.argtypes = [c_vp]
        lib.esmc_twisted_smc_destroy.restype = None
        lib.esmc_twisted_smc_reset.argtypes = [c_vp, ctypes.c_uint64]
        lib.esmc_twisted_smc_reset.restype = ctypes.c_int
        lib.esmc_twisted_smc_step.argtypes = [c_vp, c_dp, c_dp, ctypes.c_uint32, c_dp, c_dp]
        lib.esmc_twisted_smc_step.restype = ctypes.c_int
        lib.esmc_twisted_smc_maybe_resample_stratified.argtypes = [c_vp, c_u8p, c_u32p]
        lib.esmc_twisted_smc_maybe_resample_stratified.restype = ctypes.c_int
        lib.esmc_twisted_smc_finalize.argtypes = [c_vp]
        lib.esmc_twisted_smc_finalize.restype = ctypes.c_int
        lib.esmc_twisted_smc_get_ess.argtypes = [c_vp]
        lib.esmc_twisted_smc_get_ess.restype = ctypes.c_double
        lib.esmc_twisted_smc_get_norm_weights.argtypes = [c_vp, c_dp, ctypes.c_uint32]
        lib.esmc_twisted_smc_get_norm_weights.restype = ctypes.c_int
        lib.esmc_twisted_smc_get_log_weights.argtypes = [c_vp, c_dp, ctypes.c_uint32]
        lib.esmc_twisted_smc_get_log_weights.restype = ctypes.c_int
        _BOUND = True
    return lib


class TwistedSMCEngine:
    """Unbiased lookahead-twisted SMC with adaptive ESS threshold and stratified resampling."""

    def __init__(
        self,
        n_particles: int,
        tau_min: float = 0.3,
        tau_max: float = 0.8,
        seed: int = 42,
    ) -> None:
        self._lib = _bind()
        self.n_particles = int(n_particles)
        handle = ctypes.c_void_p()
        check_status(
            self._lib.esmc_twisted_smc_create(
                self.n_particles, float(tau_min), float(tau_max), int(seed), ctypes.byref(handle)
            ),
            "esmc_twisted_smc_create",
        )
        self._handle = handle

    def close(self) -> None:
        if self._handle is not None:
            self._lib.esmc_twisted_smc_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> TwistedSMCEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def reset(self, seed: int) -> None:
        check_status(self._lib.esmc_twisted_smc_reset(self._handle, int(seed)), "esmc_twisted_smc_reset")

    def step(self, step_log_z: list[float], log_psi: list[float]) -> tuple[float, float]:
        n = self.n_particles
        arr_z = (ctypes.c_double * n)(*step_log_z)
        arr_p = (ctypes.c_double * n)(*log_psi)
        ess = ctypes.c_double(0.0)
        tau = ctypes.c_double(0.0)
        check_status(
            self._lib.esmc_twisted_smc_step(
                self._handle, arr_z, arr_p, n, ctypes.byref(ess), ctypes.byref(tau)
            ),
            "esmc_twisted_smc_step",
        )
        return float(ess.value), float(tau.value)

    def maybe_resample_stratified(self) -> tuple[bool, list[int]]:
        n = self.n_particles
        did = ctypes.c_uint8(0)
        anc = (ctypes.c_uint32 * n)()
        check_status(
            self._lib.esmc_twisted_smc_maybe_resample_stratified(
                self._handle, ctypes.byref(did), anc
            ),
            "esmc_twisted_smc_maybe_resample_stratified",
        )
        return bool(did.value), [int(anc[i]) for i in range(n)]

    def finalize(self) -> None:
        check_status(self._lib.esmc_twisted_smc_finalize(self._handle), "esmc_twisted_smc_finalize")

    @property
    def ess(self) -> float:
        return float(self._lib.esmc_twisted_smc_get_ess(self._handle))

    def norm_weights(self) -> list[float]:
        n = self.n_particles
        out = (ctypes.c_double * n)()
        check_status(
            self._lib.esmc_twisted_smc_get_norm_weights(self._handle, out, n),
            "esmc_twisted_smc_get_norm_weights",
        )
        return [float(out[i]) for i in range(n)]

    def log_weights(self) -> list[float]:
        n = self.n_particles
        out = (ctypes.c_double * n)()
        check_status(
            self._lib.esmc_twisted_smc_get_log_weights(self._handle, out, n),
            "esmc_twisted_smc_get_log_weights",
        )
        return [float(out[i]) for i in range(n)]
