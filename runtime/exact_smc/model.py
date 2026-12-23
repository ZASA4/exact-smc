"""Zero-dependency ctypes wrapper for the quantized GGUF Transformer decoder."""

from __future__ import annotations

import ctypes
from typing import Sequence

from .abi import check_status, load_library
from .gguf import GgufFile
from .kv import KvStats

_CONFIGURED = False


class ModelConfig(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("ffn_dim", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("n_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("rms_norm_eps", ctypes.c_float),
        ("rope_theta", ctypes.c_float),
    ]


def _ensure_model_bindings() -> ctypes.CDLL:
    global _CONFIGURED
    lib = load_library()
    if not _CONFIGURED:
        c_vp = ctypes.c_void_p
        lib.esmc_transformer_create.argtypes = [
            c_vp, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(c_vp)
        ]
        lib.esmc_transformer_create.restype = ctypes.c_int
        lib.esmc_transformer_destroy.argtypes = [c_vp]
        lib.esmc_transformer_destroy.restype = None
        lib.esmc_transformer_get_config.argtypes = [c_vp, ctypes.POINTER(ModelConfig)]
        lib.esmc_transformer_get_config.restype = ctypes.c_int
        lib.esmc_transformer_create_seq.argtypes = [c_vp, ctypes.POINTER(ctypes.c_uint32)]
        lib.esmc_transformer_create_seq.restype = ctypes.c_int
        lib.esmc_transformer_fork_seq.argtypes = [
            c_vp, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)
        ]
        lib.esmc_transformer_fork_seq.restype = ctypes.c_int
        lib.esmc_transformer_release_seq.argtypes = [c_vp, ctypes.c_uint32]
        lib.esmc_transformer_release_seq.restype = ctypes.c_int
        lib.esmc_transformer_resample_seqs.argtypes = [
            c_vp,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
        ]
        lib.esmc_transformer_resample_seqs.restype = ctypes.c_int
        lib.esmc_transformer_kv_stats.argtypes = [c_vp, ctypes.POINTER(KvStats)]
        lib.esmc_transformer_kv_stats.restype = ctypes.c_int
        lib.esmc_model_decode_step.argtypes = [
            c_vp, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
        ]
        lib.esmc_model_decode_step.restype = ctypes.c_int
        _CONFIGURED = True
    return lib


class GGUFTransformer:
    def __init__(
        self, gguf: GgufFile, tokens_per_page: int = 8, max_pages_per_layer: int = 64
    ) -> None:
        self._lib = _ensure_model_bindings()
        self._gguf = gguf
        h = ctypes.c_void_p()
        check_status(
            self._lib.esmc_transformer_create(
                gguf.handle, tokens_per_page, max_pages_per_layer, ctypes.byref(h)
            ),
            "esmc_transformer_create",
        )
        self._handle = h
        cfg = ModelConfig()
        check_status(
            self._lib.esmc_transformer_get_config(self._handle, ctypes.byref(cfg)),
            "esmc_transformer_get_config",
        )
        self.vocab_size = int(cfg.vocab_size)
        self.hidden_dim = int(cfg.hidden_dim)
        self.n_layers = int(cfg.n_layers)

    def create_seq(self) -> int:
        sid = ctypes.c_uint32(0)
        check_status(
            self._lib.esmc_transformer_create_seq(self._handle, ctypes.byref(sid)),
            "esmc_transformer_create_seq",
        )
        return int(sid.value)

    def fork_seq(self, parent_seq_id: int) -> int:
        cid = ctypes.c_uint32(0)
        check_status(
            self._lib.esmc_transformer_fork_seq(self._handle, parent_seq_id, ctypes.byref(cid)),
            "esmc_transformer_fork_seq",
        )
        return int(cid.value)

    def release_seq(self, seq_id: int) -> None:
        check_status(
            self._lib.esmc_transformer_release_seq(self._handle, seq_id),
            "esmc_transformer_release_seq",
        )

    def resample_seqs(self, seq_ids: Sequence[int], ancestors: Sequence[int]) -> None:
        n = len(seq_ids)
        cs = (ctypes.c_uint32 * n)(*seq_ids)
        ca = (ctypes.c_uint32 * n)(*ancestors)
        check_status(
            self._lib.esmc_transformer_resample_seqs(self._handle, cs, ca, n),
            "esmc_transformer_resample_seqs",
        )

    def decode_step(self, seq_id: int, token_id: int, pos: int) -> list[float]:
        out = (ctypes.c_float * self.vocab_size)()
        check_status(
            self._lib.esmc_model_decode_step(self._handle, seq_id, token_id, pos, out),
            "esmc_model_decode_step",
        )
        return [float(out[i]) for i in range(self.vocab_size)]

    def kv_stats(self) -> dict[str, int]:
        st = KvStats()
        check_status(
            self._lib.esmc_transformer_kv_stats(self._handle, ctypes.byref(st)),
            "esmc_transformer_kv_stats",
        )
        return {
            "active_pages": int(st.active_pages),
            "zero_copy_bytes_copied": int(st.zero_copy_bytes_copied),
            "total_allocated_pages": int(st.total_allocated_pages),
            "total_reclaimed_pages": int(st.total_reclaimed_pages),
        }

    def close(self) -> None:
        if self._handle:
            self._lib.esmc_transformer_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> GGUFTransformer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
