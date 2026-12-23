"""Zero-dependency ctypes wrapper for persistent env and typed semantic verifier."""

from __future__ import annotations

import ctypes
import math
from typing import Sequence

from .abi import check_status, load_library

ESMC_TYPE_VOID = 0
ESMC_TYPE_INT = 1
ESMC_TYPE_FLOAT = 2
ESMC_TYPE_BOOL = 3
ESMC_TYPE_STR = 4
ESMC_TYPE_FN = 5

ESMC_TOK_LET = 0
ESMC_TOK_IDENT = 1
ESMC_TOK_COLON = 2
ESMC_TOK_TYPE_INT = 3
ESMC_TOK_TYPE_FLOAT = 4
ESMC_TOK_TYPE_BOOL = 5
ESMC_TOK_TYPE_STR = 6
ESMC_TOK_TYPE_FN = 7
ESMC_TOK_EQ = 8
ESMC_TOK_LIT_INT = 9
ESMC_TOK_LIT_FLOAT = 10
ESMC_TOK_LIT_BOOL = 11
ESMC_TOK_LIT_STR = 12
ESMC_TOK_TOOL_CALL = 13
ESMC_TOK_SEMI = 14
ESMC_TOK_EOF = 15

_CONFIGURED = False


class VocabToken(ctypes.Structure):
    _fields_ = [
        ("token_id", ctypes.c_uint32),
        ("kind", ctypes.c_int),
        ("type_tag", ctypes.c_int),
        ("name", ctypes.c_char * 32),
    ]


def _ensure_semantic_bindings() -> ctypes.CDLL:
    global _CONFIGURED
    lib = load_library()
    if not _CONFIGURED:
        c_vp = ctypes.c_void_p
        lib.esmc_env_create.argtypes = [ctypes.POINTER(c_vp)]
        lib.esmc_env_create.restype = ctypes.c_int
        lib.esmc_env_fork.argtypes = [c_vp, ctypes.POINTER(c_vp)]
        lib.esmc_env_fork.restype = ctypes.c_int
        lib.esmc_env_destroy.argtypes = [c_vp]
        lib.esmc_env_destroy.restype = None
        lib.esmc_env_bind_symbol.argtypes = [c_vp, ctypes.c_char_p, ctypes.c_int]
        lib.esmc_env_bind_symbol.restype = ctypes.c_int
        lib.esmc_env_allow_tool.argtypes = [c_vp, ctypes.c_char_p]
        lib.esmc_env_allow_tool.restype = ctypes.c_int
        lib.esmc_env_live_nodes.argtypes = []
        lib.esmc_env_live_nodes.restype = ctypes.c_uint64

        lib.esmc_sem_create.argtypes = [
            ctypes.POINTER(VocabToken),
            ctypes.c_size_t,
            c_vp,
            ctypes.POINTER(c_vp),
        ]
        lib.esmc_sem_create.restype = ctypes.c_int
        lib.esmc_sem_fork.argtypes = [c_vp, ctypes.POINTER(c_vp)]
        lib.esmc_sem_fork.restype = ctypes.c_int
        lib.esmc_sem_destroy.argtypes = [c_vp]
        lib.esmc_sem_destroy.restype = None
        lib.esmc_sem_compile_bitmask.argtypes = [
            c_vp,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        lib.esmc_sem_compile_bitmask.restype = ctypes.c_int
        lib.esmc_sem_advance.argtypes = [c_vp, ctypes.c_uint32]
        lib.esmc_sem_advance.restype = ctypes.c_int
        lib.esmc_apply_bitmask_simd.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        lib.esmc_apply_bitmask_simd.restype = ctypes.c_int
        _CONFIGURED = True
    return lib


class PersistentEnv:
    def __init__(self, handle: ctypes.c_void_p | None = None) -> None:
        self._lib = _ensure_semantic_bindings()
        if handle is not None:
            self._handle = handle
        else:
            h = ctypes.c_void_p()
            check_status(self._lib.esmc_env_create(ctypes.byref(h)), "esmc_env_create")
            self._handle = h

    def fork(self) -> PersistentEnv:
        h = ctypes.c_void_p()
        check_status(
            self._lib.esmc_env_fork(self._handle, ctypes.byref(h)), "esmc_env_fork"
        )
        return PersistentEnv(h)

    def bind_symbol(self, name: str, type_tag: int) -> None:
        check_status(
            self._lib.esmc_env_bind_symbol(self._handle, name.encode("utf-8"), type_tag),
            "esmc_env_bind_symbol",
        )

    def allow_tool(self, tool_name: str) -> None:
        check_status(
            self._lib.esmc_env_allow_tool(self._handle, tool_name.encode("utf-8")),
            "esmc_env_allow_tool",
        )

    def close(self) -> None:
        if self._handle:
            self._lib.esmc_env_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> PersistentEnv:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class IncrementalSemanticVerifier:
    def __init__(
        self,
        vocab: Sequence[tuple[int, int, int, str]] | None = None,
        initial_env: PersistentEnv | None = None,
        handle: ctypes.c_void_p | None = None,
        vocab_size: int | None = None,
    ) -> None:
        self._lib = _ensure_semantic_bindings()
        if handle is not None and vocab_size is not None:
            self._handle = handle
            self.vocab_size = vocab_size
            return
        if not vocab:
            raise ValueError("vocab must be non-empty")
        n = len(vocab)
        arr = (VocabToken * n)()
        for idx, (tid, kind, ttag, name) in enumerate(vocab):
            arr[idx].token_id = tid
            arr[idx].kind = kind
            arr[idx].type_tag = ttag
            arr[idx].name = name.encode("utf-8")[:31]
        h = ctypes.c_void_p()
        env_h = initial_env._handle if initial_env is not None else ctypes.c_void_p()
        check_status(
            self._lib.esmc_sem_create(arr, n, env_h, ctypes.byref(h)),
            "esmc_sem_create",
        )
        self._handle = h
        self.vocab_size = n

    def fork(self) -> IncrementalSemanticVerifier:
        h = ctypes.c_void_p()
        check_status(
            self._lib.esmc_sem_fork(self._handle, ctypes.byref(h)), "esmc_sem_fork"
        )
        return IncrementalSemanticVerifier(handle=h, vocab_size=self.vocab_size)

    def compile_bitmask(self) -> list[int]:
        words = (self.vocab_size + 63) // 64
        buf = (ctypes.c_uint64 * words)()
        check_status(
            self._lib.esmc_sem_compile_bitmask(self._handle, buf, words),
            "esmc_sem_compile_bitmask",
        )
        return [int(buf[i]) for i in range(words)]

    def mask_logits(self, logits: Sequence[float]) -> list[float]:
        n = len(logits)
        if n != self.vocab_size:
            raise ValueError("logits length must match vocab_size")
        words = (n + 63) // 64
        mask = (ctypes.c_uint64 * words)()
        check_status(
            self._lib.esmc_sem_compile_bitmask(self._handle, mask, words),
            "esmc_sem_compile_bitmask",
        )
        buf = (ctypes.c_float * n)(*logits)
        check_status(
            self._lib.esmc_apply_bitmask_simd(buf, mask, n), "esmc_apply_bitmask_simd"
        )
        return [float(buf[i]) for i in range(n)]

    def advance(self, token_id: int) -> None:
        check_status(self._lib.esmc_sem_advance(self._handle, token_id), "esmc_sem_advance")

    def close(self) -> None:
        if self._handle:
            self._lib.esmc_sem_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> IncrementalSemanticVerifier:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def live_env_nodes() -> int:
    return int(_ensure_semantic_bindings().esmc_env_live_nodes())
