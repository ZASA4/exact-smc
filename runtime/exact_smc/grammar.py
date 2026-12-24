"""Zero-dependency ctypes wrapper for the Incremental EBNF/CFG Grammar Engine."""

from __future__ import annotations

import ctypes
from typing import Sequence

from .abi import check_status, load_library
from .semantic import PersistentEnv

_CONFIGURED = False


def _ensure_bindings() -> ctypes.CDLL:
    global _CONFIGURED
    lib = load_library()
    if not _CONFIGURED:
        c_vp = ctypes.c_void_p
        lib.esmc_grammar_compile.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_size_t,
            ctypes.POINTER(c_vp),
        ]
        lib.esmc_grammar_compile.restype = ctypes.c_int
        lib.esmc_grammar_destroy.argtypes = [c_vp]
        lib.esmc_grammar_destroy.restype = None
        lib.esmc_grammar_mask_words.argtypes = [c_vp]
        lib.esmc_grammar_mask_words.restype = ctypes.c_size_t
        lib.esmc_grammar_state_create.argtypes = [c_vp, c_vp, ctypes.POINTER(c_vp)]
        lib.esmc_grammar_state_create.restype = ctypes.c_int
        lib.esmc_grammar_state_fork.argtypes = [c_vp, ctypes.POINTER(c_vp)]
        lib.esmc_grammar_state_fork.restype = ctypes.c_int
        lib.esmc_grammar_state_destroy.argtypes = [c_vp]
        lib.esmc_grammar_state_destroy.restype = None
        lib.esmc_grammar_compile_bitmask.argtypes = [
            c_vp, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t
        ]
        lib.esmc_grammar_compile_bitmask.restype = ctypes.c_int
        lib.esmc_grammar_advance.argtypes = [c_vp, ctypes.c_uint32]
        lib.esmc_grammar_advance.restype = ctypes.c_int
        lib.esmc_grammar_is_complete.argtypes = [c_vp]
        lib.esmc_grammar_is_complete.restype = ctypes.c_int
        _CONFIGURED = True
    return lib


class EBNFGrammar:
    def __init__(self, ebnf_src: str, vocab: Sequence[str]) -> None:
        self._handle = ctypes.c_void_p()
        self._lib = _ensure_bindings()
        self.vocab = list(vocab)
        c_vocab = (ctypes.c_char_p * len(self.vocab))(*[t.encode("utf-8") for t in self.vocab])
        handle = ctypes.c_void_p()
        rc = self._lib.esmc_grammar_compile(
            ebnf_src.encode("utf-8"), c_vocab, len(self.vocab), ctypes.byref(handle)
        )
        check_status(rc, "esmc_grammar_compile")
        self._handle = handle
        self.mask_words = int(self._lib.esmc_grammar_mask_words(self._handle))

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.esmc_grammar_destroy(handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> EBNFGrammar:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def new_state(self, env: PersistentEnv | None = None) -> GrammarState:
        sh = ctypes.c_void_p()
        eh = env._handle if env is not None else ctypes.c_void_p()
        check_status(
            self._lib.esmc_grammar_state_create(self._handle, eh, ctypes.byref(sh)),
            "esmc_grammar_state_create",
        )
        return GrammarState(self._lib, sh, self.mask_words)


class GrammarState:
    def __init__(self, lib: ctypes.CDLL, handle: ctypes.c_void_p, mask_words: int) -> None:
        self._lib = lib
        self._handle = handle
        self.mask_words = mask_words

    def close(self) -> None:
        if self._handle:
            self._lib.esmc_grammar_state_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> GrammarState:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def fork(self) -> GrammarState:
        fh = ctypes.c_void_p()
        check_status(self._lib.esmc_grammar_state_fork(self._handle, ctypes.byref(fh)), "fork")
        return GrammarState(self._lib, fh, self.mask_words)

    def bitmask(self) -> list[int]:
        buf = (ctypes.c_uint64 * self.mask_words)()
        check_status(
            self._lib.esmc_grammar_compile_bitmask(self._handle, buf, self.mask_words),
            "compile_bitmask",
        )
        return [int(buf[i]) for i in range(self.mask_words)]

    def advance(self, token_id: int) -> None:
        check_status(self._lib.esmc_grammar_advance(self._handle, token_id), "advance")

    @property
    def is_complete(self) -> bool:
        return bool(self._lib.esmc_grammar_is_complete(self._handle))
