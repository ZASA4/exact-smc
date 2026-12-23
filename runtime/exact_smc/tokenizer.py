"""Python ctypes wrapper for the native GGUF BPE/SentencePiece tokenizer."""

from __future__ import annotations

import ctypes

from .abi import check_status, load_library
from .gguf import GgufFile
from .semantic import VocabToken

_BOUND = False


def _lib() -> ctypes.CDLL:
    global _BOUND
    lib = load_library()
    if not _BOUND:
        lib.esmc_tokenizer_create.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.esmc_tokenizer_create.restype = ctypes.c_int

        lib.esmc_tokenizer_destroy.argtypes = [ctypes.c_void_p]
        lib.esmc_tokenizer_destroy.restype = None

        lib.esmc_tokenizer_vocab_size.argtypes = [ctypes.c_void_p]
        lib.esmc_tokenizer_vocab_size.restype = ctypes.c_size_t

        lib.esmc_tokenizer_bos_id.argtypes = [ctypes.c_void_p]
        lib.esmc_tokenizer_bos_id.restype = ctypes.c_uint32

        lib.esmc_tokenizer_eos_id.argtypes = [ctypes.c_void_p]
        lib.esmc_tokenizer_eos_id.restype = ctypes.c_uint32

        lib.esmc_tokenizer_encode.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.esmc_tokenizer_encode.restype = ctypes.c_int

        lib.esmc_tokenizer_decode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.esmc_tokenizer_decode.restype = ctypes.c_int

        lib.esmc_tokenizer_build_sem_vocab.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(VocabToken),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.esmc_tokenizer_build_sem_vocab.restype = ctypes.c_int
        _BOUND = True
    return lib


class GgufTokenizer:
    def __init__(self, gguf: GgufFile) -> None:
        self._lib = _lib()
        handle = ctypes.c_void_p()
        check_status(
            self._lib.esmc_tokenizer_create(gguf._handle, ctypes.byref(handle)),
            "esmc_tokenizer_create",
        )
        self._handle = handle

    @property
    def vocab_size(self) -> int:
        return int(self._lib.esmc_tokenizer_vocab_size(self._handle))

    @property
    def bos_id(self) -> int:
        return int(self._lib.esmc_tokenizer_bos_id(self._handle))

    @property
    def eos_id(self) -> int:
        return int(self._lib.esmc_tokenizer_eos_id(self._handle))

    def encode(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        max_ids = max(16, len(raw) * 2)
        out = (ctypes.c_uint32 * max_ids)()
        count = ctypes.c_size_t(0)
        check_status(
            self._lib.esmc_tokenizer_encode(
                self._handle, raw, len(raw), out, max_ids, ctypes.byref(count)
            ),
            "esmc_tokenizer_encode",
        )
        return [int(out[i]) for i in range(count.value)]

    def decode(self, ids: list[int]) -> str:
        arr = (ctypes.c_uint32 * len(ids))(*ids) if ids else (ctypes.c_uint32 * 0)()
        needed = ctypes.c_size_t(0)
        check_status(
            self._lib.esmc_tokenizer_decode(self._handle, arr, len(ids), None, 0, ctypes.byref(needed)),
            "esmc_tokenizer_decode(size)",
        )
        buf = ctypes.create_string_buffer(needed.value + 1)
        check_status(
            self._lib.esmc_tokenizer_decode(
                self._handle, arr, len(ids), buf, len(buf), ctypes.byref(needed)
            ),
            "esmc_tokenizer_decode",
        )
        return buf.value.decode("utf-8", errors="strict")

    def build_sem_vocab(self) -> list[tuple[int, int, int, str]]:
        n = self.vocab_size
        arr = (VocabToken * n)()
        count = ctypes.c_size_t(0)
        check_status(
            self._lib.esmc_tokenizer_build_sem_vocab(self._handle, arr, n, ctypes.byref(count)),
            "esmc_tokenizer_build_sem_vocab",
        )
        return [
            (
                int(arr[i].token_id),
                int(arr[i].kind),
                int(arr[i].type_tag),
                arr[i].name.decode("utf-8", errors="replace"),
            )
            for i in range(count.value)
        ]

    def close(self) -> None:
        if self._handle:
            self._lib.esmc_tokenizer_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> GgufTokenizer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
