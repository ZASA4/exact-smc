import ctypes
import math
import pathlib
import struct
import tempfile

from exact_smc.abi import load_library


class RopeConfig(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("base_theta", ctypes.c_float),
        ("factor", ctypes.c_float),
        ("low_freq_factor", ctypes.c_float),
        ("high_freq_factor", ctypes.c_float),
        ("original_context_length", ctypes.c_uint32),
        ("attention_factor", ctypes.c_float),
    ]


class TextSpan(ctypes.Structure):
    _fields_ = [
        ("offset", ctypes.c_size_t),
        ("length", ctypes.c_size_t),
        ("is_special", ctypes.c_int),
    ]


def _make_shard(path: pathlib.Path, split_no: int, tensor_name: str, val: float) -> None:
    buf = bytearray()
    buf += struct.pack("<IIQQ", 0x46554747, 3, 1, 2)
    for k, v in [("split.no", split_no), ("split.count", 2)]:
        kb = k.encode()
        buf += struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, v)
    tb = tensor_name.encode()
    buf += struct.pack("<Q", len(tb)) + tb + struct.pack("<IQII", 1, 4, 0, 0)
    while len(buf) % 32 != 0:
        buf.append(0)
    buf += struct.pack("<4f", val, val + 1.0, val + 2.0, val + 3.0)
    path.write_bytes(buf)


def test_sharded_gguf_rope_and_byte_bpe():
    lib = load_library()
    lib.esmc_rope_compute_inv_freq.argtypes = [ctypes.POINTER(RopeConfig), ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
    lib.esmc_gpt2_bytes_to_unicode.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    lib.esmc_gpt2_unicode_to_bytes.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    lib.esmc_gpt2_split_special_tokens.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t,
        ctypes.POINTER(TextSpan), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
    ]

    cfg = RopeConfig(type=2, base_theta=10000.0, factor=4.0, low_freq_factor=1.0, high_freq_factor=4.0, original_context_length=4096, attention_factor=1.0)
    freqs = (ctypes.c_float * 32)()
    lib.esmc_rope_compute_inv_freq(ctypes.byref(cfg), 64, freqs)
    assert math.isclose(freqs[0], 1.0, rel_tol=1e-5, abs_tol=1e-5)

    sample = "مرحبا exact-smc!".encode("utf-8")
    ubuf = ctypes.create_string_buffer(256)
    ulen = ctypes.c_size_t()
    assert lib.esmc_gpt2_bytes_to_unicode(sample, len(sample), ubuf, 256, ctypes.byref(ulen)) == 0
    bbuf = ctypes.create_string_buffer(256)
    blen = ctypes.c_size_t()
    assert lib.esmc_gpt2_unicode_to_bytes(ubuf.raw[:ulen.value], ulen.value, bbuf, 256, ctypes.byref(blen)) == 0
    assert bbuf.raw[:blen.value] == sample

    specials = (ctypes.c_char_p * 2)(b"<|im_start|>", b"<|eot_id|>")
    text = b"<|im_start|>test<|eot_id|>"
    spans = (TextSpan * 8)()
    n_spans = ctypes.c_size_t()
    assert lib.esmc_gpt2_split_special_tokens(text, len(text), specials, 2, spans, 8, ctypes.byref(n_spans)) == 0
    assert n_spans.value == 3
    assert spans[0].is_special == 1 and spans[1].is_special == 0 and spans[2].is_special == 1

    with tempfile.TemporaryDirectory() as td:
        p1 = pathlib.Path(td) / "model-00001-of-00002.gguf"
        p2 = pathlib.Path(td) / "model-00002-of-00002.gguf"
        _make_shard(p1, 0, "t0", 1.0)
        _make_shard(p2, 1, "t1", 9.0)
        lib.esmc_gguf_sharded_open.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
        lib.esmc_gguf_sharded_total_tensors.argtypes = [ctypes.c_void_p]
        lib.esmc_gguf_sharded_total_tensors.restype = ctypes.c_uint64
        lib.esmc_gguf_sharded_close.argtypes = [ctypes.c_void_p]
        arr = (ctypes.c_char_p * 2)(str(p1).encode(), str(p2).encode())
        sh = ctypes.c_void_p()
        assert lib.esmc_gguf_sharded_open(arr, 2, 0, ctypes.byref(sh)) == 0
        assert lib.esmc_gguf_sharded_total_tensors(sh) == 2
        lib.esmc_gguf_sharded_close(sh)
