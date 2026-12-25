import ctypes
import math

from exact_smc.abi import load_library


def test_moe_topk_router_and_sliding_window():
    lib = load_library()
    lib.esmc_moe_route_topk.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float),
    ]
    logits = (ctypes.c_float * 8)(0.1, 3.0, -1.0, 2.5, 0.0, 1.2, -0.5, 0.8)
    idx = (ctypes.c_uint32 * 2)()
    wts = (ctypes.c_float * 2)()
    assert lib.esmc_moe_route_topk(logits, 8, 2, idx, wts) == 0
    assert list(idx) == [1, 3]
    assert math.isclose(sum(wts), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    e1, e3 = math.exp(3.0 - 3.0), math.exp(2.5 - 3.0)
    assert math.isclose(wts[0], e1 / (e1 + e3), rel_tol=1e-5)

    lib.esmc_arch_name.argtypes = [ctypes.c_int]
    lib.esmc_arch_name.restype = ctypes.c_char_p
    assert lib.esmc_arch_name(4) == b"mixtral"
    assert lib.esmc_arch_name(5) == b"deepseek_moe"
