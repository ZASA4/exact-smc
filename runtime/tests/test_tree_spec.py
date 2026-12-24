"""Python sanity check for Tree-Topology Speculative SMC C ABI symbols."""

from __future__ import annotations

import ctypes

from exact_smc.abi import load_library


class SpecTreeStruct(ctypes.Structure):
    _fields_ = [
        ("num_nodes", ctypes.c_uint32),
        ("parent", ctypes.c_int32 * 32),
        ("token_id", ctypes.c_uint32 * 32),
        ("ancestor_mask", ctypes.c_uint64 * 32),
        ("depth", ctypes.c_uint32 * 32),
    ]


def test_tree_build_masks_abi() -> None:
    lib = load_library()
    lib.esmc_tree_build_masks.argtypes = [ctypes.POINTER(SpecTreeStruct)]
    lib.esmc_tree_build_masks.restype = ctypes.c_int
    t = SpecTreeStruct()
    t.num_nodes = 5
    for i, p in enumerate((-1, 0, 0, 1, 2)):
        t.parent[i] = p
        t.token_id[i] = i
    assert lib.esmc_tree_build_masks(ctypes.byref(t)) == 0
    assert t.ancestor_mask[3] == ((1 << 0) | (1 << 1) | (1 << 3))
    assert t.ancestor_mask[4] == ((1 << 0) | (1 << 2) | (1 << 4))
    assert t.depth[3] == 2
