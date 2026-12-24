"""Python tests for Depth-6 Adaptive Tree-Topology Speculative SMC C ABI."""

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


class TreeSpecResultStruct(ctypes.Structure):
    _fields_ = [
        ("accepted_count", ctypes.c_uint32),
        ("emitted_count", ctypes.c_uint32),
        ("dead_end", ctypes.c_uint32),
        ("accepted_path_nodes", ctypes.c_uint32 * 32),
        ("delta_log_weight", ctypes.c_double),
        ("final_log_psi", ctypes.c_double),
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


def test_tree_adaptive_depth6_and_step() -> None:
    lib = load_library()
    lib.esmc_tree_build_adaptive_draft.argtypes = [
        ctypes.c_uint32,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(SpecTreeStruct),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.esmc_tree_build_adaptive_draft.restype = ctypes.c_int
    lib.esmc_tree_spec_smc_step.argtypes = [
        ctypes.POINTER(SpecTreeStruct),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(TreeSpecResultStruct),
    ]
    lib.esmc_tree_spec_smc_step.restype = ctypes.c_int

    q = (ctypes.c_float * 4)(0.62, 0.25, 0.13, 0.0)
    tree = SpecTreeStruct()
    node_q = (ctypes.c_float * 32)()
    assert lib.esmc_tree_build_adaptive_draft(0, 4, q, 6, 32, 3, ctypes.byref(tree), node_q) == 0
    assert tree.num_nodes == 32
    assert max(tree.depth[i] for i in range(tree.num_nodes)) >= 6

    logits = (ctypes.c_float * (32 * 4))(*([1.5, 0.6, 0.1, 3.0] * 32))
    masks = (ctypes.c_uint8 * (32 * 4))(*([1, 1, 1, 0] * 32))
    rng = ctypes.c_uint64(123456789)
    emitted = (ctypes.c_uint32 * 32)()
    res = TreeSpecResultStruct()
    assert lib.esmc_tree_spec_smc_step(
        ctypes.byref(tree), 4, node_q, logits, masks, None, 0.0, ctypes.byref(rng), emitted, ctypes.byref(res)
    ) == 0
    assert res.dead_end == 0
    assert res.emitted_count >= 1
    assert all(emitted[i] != 3 for i in range(res.emitted_count))
