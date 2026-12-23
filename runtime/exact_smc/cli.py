"""Zero-dependency CLI for inspecting GGUF v3 files and running self-tests."""

from __future__ import annotations

import argparse
import json
import sys

from .abi import abi_version, query_hw_caps
from .gguf import GgufFile
from .memory import LyapunovFastState
from .smc import ExactSMCEngine


def inspect_gguf(path: str) -> dict[str, object]:
    with GgufFile(path) as g:
        return {
            "path": path,
            "version": g.version,
            "kv_count": g.kv_count,
            "tensor_count": g.tensor_count,
            "tensors": g.tensors()[:16],
        }


def run_self_test() -> dict[str, object]:
    caps = query_hw_caps()
    with ExactSMCEngine(16, ess_tau=0.5, seed=7) as smc:
        ess = smc.update_weights([-0.1 * i for i in range(16)])
        did, _ = smc.maybe_resample()
    with LyapunovFastState(8, alpha=0.99, beta=0.5) as mem:
        mem.put_fact("runtime", "ok")
        mem.delta_update([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.5] * 8)
        fact = mem.get_fact("runtime")
        norm = mem.frobenius_norm
    return {
        "abi_version": abi_version(),
        "hw_caps": caps,
        "smc_ess": ess,
        "smc_resampled": did,
        "memory_fact": fact,
        "memory_norm": norm,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="exact_smc.cli")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inspect-gguf", type=str, help="Inspect GGUF v3 binary metadata")
    group.add_argument("--self-test", action="store_true", help="Run native ABI self-test")
    args = parser.parse_args(argv)
    if args.inspect_gguf:
        print(json.dumps(inspect_gguf(args.inspect_gguf), indent=2))
        return 0
    print(json.dumps(run_self_test(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
