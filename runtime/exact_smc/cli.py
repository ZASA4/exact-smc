"""Zero-dependency CLI for GGUF inspection, self-tests, PCEC verification, and local discovery."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

from .abi import abi_version, query_hw_caps
from .gguf import GgufFile
from .memory import LyapunovFastState
from .metal import metal_available, metal_device_name
from .pcec import load_pcec, verify_pcec
from .smc import ExactSMCEngine

_GGUF_MAGIC = 0x46554747


def inspect_gguf(path: str) -> dict[str, object]:
    with GgufFile(path) as g:
        return {
            "path": path,
            "version": g.version,
            "kv_count": g.kv_count,
            "tensor_count": g.tensor_count,
            "tensors": g.tensors()[:16],
        }


def probe_local_gguf() -> list[dict[str, object]]:
    roots = [
        Path.home() / ".ollama" / "models" / "blobs",
        Path.home() / ".cache" / "lm-studio" / "models",
    ]
    found: list[dict[str, object]] = []
    for root in roots:
        if not root.is_dir():
            continue
        for entry in sorted(root.rglob("*")):
            if not entry.is_file():
                continue
            try:
                with entry.open("rb") as fh:
                    hdr = fh.read(8)
                if len(hdr) < 8:
                    continue
                magic, version = struct.unpack("<II", hdr)
                if magic == _GGUF_MAGIC:
                    found.append(
                        {
                            "path": str(entry),
                            "version": version,
                            "size_bytes": entry.stat().st_size,
                        }
                    )
            except OSError:
                continue
    return found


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
        "metal_available": metal_available(),
        "metal_device": metal_device_name(),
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
    group.add_argument("--verify-cert", type=str, help="Verify a PCEC JSON certificate")
    group.add_argument("--probe-local-gguf", action="store_true", help="List local GGUF model files")
    args = parser.parse_args(argv)
    if args.inspect_gguf:
        print(json.dumps(inspect_gguf(args.inspect_gguf), indent=2))
        return 0
    if args.probe_local_gguf:
        print(json.dumps({"models": probe_local_gguf()}, indent=2))
        return 0
    if args.verify_cert:
        ok = verify_pcec(load_pcec(args.verify_cert))
        print(json.dumps({"valid": ok}, indent=2))
        return 0 if ok else 1
    print(json.dumps(run_self_test(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
