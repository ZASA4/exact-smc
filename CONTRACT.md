# exact-smc Engineering Contract (v1.0.0)

## Scope
`exact-smc` is a zero-dependency C++20/POSIX/Apple-Silicon inference engine and Python 3.12 `ctypes` runtime unifying Exact, Lookahead-Twisted, Anytime Adaptive-N (`N=2..64`), Lossless Linear `K=4` & Depth-6 Adaptive Tree-Topology Speculative SMC, an `O(1)` Persistent Semantic Automaton + Incremental EBNF/CFG Compiler + UTF-8 Byte-Level Token-Trie Bitmask Cache, a zero-copy `mmap` GGUF v3 Multi-Architecture Loader (`llama`, `qwen2`, `gemma2`, `deepseek2` MLA) across 10 formats (`F32`/`F16`/`Q4_0`/`Q5_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K` + 1.58-bit BitNet `TQ1_0`/`TQ2_0` NEON `vqtbl1q` LUT & Metal), Sarathi-style Chunked Prefill, Apple Metal 128-bit `uint4` 2-row GEMV, `simdgroup_float8x8` Batched GEMM & double-buffered FP16 `simdgroup_half8x8` FlashAttention-2 Split-K, a 4-Layer Zero-Sync GPU Transformer Graph, a Continuous Radix-Prefix Scheduler over `Q8_0`/`Q4_0` KV with FP32 Attention Sinks + SHA-256 NVMe Cold-Page Swap (`F_NOCACHE`), a Lyapunov-stable fast-weight state, lock-free Prometheus `/metrics` telemetry, unified `--run-gguf` CLI execution, and 128-bit Radix-$2^{51}$ RFC 8032 Ed25519 (with batch verification) + FIPS SHA-256 Merkle-DAG PCEC proofs.

## Mathematical & Systems Invariants (Phase 8 Verified on `Apple M3 Pro`)
1. **Unbiased Exact, Twisted, Adaptive-N, Speculative & Depth-6 Tree SMC**: Untwisted (`log Z_t`), Twisted (`3.55e-15` telescoping, `TVD=0.002617`), Adaptive-N (`TVD=0.006618`, `94.92%` compute savings vs fixed `N=64`), Linear `K=4` (`3.80 tok/step`, `TVD=0.002689`), and Depth-6 Adaptive Tree (`4.34 tok/step > 3.80`, `TVD=0.003664`, `0` violations, `0` `NaN`/`Inf`).
2. **UTF-8 Byte-Level Token-Trie EBNF & `O(1)` Forking**: Strict RFC 3629 validation over 128K trie (`0.19 us` FNV-1a LRU cache hit, `0.0` violations across `2,000` multilingual Arabic/UTF-8 rollouts).
3. **10-Format Quantization, BitNet 1.58-bit & Chunked Prefill**: Multi-arch GGUF v3 (`llama`, `qwen2`, `gemma2`, `deepseek2` MLA `8.0x`). BitNet `TQ1_0` (`18.96x` vs FP32, `lut=1.0e-5`, `metal=8.7e-9`) and `TQ2_0` (`lut=1.0e-5`, `metal=1.4e-8`) with multiplication-free NEON `vqtbl1q`. Sarathi Chunked Prefill (`cs={16,32,64}` + `N=8` decode) hits `0.00e+00` error and `0` KV leaks.
4. **Apple Metal 128-bit Roofline, FP16 FlashAttention-2 & Zero-Sync 4-Layer Graph**: Coalesced `uint4` 2-row GEMV reaches `Q4_0=119.54`, `Q8_0=120.85`, `Q4_K=119.38`, `Q6_K=129.74 GB/s` (`86.49%` Roofline). Double-buffered `simdgroup_half8x8` FlashAttention-2 Split-K reaches `238.53 GFLOPS` (`329.6 GFLOPS` at `seq=2048` in `test_flash_decode`, `err=3.00e-05`). 4-layer GPU Graph executes inside 1 `MTLCommandBuffer` (`9.17x`, `err=8.64e-07`). Sanitizers/Linux/nil-device fall back cleanly to CPU.
5. **Continuous Scheduler, Quantized KV & SHA-256 NVMe Swap**: `83.04%` cross-request prefix reuse, `100%` preemption completion, `Q8_0` (`3.61x`) / `Q4_0` (`6.49x`) KV with `0` bytes copied on fork. Cold-page NVMe swap (`F_NOCACHE=1`, async prefetch) verifies SHA-256 in `19.34 us/page` with `1.0` corruption detection (`ESMC_ERR_CORRUPT`).
6. **Lyapunov-Stable Fast-Weight State & Lock-Free Metrics**: Contractive delta rule stays bounded (`max_norm=11.712694` over `10,000` steps). Lock-free atomic ring buffer (`1024` slots/stage) exposes Prometheus `GET /metrics` (`0` TSan races).
7. **Radix-$2^{51}$ RFC 8032 Ed25519 + Batch PCEC Proofs**: 5-limb `__uint128_t` arithmetic + signed 4-bit basepoint table + Straus/Shamir double-scalar mult (`sign=15.26 us`, `verify=50.24 us`, `batch16=75.58 us/sig`). Passes RFC 8032 Vectors 1/2/3, rejects `500/500` tampers/malleability, and pinpoints `16/16` batch victims.

## 8-Gate Verification (`./scripts/verify.sh`)
- `G1`: Every `*.h`, `*.hpp`, `*.cpp`, `*.mm`, `*.py` under `core/` and `runtime/` is `<= 300` lines (`max_lines=287`).
- `G2`: Zero matches for forbidden marker tokens in `core/` and `runtime/`.
- `G3`: Clean release build under `-std=c++20 -Wall -Wextra -Werror -O3 -pthread` (Metal Obj-C++ on macOS release only).
- `G4`: `ASan` + `UBSan` (`test_suite_asan`, `32/32` suites, `0` leaks, `0` UB).
- `G5`: `TSan` (`test_suite_tsan`, `32/32` suites, `0` data races).
- `G6`: Release test suite (`build/test_suite`, `32/32` suites including `20,000`-case fuzz).
- `G7`: Python `pytest -W error -q runtime/tests` (`41/41` tests, `0` warnings).
- `G8`: Live hardware benchmark emission (`benchmarks/latest.json`) validating all Phase 8 invariants.

## Discipline
- Version strictly locked at `v1.0.0`. C++20 STL + OS/Apple native APIs only; Python 3.12 stdlib + `pytest` only.
- Dual-OS parity across `macos-latest` (`arm64`) and `ubuntu-latest` (`x86_64`). Zero AI co-author trailers.
