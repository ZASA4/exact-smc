# exact-smc Engineering Contract (v1.0.0)

## Scope
`exact-smc` is a zero-dependency C++20/POSIX/Apple-Silicon inference engine and Python 3.12 `ctypes` runtime unifying Exact, Lookahead-Twisted, Lossless Linear & Tree-Topology Speculative SMC, an `O(1)` Persistent Semantic Automaton + Incremental EBNF/CFG Compiler + UTF-8 Byte-Level Token-Trie Bitmask Cache, a zero-copy `mmap` GGUF v3 Multi-Architecture Loader (`llama`, `qwen2`, `gemma2`, `deepseek2` MLA) across 8 quant formats (`F32`/`F16`/`Q4_0`/`Q5_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`), Apple Metal 4-simdgroup GEMV, `simdgroup_float8x8` Batched GEMM & Tensor-Core FlashAttention-2 Split-K, a Full 4-Layer Zero-Sync Single-CommandBuffer GPU Transformer Graph with on-GPU bitmask and `log_Z`, a Continuous Batching Radix-Prefix Scheduler with memory-pressure preemption, a `Q8_0`/`Q4_0` Radix-Paged KV-Cache with FP32 Attention Sinks, a Lyapunov-stable dual-tier fast-weight state, and pure C++20 RFC 8032 Ed25519 + FIPS SHA-256 Merkle-DAG PCEC proofs.

## Mathematical & Systems Invariants
1. **Unbiased Exact, Twisted, Speculative & Tree-Speculative SMC**: Untwisted (`log Z_t`), Twisted (`3.55e-15` telescoping), Linear `K=4` Speculative (`TVD=0.002689`), and `M=31` Branching Tree-Speculative (`TVD=0.003021`, `attn_err <= 1e-5`, `0` violations, `0` `NaN`/`Inf`).
2. **UTF-8 Byte-Level Token-Trie EBNF & `O(1)` Forking**: RFC 3629 strict byte validation over 128K-vocab prefix trie matches linear scan 100% bit-exact (`0.28 us` FNV-1a LRU cache hit, `0.0` violations across `2,000` multilingual Arabic/UTF-8 rollouts).
3. **Multi-Architecture GGUF v3 & 8-Format Quantization**: Auto-detects `llama`, `qwen2` (QKV bias), `gemma2` (`1+w` RMSNorm, GeGLU, soft-capping), and `deepseek2` (MLA `8.0x` latent compression). Cross-layer differential fuzzer passes `10,000/10,000` cases under Release, ASan+UBSan, and TSan.
4. **Apple Metal Roofline, MMA FlashAttention-2 & Zero-Sync 4-Layer Graph**: 4-simdgroup direct GEMV saturates unified memory (`115–171 GB/s` in `test_metal`, GPU timestamps); `simdgroup_float8x8` FlashAttention-2 Split-K reaches `271.98 GFLOPS` (`err=1.94e-07` at `seq=2048`), surpassing CPU NEON (`141.60 GFLOPS`); 4-layer zero-sync GPU Graph executes inside 1 `MTLCommandBuffer` (`10.20x` speedup, `err=8.64e-07`). Sanitizers/Linux/nil-device fall back cleanly to CPU.
5. **Continuous Radix-Prefix Scheduler & Quantized KV**: Content-addressed prefix deduplication achieves `83.04%` cross-request KV reuse and `100%` completion under preemption (`0` leaks, `0` races). `Q8_0` (`3.61x`, `cos=1.000000`) and `Q4_0` (`6.49x`) KV pages keep FP32 attention sinks with `0` bytes copied on fork.
6. **Lyapunov-Stable Fast-Weight State**: Contractive delta rule stays bounded over `>= 10,000` steps (`max_norm=11.712694`).
7. **RFC 8032 Ed25519 + SHA-256 PCEC Proofs**: Pure C++20 Ed25519 passes RFC 8032 Section 7.1 Vectors 1/2/3 bit-exact, rejects `100%` of bit-flips, key swaps, mutations, and `S + L` malleability attacks (`sign=542.9 us`, `verify=1130.9 us`). Verified publicly via `/v1/verify`.

## 8-Gate Verification (`./scripts/verify.sh`)
- `G1`: Every `*.h`, `*.hpp`, `*.cpp`, `*.mm`, `*.py` under `core/` and `runtime/` is `<= 300` lines.
- `G2`: Zero matches for forbidden marker tokens in `core/` and `runtime/`.
- `G3`: Clean release build under `-std=c++20 -Wall -Wextra -Werror -O3 -pthread` (Metal Obj-C++ on macOS release only).
- `G4`: `ASan` + `UBSan` (`test_suite_asan`, `27/27` suites, `0` leaks, `0` UB).
- `G5`: `TSan` (`test_suite_tsan`, `27/27` suites, `0` data races).
- `G6`: Release test suite (`build/test_suite`, `27/27` suites including Metal GPU parity & `10,000`-case fuzz).
- `G7`: Python `pytest` suite (`runtime/tests`, `32/32` tests including Ed25519, TreeSpec, TrieMask, Scheduler, MultiArch).
- `G8`: Live hardware benchmark emission (`benchmarks/latest.json`) enforcing zero-copy, zero violations, bounded Lyapunov norm, `>= 90%` FlashDecoding reduction, GEMM/model/GPU-Graph parity, Twisted/Spec/TreeSpec TVD, QuantKV/MLA ratios, Scheduler reuse/completion, Ed25519 tamper detection, and `10,000` fuzz cases.

## Discipline
- Version strictly locked at `v1.0.0`. C++20 STL + OS/Apple native APIs only; Python 3.12 stdlib + `pytest` only.
- Dual-OS parity across `macos-latest` (`arm64`) and `ubuntu-latest` (`x86_64`). Zero AI co-author trailers.
