# exact-smc Engineering Contract (v1.0.0)

## Scope
`exact-smc` is a zero-dependency C++20/POSIX/Apple-Silicon inference engine and Python 3.12 `ctypes` runtime unifying Exact & Lookahead-Twisted SMC, an `O(1)` Persistent Semantic Verifier, a zero-copy `mmap` GGUF v3 parser (`F32`/`F16`/`Q8_0`/`Q4_0`/`Q4_K`/`Q6_K`), a native GGUF BPE/SentencePiece tokenizer, multi-core NEON/SDOT & Apple Metal GPU GEMV + Batched Multi-Particle GEMM backends, 4-particle register-tiled NEON & Metal GPU Shared-Prefix FlashDecoding over a Zero-Copy Radix-Paged KV-Cache, a mixed-quant (`Q4_K_M`) batched Transformer decoder, a Lyapunov-stable dual-tier memory state, and FIPS SHA-256 Merkle-DAG PCEC certificates.

## Mathematical & Systems Invariants
1. **Unbiased Exact & Lookahead-Twisted SMC**: Untwisted SMC updates `log w_t = log w_{t-1} + log Z_t`. Lookahead-twisted SMC updates `log w_t = log w_{t-1} + log Z_t + log psi_t - log psi_{t-1}` with terminal un-twisting `log w_T -= log psi_T` (telescoping identity `<= 1e-12` in FP64). Adaptive ESS threshold + low-variance stratified resampling yields `0` `NaN`/`Inf` across dead ends.
2. **Semantic Soundness & `O(1)` Forking**: Persistent lexical scope/capability nodes use atomic refcounts (`g_live_nodes == 0` at teardown). Incremental 64-bit vocab bitmasks enforce `0.0` adversarial violation rate across NEON and scalar paths.
3. **Zero-Copy GGUF v3, NEON/SDOT & Batched Quantized GEMM**: `mmap` reader validates magic, version 3, alignment, bounds, and overflows across `F32`/`F16`/`Q8_0`/`Q4_0`/`Q4_K`/`Q6_K`. Batched multi-particle GEMM reads each quantized weight block once for `N` particles (`<= 2e-4` CPU error, `<= 5e-4` Metal error vs sequential GEMV).
4. **Apple Metal Unified-Memory Backend**: Threadgroup-SRAM-tiled (`sx[2048]`), 8-row/TG, `simd_sum`-reduced MSL kernels with wide coalesced loads (`ushort`/`uint4`) run on `MTLResourceStorageModeShared`. Sanitizers and Linux fall back cleanly to multi-core CPU (`metal_available = false`).
5. **Shared-Prefix FlashDecoding & Mixed-Quant Transformer**: 64-byte aligned Radix-Paged KV-Cache remaps pointers only (`0` bytes copied). 4-particle register-tiled NEON & Metal SRAM FlashDecoding achieve `>= 90%` prefix page read reduction (`<= 1e-5` CPU, `<= 2e-4` Metal). `esmc_model_decode_batch` executes mixed `Q4_K`/`Q6_K`/`Q8_0`/`F32` layers (`<= 2e-4` vs sequential).
6. **Lyapunov-Stable Fast-Weight State**: Tier-1 symbolic map + Tier-2 contractive delta rule `S_t = alpha * S_{t-1} * (I - beta * k_hat * k_hat^T) + beta * v * k_hat^T` (`alpha in (0, 1)`, `beta in (0, 2)`, `||k_hat||_2 == 1`) stays bounded over `>= 10,000` steps.
7. **PCEC Cryptographic Auditability & Hardened Server**: FIPS 180-4 SHA-256 + RFC 2104 HMAC-SHA256 Merkle-DAG binds 6 execution leaves with `100%` 1-bit tamper detection (`< 500 us`). Local HTTP server enforces `413` body limits, `400` schema guards, zero stacktrace leaks, and 16-client concurrent PCEC verification.

## 8-Gate Verification (`./scripts/verify.sh`)
- `G1`: Every `*.h`, `*.hpp`, `*.cpp`, `*.mm`, `*.py` under `core/` and `runtime/` is `<= 300` lines.
- `G2`: Zero matches for forbidden marker tokens in `core/` and `runtime/`.
- `G3`: Clean release build under `-std=c++20 -Wall -Wextra -Werror -O3 -pthread` (Metal Obj-C++ on macOS release only).
- `G4`: AddressSanitizer + UndefinedBehaviorSanitizer (`test_suite_asan`, 16/16 suites, 0 leaks, 0 UB).
- `G5`: ThreadSanitizer (`test_suite_tsan`, 16/16 suites, 0 data races).
- `G6`: Release test suite (`build/test_suite`, 16/16 suites including Metal GPU parity).
- `G7`: Python `pytest` suite (`runtime/tests`, 21/21 tests including Twisted SMC & 16-client server stress).
- `G8`: Live hardware benchmark emission (`benchmarks/latest.json`) enforcing zero-copy, zero violations, bounded Lyapunov norm, `>= 90%` FlashDecoding reduction, GEMM/model parity, and Twisted TVD improvement.

## Phase 5 Highlights (`Apple M3 Pro`, `arm64-apple`, 18.00 GB Unified Memory)
- **Metal GEMV**: `80.42 GB/s` (`Q4_0`), `74.32 GB/s` (`Q6_K`), `65.20 GB/s` (`Q4_K`), `52.53 GB/s` (`Q8_0`).
- **Batched Multi-Particle `Q4_K` GEMM (`N=16`)**: `74.05 GB/s` effective Metal, `3.10x` CPU speedup (`err=9.92e-05`).
- **Shared-Prefix FlashDecoding (`N=32`, GQA `8:2`)**: `146.96 GFLOPS` CPU NEON, `40.79 GFLOPS` Metal, `3.04x` speedup, `93.85%` page reduction.
- **Mixed-Quant `Q4_K_M` Transformer (`N=16`)**: `6.76x` batched vs sequential speedup (`err=8.11e-06`).
- **Lookahead-Twisted SMC (trap chain)**: `N=16` TVD `0.1085 -> 0.0111`; `N=64` TVD `0.0325 -> 0.0026` (vs `0.7382` local mask).

## Discipline
- Version strictly locked at `v1.0.0`. C++20 STL + OS/Apple native APIs only; Python 3.12 stdlib + `pytest` only.
- Dual-OS parity across `macos-latest` (`arm64`) and `ubuntu-latest` (`x86_64`). Zero AI co-author trailers.
