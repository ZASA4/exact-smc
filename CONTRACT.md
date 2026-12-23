# exact-smc Engineering Contract

## Scope
`exact-smc` is a zero-dependency C++20/POSIX/Apple-Silicon inference engine and Python 3.12 `ctypes` runtime unifying Exact Twisted SMC, an `O(1)` Persistent Semantic Verifier, a zero-copy `mmap` GGUF v3 parser (`F32`/`F16`/`Q8_0`/`Q4_0`/`Q4_K`/`Q6_K`), a native GGUF BPE/SentencePiece tokenizer, multi-core NEON/SDOT and Apple Metal GPU GEMV backends, a quantized Transformer decoder over a Zero-Copy Radix-Paged KV-Cache, a Lyapunov-stable dual-tier memory state, and FIPS SHA-256 Merkle-DAG Proof-Carrying Execution Certificates (PCEC).

## Mathematical & Systems Invariants
1. **Exact Twisted SMC Unbiasedness**: `log w_t = log w_{t-1} + log Z_t(x_{<t})`, `Z_t = sum_{v in V_valid} P(v | x_{<t})`. Dead ends (`log Z_t = -inf`) get zero weight without `NaN`/`Inf`. Deterministic systematic resampling triggers when `ESS < tau * N`.
2. **Semantic Soundness & `O(1)` Forking**: Persistent lexical scope/capability nodes use atomic refcounts (`g_live_nodes == 0` at teardown). Incremental typed verification compiles 64-bit vocabulary bitmasks from native GGUF tokens; NEON `vbslq_f32` and scalar maskers are bit-identical and block unauthorized tools, undeclared symbols, and type mismatches (`0.0` adversarial violation rate).
3. **Zero-Copy GGUF v3, Multi-Core NEON/SDOT & K-Quants**: `mmap` reader validates magic, version 3, alignment, bounds, and integer overflows across KV arrays and `F32`/`F16`/`Q8_0`/`Q4_0`/`Q4_K` (144 B)/`Q6_K` (210 B) tensors. Persistent C++20 threadpool + 4-row unrolled NEON/SDOT GEMV matches scalar within `<= 1e-4`.
4. **Apple Metal Unified-Memory Backend**: Native MSL simdgroup-reduced (`simd_sum`) Q8_0/Q4_0 kernels over `MTLResourceStorageModeShared` match CPU reference within `<= 1e-3` on Apple Silicon release builds. Sanitizers and Linux/headless VMs seamlessly compile or fall back to multi-core CPU (`metal_available = false`) with zero crashes.
5. **Zero-Copy Radix-Paged KV-Cache & Transformer**: 64-byte aligned pages with atomic refcounts. `fork` and `apply_resampling` remap page pointers only (`0` payload bytes copied). CoW split occurs only on mutation of a shared partial tail page. Incremental decode matches fresh uncached replay within `<= 1e-4`.
6. **Lyapunov-Stable Fast-Weight Delta State**: Tier-1 symbolic map guarantees exact recall. Tier-2 matrix enforces `S_t = alpha * S_{t-1} * (I - beta * k_hat * k_hat^T) + beta * v * k_hat^T` with `alpha in (0, 1)`, `beta in (0, 2)`, `||k_hat||_2 == 1`, guaranteeing bounded Frobenius norm over `>= 10,000` steps.
7. **PCEC Cryptographic Auditability**: Self-contained FIPS 180-4 SHA-256 + RFC 2104 HMAC-SHA256 binds 6 execution leaves (GGUF header, semantic policy, SMC config, ESS trace, output tokens, Lyapunov state) into a domain-separated binary Merkle-DAG root and constant-time verified `auth_tag` (`100%` 1-bit tamper detection in `< 500 us`).

## 8-Gate Verification (`./scripts/verify.sh`)
- `G1`: Every `*.h`, `*.hpp`, `*.cpp`, `*.mm`, `*.py` under `core/` and `runtime/` is `<= 300` lines.
- `G2`: Zero matches for forbidden marker tokens in `core/` and `runtime/`.
- `G3`: Clean release build under `-std=c++20 -Wall -Wextra -Werror -O3 -pthread` (Metal Obj-C++ on macOS release only).
- `G4`: AddressSanitizer + UndefinedBehaviorSanitizer (`test_suite_asan`, 0 leaks, 0 UB, CPU fallback).
- `G5`: ThreadSanitizer (`test_suite_tsan`, 0 data races, CPU fallback).
- `G6`: Release test suite (`build/test_suite`, 12/12 C++ suites including Metal GPU parity when available).
- `G7`: Python `pytest` suite (`runtime/tests`, 15/15 tests including PCEC CLI verification & tamper rejection).
- `G8`: Live hardware benchmark emission (`benchmarks/latest.json`) verifying zero-copy, zero semantic violations, and bounded Lyapunov norm.

## Discipline
- C++20 STL + OS/Apple native APIs only (`-pthread`, `<arm_neon.h>`, `-framework Metal -framework Foundation` on macOS release). Python 3.12 stdlib + `pytest` only.
- Dual-OS parity across `macos-latest` (`arm64`) and `ubuntu-latest` (`x86_64`).
- Anti-timer cap: max 2 retries per failing gate. Zero AI co-author trailers in commits.
