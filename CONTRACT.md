# exact-smc Engineering Contract

## Scope
`exact-smc` is a zero-dependency C++20/POSIX/Apple-Silicon inference engine and Python 3.12 `ctypes` runtime unifying Exact Twisted SMC, an `O(1)` Persistent Semantic Verifier, a zero-copy `mmap` GGUF v3 parser (`Q8_0`/`Q4_0`/`F32`), a quantized Transformer decoder over a Zero-Copy Radix-Paged KV-Cache, and a Lyapunov-stable dual-tier memory state.

## Mathematical & Systems Invariants
1. **Exact Twisted SMC Unbiasedness**: `log w_t = log w_{t-1} + log Z_t(x_{<t})`, `Z_t = sum_{v in V_valid} P(v | x_{<t})`. Dead ends (`log Z_t = -inf`) get zero weight without `NaN`/`Inf`. Deterministic systematic resampling triggers when `ESS < tau * N`.
2. **Semantic Soundness & `O(1)` Forking**: Persistent lexical scope/capability nodes use atomic refcounts (`g_live_nodes == 0` at teardown). Incremental typed verification compiles 64-bit vocabulary bitmasks; NEON `vbslq_f32` and scalar maskers are bit-identical and block unauthorized tools, undeclared symbols, and type mismatches (`0.0` adversarial violation rate).
3. **Zero-Copy GGUF v3 & Quantized Kernels**: `mmap` reader validates magic, version 3, alignment, bounds, and integer overflows across all KV types and `F32`/`F16`/`Q8_0`/`Q4_0` descriptors. Baseline ARMv8.0 NEON GEMV matches scalar within `<= 1e-4`.
4. **Zero-Copy Radix-Paged KV-Cache & Transformer**: 64-byte aligned pages with atomic refcounts. `fork` and `apply_resampling` remap page pointers only (`0` payload bytes copied). CoW split occurs only on mutation of a shared partial tail page. Incremental decode matches fresh uncached replay within `<= 1e-4`.
5. **Lyapunov-Stable Fast-Weight Delta State**: Tier-1 symbolic map guarantees exact recall. Tier-2 matrix enforces `S_t = alpha * S_{t-1} * (I - beta * k_hat * k_hat^T) + beta * v * k_hat^T` with `alpha in (0, 1)`, `beta in (0, 2)`, `||k_hat||_2 == 1`, guaranteeing bounded Frobenius norm over `>= 10,000` steps without null-space freeze.

## 8-Gate Verification (`./scripts/verify.sh`)
- `G1`: Every `*.h`, `*.hpp`, `*.cpp`, `*.py` under `core/` and `runtime/` is `<= 300` lines.
- `G2`: Zero matches for forbidden marker tokens in `core/` and `runtime/`.
- `G3`: Clean release build under `-std=c++20 -Wall -Wextra -Werror -O3 -pthread`.
- `G4`: AddressSanitizer + UndefinedBehaviorSanitizer (`test_suite_asan`, 0 leaks, 0 UB).
- `G5`: ThreadSanitizer (`test_suite_tsan`, 0 data races).
- `G6`: Release test suite (`build/test_suite`).
- `G7`: Python `pytest` suite (`runtime/tests`).
- `G8`: Live hardware benchmark emission (`benchmarks/latest.json`) verifying zero-copy, zero semantic violations, and bounded Lyapunov norm.

## Discipline
- C++20 STL + OS/Apple APIs only (`-pthread`, `<sys/mman.h>`, `<fcntl.h>`). Python 3.12 stdlib + `pytest` only.
- Baseline ARMv8.0 NEON intrinsics only; portable C++20/POSIX parity on `ubuntu-latest` (`x86_64`) and `macos-latest` (`arm64`).
- Anti-timer cap: max 2 retries per failing gate. Zero AI co-author trailers in commits.
