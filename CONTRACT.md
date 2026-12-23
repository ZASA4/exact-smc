# exact-smc Engineering Contract

## Scope & Architecture
`exact-smc` provides a C++20/POSIX/Apple-Silicon library and zero-dependency Python 3.12 `ctypes` runtime for Exact Twisted Sequential Monte Carlo (SMC) constrained decoding backed by a Zero-Copy Radix-Paged KV-Cache.

## Mathematical & Memory Invariants
1. **Exact Twisted SMC Unbiasedness**: Importance weights accumulate in log space as `log w_t = log w_{t-1} + log Z_t(x_{<t})`, where `Z_t = sum_{v in V_valid} P(v | x_{<t})`. Dead-end states (`Z_t = 0`, `log Z_t = -inf`) receive zero weight without producing `NaN` or `Inf`. Deterministic systematic resampling runs in `O(N)` when `ESS < tau * N`.
2. **Zero-Copy Radix-Paged KV-Cache**: KV pages are 64-byte aligned with atomic reference counts (`std::atomic<uint32_t>`). `fork_sequence` and `apply_resampling` manipulate page-table entries and refcounts only (`0` KV payload bytes copied on shared prefixes). Partial tail pages undergo Copy-on-Write split only on mutation when `refcount > 1`. Every page allocated must be reclaimed when all referencing sequences are released.
3. **Cross-Platform Hardware Parity**: Apple Silicon paths (`__APPLE__ && __aarch64__`, `<arm_neon.h>`, `sysctlbyname`) maintain portable C++20/POSIX scalar reference implementations with verified numerical parity (`max_abs_err <= 1e-5`).

## 8-Gate Verification (`./scripts/verify.sh`)
- `G1`: Micro-cell law — every `*.h`, `*.hpp`, `*.cpp`, `*.py` under `core/` and `runtime/` is `<= 300` lines.
- `G2`: Zero-slop check — zero matches for `TODO`, `FIXME`, `NotImplementedError`, `STUB`, or `MOCK` in `core/` and `runtime/`.
- `G3`: Release build — `make clean && make release` under `-std=c++20 -Wall -Wextra -Werror -O3 -pthread` with 0 warnings.
- `G4`: Memory/UB sanitization — `make san_mem && ./build/test_suite_asan` (`-fsanitize=address,undefined -fno-omit-frame-pointer`).
- `G5`: Thread sanitization — `make san_thread && ./build/test_suite_tsan` (`-fsanitize=thread`).
- `G6`: Release test suite — `./build/test_suite` (SIMD-vs-scalar parity, convergence proofs, zero-copy assertions).
- `G7`: Python runtime tests — `pytest -q runtime/tests`.
- `G8`: Deterministic benchmark emission — `benchmarks/latest.json` generated from live hardware measurements.

## Execution Discipline
- Zero external C++ dependencies (C++20 STL + OS/Apple APIs only).
- Zero external Python runtime dependencies (stdlib + `pytest` for tests only).
- Anti-timer hard cap: maximum 2 fix retries per failing gate before halting with a 5-line root-cause diagnosis.
- Commits carry zero AI co-author trailers.
