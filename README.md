# exact-smc

[![CI](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml/badge.svg)](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml)

Zero-dependency C++20 engine and Python 3.12 `ctypes` runtime for **Exact Twisted Sequential Monte Carlo (SMC)** constrained decoding backed by a **Zero-Copy Radix-Paged KV-Cache**.

## Architecture

- **`core/include/exact_smc_abi.h` / `core/src/hw_caps.cpp`**: Thread-safe hardware introspection ABI (`sysctlbyname` on Apple Silicon; `sysconf` on POSIX/Linux).
- **`core/include/exact_smc_engine.h` / `core/smc/`**: Log-space Exact Twisted SMC engine with deterministic SplitMix64 PRNG, dead-end `-inf` pruning, and `O(N)` systematic resampling.
- **`core/include/exact_smc_kv.h` / `core/kv/`**: 64-byte aligned, reference-counted Copy-on-Write Radix-Paged KV-Cache with zero-copy ancestor remapping and ARM64 NEON (`vfmaq_f32`) attention dot-product kernel with scalar parity fallback.
- **`core/bench/bench_runner.cpp`**: High-resolution (`std::chrono::steady_clock`) benchmark emitting `benchmarks/latest.json`.
- **`runtime/exact_smc/`**: Zero-dependency Python 3.12 `ctypes` bindings (`abi.py`, `smc.py`, `kv.py`).

## Mathematical Formulation

Local logit masking samples from `P(x_t | x_{<t}, x_t in V_valid)` independently at each step, discarding the partition ratio:

$$Z_t(x_{<t}) = \sum_{v \in V_{\text{valid}}} P(v \mid x_{<t})$$

Exact Twisted SMC eliminates this sampling bias by maintaining log-space importance weights across `N` particles:

$$\log w_t^{(i)} = \log w_{t-1}^{(i)} + \log Z_t(x_{<t}^{(i)}), \qquad \text{ESS} = \frac{1}{\sum_{i=1}^{N} (\tilde{w}_t^{(i)})^2}$$

When `ESS < tau * N`, deterministic systematic resampling selects ancestor indices `a[0..N-1]` in `O(N)` time and resets weights to uniform. Dead-end trajectories (`Z_t = 0`, `log Z_t = -inf`) receive zero weight without producing `NaN` or `Inf`.

## Verification

Run all 8 verification gates (`G1..G8`):

```bash
./scripts/verify.sh
```

| Gate | Check |
| :--- | :--- |
| `G1` | Micro-cell limit (`<= 300` lines per source file in `core/` and `runtime/`) |
| `G2` | Zero-slop check (no forbidden marker tokens) |
| `G3` | Release build (`-std=c++20 -Wall -Wextra -Werror -O3 -pthread`) |
| `G4` | AddressSanitizer + UndefinedBehaviorSanitizer (`test_suite_asan`) |
| `G5` | ThreadSanitizer (`test_suite_tsan`) |
| `G6` | Release test suite (convergence, zero-copy, CoW, SIMD parity) |
| `G7` | Python `pytest` suite (`runtime/tests`) |
| `G8` | Live benchmark emission to `benchmarks/latest.json` |

## Measured Benchmarks (`benchmarks/latest.json`)

Measured on `arm64-apple` (`neon_enabled: true`, `unified_mem_gb: 18.00`):

| Metric | Value |
| :--- | ---: |
| `tvd_local_masking` | `0.618182` |
| `tvd_exact_smc_n64` | `0.044944` |
| `tvd_exact_smc_n1024` | `0.008977` |
| `kv_resample_32_particles_us` | `1.074958` |
| `kv_zero_copy_bytes_copied` | `0` |
| `simd_attention_gflops` | `14.832428` |
| `simd_scalar_max_abs_err` | `6.675720e-06` |

## Contract

See [CONTRACT.md](CONTRACT.md) for invariants and cross-platform parity guarantees.
