# exact-smc

[![CI](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml/badge.svg)](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ZASA4/exact-smc)](https://github.com/ZASA4/exact-smc/releases/tag/v1.0.0)

Zero-dependency C++20/POSIX/Apple-Silicon inference engine and Python 3.12 `ctypes` runtime unifying:
1. **Exact & Unbiased Lookahead-Twisted Sequential Monte Carlo (SMC)** with adaptive ESS control and low-variance stratified resampling.
2. **`O(1)` Persistent Typed Semantic Automaton** with SIMD bitmask logit enforcement.
3. **Zero-Copy GGUF v3 Reader, Native BPE/SentencePiece Tokenizer, Multi-Core NEON/SDOT & Apple Metal GPU GEMV + Batched Multi-Particle Quantized GEMM** (`F32`, `F16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`).
4. **4-Particle Register-Tiled NEON & Metal GPU Shared-Prefix FlashDecoding** over a **Zero-Copy Radix-Paged KV-Cache** with **Mixed-Quant (`Q4_K_M`) Batched Transformer Decode**.
5. **Lyapunov-Stable Dual-Tier Fast-Weight Delta State**.
6. **FIPS 180-4 SHA-256 / RFC 2104 HMAC-SHA256 Merkle-DAG Proof-Carrying Execution Certificates (PCEC)** and hardened OpenAI-compatible HTTP server.

Dependencies: C++20 STL + OS/Apple native APIs (`-pthread`, `<arm_neon.h>`, `-framework Metal -framework Foundation` on macOS release builds only). Python 3.12 stdlib + `pytest` only. Version strictly locked at `v1.0.0`.

## Mathematical Core

- **Unbiased Lookahead-Twisted SMC**: Particle weights evolve via exact telescoping updates `log w_t = log w_{t-1} + log Z_t(x_{<t}) + log psi_t(x_{<=t}) - log psi_{t-1}(x_{<t})` with terminal un-twisting `log w_T -= log psi_T(x_{<=T})` (verified to `3.55e-15` FP64 error). Adaptive ESS thresholds and stratified resampling prune dead-end traps with zero bias and zero `NaN`/`Inf`.
- **Batched Multi-Particle Weight Reuse**: `Y[N, M] = W_quant[M, K] * X[N, K]` reads each quantized weight block once from unified memory and accumulates across all `N` particles in registers (`esmc_gemm_*` and Metal `gemm_*_batch`).
- **Shared-Prefix Batched FlashDecoding**: Given `N` forked SMC particle sequences sharing Radix-Paged KV-Cache pages, shared K/V vectors are staged once into L1/NEON registers (4 particles concurrently via `vfmaq_f32`) or Metal `threadgroup float` SRAM tiles and reduced via Online Softmax.
- **Persistent Semantic Automaton**: Lexical scopes and tool-capability allowlists live in immutable refcounted nodes (`O(1)` fork, `g_live_nodes == 0` at teardown), compiling 64-bit vocab bitmasks with `0.0` adversarial violation rate.
- **Lyapunov Fast-Weight Contraction**: Tier-1 symbolic map guarantees exact recall; Tier-2 enforces `S_t = alpha * S_{t-1} * (I - beta * k_hat * k_hat^T) + beta * v * k_hat^T` with `alpha in (0, 1)`, `beta in (0, 2)`, `||k_hat||_2 = 1`.
- **PCEC Merkle-DAG Auditability**: Binds 6 execution leaves into a domain-separated SHA-256 Merkle root and constant-time verified HMAC-SHA256 `auth_tag`.

## Phase 5 Hardware Benchmarks (`Apple M3 Pro`, `arm64-apple`, 18.00 GB Unified Memory)

Measured directly by `./build/bench_runner benchmarks/latest.json` during `./scripts/verify.sh`:

| Metric | Value | Notes |
| --- | ---: | --- |
| `tvd_local_masking` | `0.738158` | Prior-biased local masking on trap Markov chain |
| `tvd_exact_smc_n16` | `0.108463` | Untwisted ExactSMC (`N=16`) |
| `tvd_twisted_smc_n16` | `0.011130` | Lookahead-Twisted SMC (`N=16`, `9.7x` lower TVD) |
| `tvd_exact_smc_n64` | `0.032484` | Untwisted ExactSMC (`N=64`) |
| `tvd_twisted_smc_n64` | `0.002617` | Lookahead-Twisted SMC (`N=64`, `12.4x` vs untwisted, `282x` vs local) |
| `tvd_exact_smc_n1024` | `0.008367` | Untwisted ExactSMC (`N=1024`) |
| `metal_q4_0_gemv_gbs` | `80.42 GB/s` | SRAM-tiled coalesced Metal (`4096x4096`) |
| `metal_q8_0_gemv_gbs` | `52.53 GB/s` | SRAM-tiled coalesced Metal (`4096x4096`) |
| `metal_q4_k_gemv_gbs` | `65.20 GB/s` | `uint4` coalesced Metal (`4096x4096`) |
| `metal_q6_k_gemv_gbs` | `74.32 GB/s` | `ushort` coalesced Metal (`4096x4096`) |
| `metal_gemm_16p_q4_k_effective_gbs` | `74.05 GB/s` | Batched 16-particle `Q4_K` Metal GEMM |
| `cpu_gemm_16p_q4_k_speedup_vs_seq` | `3.10x` | Batched 16-particle `Q4_K` CPU NEON vs 16x GEMV |
| `gemm_max_abs_err` | `9.92e-05` | CPU & Metal batched GEMM vs sequential GEMV |
| `flash_tiled_gflops` | `146.96 GFLOPS` | 4-particle register-tiled NEON GQA `8:2`, `hd=128`, `N=32`, `seq=512` |
| `flash_metal_gflops` | `40.79 GFLOPS` | Metal SRAM-tiled GQA `8:2`, `hd=128`, `N=32`, `seq=512` |
| `flash_decode_32p_speedup` | `3.04x` | Shared-prefix batched vs unshared reference |
| `flash_prefix_page_read_reduction_pct` | `93.85%` | `N=32`, 496 shared + 16 divergent tokens |
| `flash_max_abs_err` | `3.28e-07` | Online Softmax vs exact FP32 two-pass reference |
| `batched_model_16p_speedup_vs_seq` | `6.76x` | End-to-end mixed-quant `Q4_K_M` (`N=16`, GQA `4:1`, `rope=500k`) |
| `batched_model_max_abs_err` | `8.11e-06` | Batched vs sequential `Q4_K_M` decode logits |
| `semantic_o1_fork_ns` | `16.80 ns` | Persistent scope node fork |
| `semantic_128k_mask_p50_us` | `33.46 us` | 128k-vocab bitmask compile + apply |
| `semantic_adversarial_violation_rate` | `0.0` | Zero policy/type violations |
| `kv_resample_32_particles_us` | `1.22 us` | Pointer remap only (`0` bytes copied) |
| `pcec_verify_latency_us` | `5.30 us` | Constant-time SHA-256 Merkle + HMAC verify |
| `pcec_tamper_detection_rate` | `1.0` | `256/256` single-bit flips detected |
| `lyapunov_10k_steps_max_norm` | `11.712694` | Bounded across 10,000 updates |

Linux (`x86_64`) and sanitized (`ASan`/`UBSan`/`TSan`) builds compile cleanly with `core/metal/metal_fallback.cpp` and `core/metal/metal_flash_fallback.cpp`, falling back to multi-core CPU (`metal_available = false`).

## 3-Domain Semantic Evaluation Summary (`128` trials, `seed=42`)

Reproduce via `PYTHONPATH=runtime python3 -m exact_smc.cli --run-evals`:

| Domain | Greedy TVD / Trap Avoid | Local Mask TVD / Trap Avoid | ExactSMC `N=16` TVD / Trap Avoid | ExactSMC `N=64` TVD / Trap Avoid | Violations |
| --- | ---: | ---: | ---: | ---: | ---: |
| `json_schema` | `0.873` / `0.0%` | `0.568` / `30.5%` | `0.056` / `82.6%` | `0.009` / `86.3%` | `0` |
| `tool_dsl` | `0.865` / `0.0%` | `0.646` / `21.9%` | `0.029` / `83.6%` | `0.007` / `86.7%` | `0` |
| `typed_ast` | `0.887` / `0.0%` | `0.645` / `24.2%` | `0.038` / `84.9%` | `0.014` / `88.0%` | `0` |

## Reproduction & 8-Gate Verification

```bash
./scripts/verify.sh
```

Gates enforced on macOS (`arm64`) and Linux (`x86_64`):
- `G1`: Every source file under `core/` and `runtime/` is `<= 300` lines.
- `G2`: Zero forbidden marker tokens.
- `G3`: Clean release build under `-std=c++20 -Wall -Wextra -Werror -O3 -pthread`.
- `G4`: `ASan` + `UBSan` (`16/16` C++ suites, 0 leaks, 0 UB).
- `G5`: `TSan` (`16/16` C++ suites, 0 data races).
- `G6`: Release test suite (`16/16` C++ suites including Metal GPU parity).
- `G7`: Python `pytest` suite (`21/21` tests including Twisted SMC & 16-client server stress).
- `G8`: Live hardware benchmark emission (`benchmarks/latest.json`) with invariant assertions.

## CLI & OpenAI-Compatible Local Server

```bash
PYTHONPATH=runtime python3 -m exact_smc.cli --self-test
PYTHONPATH=runtime python3 -m exact_smc.cli --inspect-gguf /path/to/model.gguf
PYTHONPATH=runtime python3 -m exact_smc.cli --probe-local-gguf
PYTHONPATH=runtime python3 -m exact_smc.cli --run-evals
PYTHONPATH=runtime python3 -m exact_smc.cli --verify-cert cert.json
PYTHONPATH=runtime python3 -m exact_smc.cli --serve --host 127.0.0.1 --port 8080
```
