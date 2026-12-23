# exact-smc

[![CI](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml/badge.svg)](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ZASA4/exact-smc)](https://github.com/ZASA4/exact-smc/releases/tag/v1.0.0)

Zero-dependency C++20/POSIX/Apple-Silicon inference engine and Python 3.12 `ctypes` runtime unifying:
1. **Exact, Lookahead-Twisted & Lossless Speculative Sequential Monte Carlo (SMC)** with exact rejection-resampling and adaptive ESS control.
2. **`O(1)` Persistent Typed Semantic Automaton & Incremental EBNF/CFG Parser Compiler** (JSON, SQL-Select, MCP Tool-Calls, Typed Expressions) with SIMD bitmask logit enforcement.
3. **Zero-Copy GGUF v3 Reader, Native BPE/SentencePiece Tokenizer, 8-Format Quantization** (`F32`, `F16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), **Apple Metal GEMV / Fused QKV / Fused SwiGLU / `simdgroup_float8x8` Batched GEMM / Single-CommandBuffer Resident Layer Decode**.
4. **4-Particle Register-Tiled NEON & Split-K Metal GPU FlashDecoding** over a **`Q8_0`/`Q4_0` Quantized Radix-Paged KV-Cache with FP32 Attention Sinks**.
5. **Lyapunov-Stable Dual-Tier Fast-Weight Delta State**.
6. **FIPS 180-4 SHA-256 / RFC 2104 HMAC-SHA256 Merkle-DAG Proof-Carrying Execution Certificates (PCEC)** and OpenAI-compatible HTTP server with **SSE streaming receipts**.

Dependencies: C++20 STL + OS/Apple native APIs (`-pthread`, `<arm_neon.h>`, `-framework Metal -framework Foundation` on macOS release builds only). Python 3.12 stdlib + `pytest` only. Version strictly locked at `v1.0.0`.

## Phase 6 Hardware Benchmarks (`Apple M3 Pro`, `arm64-apple`, 18.00 GB Unified Memory)

Measured directly by `./build/bench_runner benchmarks/latest.json` during `./scripts/verify.sh`:

| Metric | Value | Notes |
| --- | ---: | --- |
| `tvd_local_masking` | `0.738158` | Prior-biased local masking on trap Markov chain |
| `tvd_exact_smc_n16` | `0.108463` | Untwisted ExactSMC (`N=16`) |
| `tvd_twisted_smc_n16` | `0.011130` | Lookahead-Twisted SMC (`N=16`) |
| `tvd_exact_smc_n64` | `0.032484` | Untwisted ExactSMC (`N=64`) |
| `tvd_twisted_smc_n64` | `0.002617` | Lookahead-Twisted SMC (`N=64`) |
| `tvd_exact_smc_n1024` | `0.008367` | Untwisted ExactSMC (`N=1024`) |
| `tvd_speculative_smc_n256` | `0.002689` | Lossless Speculative ExactSMC (`K=4`) |
| `speculative_tokens_per_step` | `3.798828` | Average accepted tokens per target forward pass |
| `metal_q4_0_gemv_gbs` | `45.91 GB/s` | 2-simdgroup direct coalesced Metal (bench runner) |
| `metal_q8_0_gemv_gbs` | `89.33 GB/s` | 2-simdgroup direct coalesced Metal (bench runner) |
| `metal_q4_k_gemv_gbs` | `43.07 GB/s` | 2-simdgroup `uint4` coalesced Metal (bench runner) |
| `metal_q6_k_gemv_gbs` | `65.51 GB/s` | 2-simdgroup `ushort` coalesced (`157.9 GB/s` warmed in `test_metal`) |
| `metal_fused_swiglu_gbs` | `70.36 GB/s` | Single-pass Fused SwiGLU (`silu(W_g*x) * (W_u*x)`) |
| `metal_roofline_bw_pct` | `59.55%` | % of `150 GB/s` M3 Pro peak (from bench runner burst) |
| `metal_gemm_16p_q4_k_effective_gbs` | `55.99 GB/s` | Baseline batched 16-particle `Q4_K` Metal GEMM |
| `metal_mma_16p_q4_k_effective_gbs` | `209.04 GB/s` | Apple `simdgroup_float8x8` hardware MMA (`N=16`) |
| `metal_resident_layer_speedup` | `8.25x` | Single-`MTLCommandBuffer` layer decode vs CPU |
| `cpu_gemm_16p_q4_k_speedup_vs_seq` | `3.28x` | Batched 16-particle `Q4_K` CPU NEON vs 16x GEMV |
| `gemm_max_abs_err` | `9.92e-05` | CPU & Metal MMA batched GEMM vs sequential GEMV |
| `flash_tiled_gflops` | `146.40 GFLOPS` | 4-particle register-tiled NEON GQA `8:2`, `N=32`, `seq=512` |
| `flash_metal_splitk_gflops` | `52.86 GFLOPS` | Split-K Metal online-softmax GQA `8:2`, `N=32`, `seq=512` |
| `flash_decode_32p_speedup` | `3.49x` | Shared-prefix batched vs unshared reference |
| `flash_prefix_page_read_reduction_pct` | `93.85%` | `N=32`, 496 shared + 16 divergent tokens |
| `flash_max_abs_err` | `3.28e-07` | Online Softmax vs exact FP32 two-pass reference |
| `batched_model_16p_speedup_vs_seq` | `8.25x` | Mixed-quant `Q4_K_M` (`N=16`, GQA `4:1`, `rope=500k`) |
| `batched_model_max_abs_err` | `8.11e-06` | Batched vs sequential `Q4_K_M` decode logits |
| `kv_q8_compression_ratio` | `3.61x` | `Q8_0` Radix-Paged KV with 4 FP32 Attention Sinks |
| `kv_q4_compression_ratio` | `6.49x` | `Q4_0` Radix-Paged KV with 4 FP32 Attention Sinks |
| `kv_q8_sink_cosine_sim` | `1.000000` | Cosine similarity under `+15.0` sink-logit spike |
| `kv_resample_32_particles_us` | `1.95 us` | Pointer remap only (`0` bytes copied) |
| `semantic_o1_fork_ns` | `25.59 ns` | Persistent scope node fork |
| `semantic_128k_mask_p50_us` | `54.79 us` | 128k-vocab bitmask compile + apply |
| `grammar_ebnf_128k_mask_p50_us` | `21.58 us` | EBNF SIMD bitmask application (`p50`) |
| `grammar_adversarial_violation_rate` | `0.0` | `0 / 2,000` adversarial rollouts (JSON/SQL/MCP/EXPR) |
| `diff_fuzz_cases_passed` | `5000` | Deterministic differential fuzzing (Release/ASan/TSan) |
| `pcec_verify_latency_us` | `5.57 us` | Constant-time SHA-256 Merkle + HMAC verify |
| `pcec_tamper_detection_rate` | `1.0` | `100%` single-bit flips detected |
| `lyapunov_10k_steps_max_norm` | `11.712694` | Bounded across 10,000 updates |

Linux (`x86_64`) and sanitized (`ASan`/`UBSan`/`TSan`) builds compile cleanly with portable CPU fallbacks (`metal_available = false`).

## Reproduction & 8-Gate Verification

```bash
./scripts/verify.sh
```

Gates enforced on macOS (`arm64`) and Linux (`x86_64`):
- `G1`: Every source file under `core/` and `runtime/` is `<= 300` lines.
- `G2`: Zero forbidden marker tokens.
- `G3`: Clean release build under `-std=c++20 -Wall -Wextra -Werror -O3 -pthread`.
- `G4`: `ASan` + `UBSan` (`21/21` C++ suites, 0 leaks, 0 UB).
- `G5`: `TSan` (`21/21` C++ suites, 0 data races).
- `G6`: Release test suite (`21/21` C++ suites including Metal GPU parity & `5,000`-case fuzz).
- `G7`: Python `pytest` suite (`25/25` tests including QuantKV, SpecSMC, EBNF, SSE PCEC).
- `G8`: Live hardware benchmark emission (`benchmarks/latest.json`) with invariant assertions.

## CLI & OpenAI-Compatible Local Server (with SSE Streaming PCEC)

```bash
PYTHONPATH=runtime python3 -m exact_smc.cli --self-test
PYTHONPATH=runtime python3 -m exact_smc.cli --inspect-gguf /path/to/model.gguf
PYTHONPATH=runtime python3 -m exact_smc.cli --run-evals
PYTHONPATH=runtime python3 -m exact_smc.cli --verify-cert cert.json
PYTHONPATH=runtime python3 -m exact_smc.cli --serve --host 127.0.0.1 --port 8080
```
