# exact-smc

[![CI](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml/badge.svg)](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ZASA4/exact-smc)](https://github.com/ZASA4/exact-smc/releases/tag/v1.0.0)

Zero-dependency C++20/POSIX/Apple-Silicon inference engine and Python 3.12 `ctypes` runtime unifying:
1. **Exact, Lookahead-Twisted, Anytime Adaptive-N (`N=2..64`), Linear Speculative (`K=4`), and Depth-6 Adaptive Tree-Topology Speculative (`M<=32`) SMC** with exact rejection-resampling and online Welford variance control.
2. **`O(1)` Persistent Typed Semantic Automaton, Incremental EBNF/CFG Parser Compiler, and UTF-8 Byte-Level Token-Trie Bitmask Cache** (strict RFC 3629 byte validation across 128K multilingual vocabs).
3. **Zero-Copy GGUF v3 Multi-Architecture Loader** (`llama`, `qwen2`, `gemma2`, `deepseek2` MLA), **10-Format Quantization** (`F32`, `F16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, plus 1.58-bit BitNet `TQ1_0`/`TQ2_0` multiplication-free NEON `vqtbl1q` LUT & Metal), **Sarathi-style Chunked Prefill**, **Apple Metal 128-bit `uint4` 2-row GEMV, `simdgroup_float8x8` Batched GEMM, double-buffered FP16 `simdgroup_half8x8` FlashAttention-2 Split-K, and 4-Layer Zero-Sync Single-CommandBuffer GPU Transformer Graph**.
4. **Continuous Batching Radix-Prefix Scheduler** over a **`Q8_0`/`Q4_0` Radix-Paged KV-Cache with FP32 Attention Sinks** and **SHA-256 Verified NVMe Cold-Page KV Swap (`F_NOCACHE=1`, async prefetch)**.
5. **Lyapunov-Stable Fast-Weight Delta State** and **Lock-Free Atomic Latency Ring Buffer + Prometheus `GET /metrics`**.
6. **128-bit Radix-$2^{51}$ RFC 8032 Ed25519 (with Batch-16 Verification) + FIPS 180-4 SHA-256 Merkle-DAG PCEC Proofs** and unified `--run-gguf` CLI execution.

Dependencies: C++20 STL + OS/Apple native APIs (`-pthread`, `<arm_neon.h>`, `-framework Metal -framework Foundation` on macOS release builds only). Python 3.12 stdlib + `pytest` only. Version strictly locked at `v1.0.0`.

## Phase 8 Hardware Benchmarks (`Apple M3 Pro`, `arm64-apple`, 18.00 GB Unified Memory)

Measured directly by `./build/bench_runner benchmarks/latest.json` during `./scripts/verify.sh`:

| Metric | Value | Notes |
| --- | ---: | --- |
| `tvd_local_masking` | `0.738158` | Prior-biased local masking on trap Markov chain |
| `tvd_exact_smc_n16` | `0.108463` | Untwisted ExactSMC (`N=16`) |
| `tvd_twisted_smc_n64` | `0.002617` | Lookahead-Twisted SMC (`N=64`) |
| `tvd_adaptive_smc` | `0.006618` | Anytime Adaptive-N ExactSMC (`N=2..64`, `0` violations) |
| `adaptive_smc_compute_savings_pct` | `94.92%` | Particle-step compute savings vs fixed `N=64` |
| `speculative_chain_tokens_per_step` | `3.798828` | Linear `K=4` accepted tokens/step |
| `tree_spec_depth6_tokens_per_step` | `4.337402` | Depth-6 adaptive multi-branch tree (strictly beats linear `K=4`) |
| `tvd_tree_spec_smc_n256` | `0.003664` | Exact sequential multi-child rejection sampling |
| `metal_q4_0_gemv_gbs` | `119.54 GB/s` | 128-bit `uint4` coalesced 2-row GEMV (up from `34.4 GB/s`) |
| `metal_q8_0_gemv_gbs` | `120.85 GB/s` | 128-bit `uint4` coalesced 2-row GEMV (up from `78.8 GB/s`) |
| `metal_q4_k_gemv_gbs` | `119.38 GB/s` | Coalesced `uint4` 1-row/simdgroup GEMV (up from `86.8 GB/s`) |
| `metal_q6_k_gemv_gbs` | `129.74 GB/s` | 2-row/simdgroup `Q6_K` GEMV (`86.49%` Roofline) |
| `metal_roofline_bw_pct` | `86.49%` | Peak sustained vs M3 Pro `150 GB/s` unified memory |
| `bitnet_tq1_0_compression_vs_fp32` | `18.96x` | Exact ggml `TQ1_0` (`54 B` / `256` trits = `1.69 bpw`) |
| `bitnet_tq1_0_cpu_lut_gbs` | `2.25 GB/s` | Multiplication-free ARM64 NEON `vqtbl1q` LUT |
| `bitnet_tq2_0_cpu_lut_gbs` | `4.24 GB/s` | Multiplication-free ARM64 NEON `vqtbl1q` LUT |
| `bitnet_tq2_0_metal_gbs` | `34.15 GB/s` | Metal `TQ2_0` GPU compute kernel |
| `metal_mma_16p_q4_k_effective_gbs` | `162.79 GB/s` | Apple `simdgroup_float8x8` hardware MMA (`N=16`) |
| `metal_gpu_graph_4layer_speedup` | `9.17x` | Full 4-layer zero-sync single-`MTLCommandBuffer` |
| `flash_tiled_cpu_gflops` | `148.78 GFLOPS` | 4-particle register-tiled NEON GQA `8:2`, `N=32` |
| `flash_metal_fp16_mma_gflops` | `238.53 GFLOPS` | Double-buffered FP16 `simdgroup_half8x8` (`329.6 GF/s` in `test_flash_decode` `2k`) |
| `flash_prefix_page_read_reduction_pct` | `93.85%` | `N=32`, shared prefix deduplication |
| `chunked_prefill_max_abs_err` | `0.00e+00` | Sarathi-style `cs=64` vs naive sequential (`+ N=8` decode) |
| `kv_swap_verify_us` | `19.34 us` | NVMe `F_NOCACHE` cold-page restore + FIPS SHA-256 verify |
| `kv_swap_corruption_detection_rate` | `1.00` | `100%` 1-bit disk corruption caught (`ESMC_ERR_CORRUPT`) |
| `kv_q8_compression_ratio` | `3.61x` | `Q8_0` Radix-Paged KV with FP32 Attention Sinks |
| `kv_q4_compression_ratio` | `6.49x` | `Q4_0` Radix-Paged KV with FP32 Attention Sinks |
| `mla_latent_compression_ratio` | `8.00x` | DeepSeek-V2/V3 style MLA compressed KV latent cache |
| `kv_zero_copy_bytes_copied` | `0` | Pointer remap only on fork/resampling |
| `scheduler_cross_request_prefix_reuse_pct` | `83.04%` | 32 concurrent clients sharing system prompt |
| `trie_ebnf_128k_mask_cached_us` | `0.19 us` | FNV-1a LRU aligned bitmask cache hit (`128K` vocab) |
| `trie_utf8_adversarial_violation_rate` | `0.0` | `0 / 2,000` multilingual Arabic/UTF-8 rollouts |
| `ed25519_sign_us` | `15.26 us` | Radix-$2^{51}$ + 4-bit basepoint table (35.4x vs Phase 7) |
| `ed25519_verify_us` | `50.24 us` | Radix-$2^{51}$ + Straus/Shamir (22.9x vs Phase 7) |
| `ed25519_batch16_per_sig_us` | `75.58 us` | Randomized linear-combination batch verifier (`16/16` victim detection) |
| `pcec_ed25519_tamper_detection_rate` | `1.00` | `100%` bit-flip, key-swap, mutation, & `S+L` malleability rejection |
| `diff_fuzz_cases_passed` | `20000` | Cross-layer adversarial fuzzing (Release/ASan/TSan) |
| `pytest_warnings` | `0` | Enforced by `python3 -m pytest -W error -q runtime/tests` |
| `lyapunov_bounded` | `true` | Max norm `11.712694` across `10,000` updates |

Linux (`x86_64`) and sanitized (`ASan`/`UBSan`/`TSan`) builds compile cleanly with portable CPU fallbacks (`metal_available = false`).

## Reproduction & 8-Gate Verification

```bash
./scripts/verify.sh
```

Gates enforced on macOS (`arm64`) and Linux (`x86_64`):
- `G1`: Every source file under `core/` and `runtime/` is `<= 300` lines (`max_lines=287`).
- `G2`: Zero forbidden marker tokens.
- `G3`: Clean release build under `-std=c++20 -Wall -Wextra -Werror -O3 -pthread`.
- `G4`: `ASan` + `UBSan` (`32/32` C++ suites, 0 leaks, 0 UB).
- `G5`: `TSan` (`32/32` C++ suites, 0 data races).
- `G6`: Release test suite (`32/32` C++ suites including `20,000`-case fuzz).
- `G7`: Python `pytest -W error -q runtime/tests` (`41/41` tests, `0` warnings).
- `G8`: Live hardware benchmark emission (`benchmarks/latest.json`) with Phase 8 invariant assertions.

## CLI & OpenAI-Compatible Local Server (with Ed25519 `/v1/verify` & Prometheus `/metrics`)

```bash
PYTHONPATH=runtime python3 -m exact_smc.cli --self-test
PYTHONPATH=runtime python3 -m exact_smc.cli --probe-local-gguf
PYTHONPATH=runtime python3 -m exact_smc.cli --inspect-gguf /path/to/model.gguf
PYTHONPATH=runtime python3 -m exact_smc.cli --run-gguf /path/to/model.gguf --prompt "hello" --max-tokens 8 --particles 16 --grammar json --cert-out receipt.json
PYTHONPATH=runtime python3 -m exact_smc.cli --verify-cert receipt.json
PYTHONPATH=runtime python3 -m exact_smc.cli --run-evals
PYTHONPATH=runtime python3 -m exact_smc.cli --serve --host 127.0.0.1 --port 8080
```
