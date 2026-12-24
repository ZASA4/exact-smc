# exact-smc

[![CI](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml/badge.svg)](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ZASA4/exact-smc)](https://github.com/ZASA4/exact-smc/releases/tag/v1.0.0)

Zero-dependency C++20/POSIX/Apple-Silicon inference engine and Python 3.12 `ctypes` runtime unifying:
1. **Exact, Lookahead-Twisted, Linear Speculative (`K=4`), and Branching Tree-Topology Speculative (`M<=32`) SMC** with exact rejection-resampling and adaptive ESS control.
2. **`O(1)` Persistent Typed Semantic Automaton, Incremental EBNF/CFG Parser Compiler, and UTF-8 Byte-Level Token-Trie Bitmask Cache** (strict RFC 3629 byte validation across 128K multilingual vocabs).
3. **Zero-Copy GGUF v3 Multi-Architecture Loader** (`llama`, `qwen2`, `gemma2`, `deepseek2` MLA), **Native BPE/SentencePiece Tokenizer, 8-Format Quantization** (`F32`, `F16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), **Apple Metal 4-simdgroup GEMV, `simdgroup_float8x8` Batched GEMM & Tensor-Core FlashAttention-2 Split-K, and Full 4-Layer Zero-Sync Single-CommandBuffer GPU Transformer Graph**.
4. **Continuous Batching Radix-Prefix Scheduler** with hard unified-memory preemption over a **`Q8_0`/`Q4_0` Radix-Paged KV-Cache with FP32 Attention Sinks**.
5. **Lyapunov-Stable Dual-Tier Fast-Weight Delta State**.
6. **Pure C++20 RFC 8032 Ed25519 + FIPS 180-4 SHA-256 / HMAC-SHA256 Merkle-DAG PCEC Certificates** and OpenAI-compatible HTTP server with public-key `/v1/verify` and SSE streaming receipts.

Dependencies: C++20 STL + OS/Apple native APIs (`-pthread`, `<arm_neon.h>`, `-framework Metal -framework Foundation` on macOS release builds only). Python 3.12 stdlib + `pytest` only. Version strictly locked at `v1.0.0`.

## Phase 7 Hardware Benchmarks (`Apple M3 Pro`, `arm64-apple`, 18.00 GB Unified Memory)

Measured directly by `./build/bench_runner benchmarks/latest.json` during `./scripts/verify.sh`:

| Metric | Value | Notes |
| --- | ---: | --- |
| `tvd_local_masking` | `0.738158` | Prior-biased local masking on trap Markov chain |
| `tvd_exact_smc_n16` | `0.108463` | Untwisted ExactSMC (`N=16`) |
| `tvd_twisted_smc_n64` | `0.002617` | Lookahead-Twisted SMC (`N=64`) |
| `tvd_speculative_smc_n256` | `0.002689` | Lossless linear Speculative ExactSMC (`K=4`) |
| `tvd_tree_spec_smc_n256` | `0.003021` | Exact multi-branch Tree-Speculative SMC (`M=31`, `d=3`) |
| `speculative_chain_tokens_per_step` | `3.798828` | Linear `K=4` accepted tokens/step |
| `tree_spec_tokens_per_step` | `2.689209` | Branching tree accepted tokens/step (vs `2.21` shifted linear) |
| `metal_q4_0_gemv_gbs` | `50.86 GB/s` | 4-simdgroup Metal (`119.8–157.0 GB/s` warmed in `test_metal`) |
| `metal_q8_0_gemv_gbs` | `79.48 GB/s` | 4-simdgroup Metal (`122.9–145.7 GB/s` warmed in `test_metal`) |
| `metal_q4_k_gemv_gbs` | `79.14 GB/s` | 4-simdgroup `uint4` Metal (`119.0–168.6 GB/s` warmed in `test_metal`) |
| `metal_q6_k_gemv_gbs` | `79.19 GB/s` | 4-simdgroup `float4`/`ushort` Metal (`135.1–171.9 GB/s` warmed in `test_metal`) |
| `metal_fused_swiglu_gbs` | `71.46 GB/s` | Single-pass Fused SwiGLU (`silu(W_g*x) * (W_u*x)`) |
| `metal_mma_16p_q4_k_effective_gbs` | `205.29 GB/s` | Apple `simdgroup_float8x8` hardware MMA (`N=16`) |
| `metal_gpu_graph_4layer_speedup` | `10.20x` | Full 4-layer zero-sync single-`MTLCommandBuffer` (`dim=512`) |
| `metal_gpu_graph_max_abs_err` | `8.64e-07` | End-to-end 4-layer logits & on-GPU `log_Z` parity |
| `flash_tiled_cpu_gflops` | `141.60 GFLOPS` | 4-particle register-tiled NEON GQA `8:2`, `N=32` |
| `flash_metal_mma_gflops` | `271.98 GFLOPS` | `simdgroup_float8x8` Tensor-Core FlashAttention-2 Split-K (`seq=2048`) |
| `flash_prefix_page_read_reduction_pct` | `93.85%` | `N=32`, shared prefix deduplication |
| `flash_max_abs_err` | `3.28e-07` | Online Softmax vs exact FP32 two-pass reference |
| `kv_q8_compression_ratio` | `3.61x` | `Q8_0` Radix-Paged KV with FP32 Attention Sinks |
| `kv_q4_compression_ratio` | `6.49x` | `Q4_0` Radix-Paged KV with FP32 Attention Sinks |
| `mla_latent_compression_ratio` | `8.00x` | DeepSeek-V2/V3 style MLA compressed KV latent cache |
| `kv_zero_copy_bytes_copied` | `0` | Pointer remap only on fork/resampling |
| `scheduler_cross_request_prefix_reuse_pct` | `83.04%` | 32 concurrent clients sharing system prompt |
| `scheduler_preempt_completion_rate` | `1.00` | `100%` completion under tight `max_kv_pages` preemption |
| `trie_ebnf_128k_mask_cached_us` | `0.28 us` | FNV-1a LRU aligned bitmask cache hit (`128K` vocab) |
| `trie_utf8_adversarial_violation_rate` | `0.0` | `0 / 2,000` multilingual Arabic/UTF-8 rollouts |
| `ed25519_sign_us` | `542.90 us` | Pure C++20 RFC 8032 Ed25519 signing |
| `ed25519_verify_us` | `1130.94 us` | Pure C++20 RFC 8032 Ed25519 public-key verification |
| `pcec_ed25519_tamper_detection_rate` | `1.0` | `100%` bit-flip, key-swap, mutation, & `S+L` malleability rejection |
| `diff_fuzz_cases_passed` | `10000` | Cross-layer adversarial fuzzing (Release/ASan/TSan) |
| `lyapunov_bounded` | `true` | Max norm `11.712694` across `10,000` updates |

Linux (`x86_64`) and sanitized (`ASan`/`UBSan`/`TSan`) builds compile cleanly with portable CPU fallbacks (`metal_available = false`).

## Reproduction & 8-Gate Verification

```bash
./scripts/verify.sh
```

Gates enforced on macOS (`arm64`) and Linux (`x86_64`):
- `G1`: Every source file under `core/` and `runtime/` is `<= 300` lines.
- `G2`: Zero forbidden marker tokens.
- `G3`: Clean release build under `-std=c++20 -Wall -Wextra -Werror -O3 -pthread`.
- `G4`: `ASan` + `UBSan` (`27/27` C++ suites, 0 leaks, 0 UB).
- `G5`: `TSan` (`27/27` C++ suites, 0 data races).
- `G6`: Release test suite (`27/27` C++ suites including Metal GPU parity & `10,000`-case fuzz).
- `G7`: Python `pytest` suite (`32/32` tests including Ed25519, TreeSpec, TrieMask, Scheduler, MultiArch).
- `G8`: Live hardware benchmark emission (`benchmarks/latest.json`) with Phase 7 invariant assertions.

## CLI & OpenAI-Compatible Local Server (with Ed25519 `/v1/verify` & SSE Receipts)

```bash
PYTHONPATH=runtime python3 -m exact_smc.cli --self-test
PYTHONPATH=runtime python3 -m exact_smc.cli --probe-local-gguf
PYTHONPATH=runtime python3 -m exact_smc.cli --inspect-gguf /path/to/model.gguf
PYTHONPATH=runtime python3 -m exact_smc.cli --run-evals
PYTHONPATH=runtime python3 -m exact_smc.cli --verify-cert cert.json
PYTHONPATH=runtime python3 -m exact_smc.cli --serve --host 127.0.0.1 --port 8080
```
