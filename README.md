# exact-smc

[![CI](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml/badge.svg)](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-v1.0.0-blue)](https://github.com/ZASA4/exact-smc/releases/tag/v1.0.0)

Zero-dependency C++20/POSIX/Apple-Silicon inference engine with a pure C11 ABI (`core/include/exact_smc.h`), standalone zero-Python native binary (`build/exact-smc`), and zero-dependency Python 3.12 runtime unifying Exact/Twisted/Adaptive-N/Tree-Speculative SMC, formal JSON-Schema 2020-12 & interval/linear constraint verification, 13-format ggml quantization (incl. BitNet T-MAC `TQ1_0`/`TQ2_0` & `IQ4_XS`), Apple Metal GPU-resident decode, zero-copy Radix-Paged KV with SHA-256 NVMe swap, and RFC 8032 Ed25519 + Merkle-DAG PCEC forensic proofs.

**Documentation:** [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [API.md](docs/API.md) · [SECURITY.md](SECURITY.md) · [CONTRACT.md](CONTRACT.md)

**Version lock:** Strictly `v1.0.0`. Zero third-party runtime dependencies (C++20 STL + OS/Apple native APIs; Python 3.12 stdlib + `pytest` for tests).

---

## Live Hardware Telemetry (`benchmarks/latest.json` — `Apple M3 Pro`, `arm64-apple`, 18.00 GB)

| Subsystem | Metric | Value |
| --- | --- | ---: |
| **SMC & Proofs** | `tvd_local_masking` | `0.738158` |
| | `tvd_twisted_smc_n64` | `0.002617` |
| | `tvd_adaptive_smc` (`N=2..64`) | `0.006618` (`94.92%` savings) |
| | `del_moral_z_rel_err` (`M=1024, N=32`) | `0.000000` |
| | `speculative_chain_tokens_per_step` (`K=4`) | `3.798828` |
| | `tree_spec_depth6_tokens_per_step` (`M<=32`) | `4.337402` |
| | `tvd_tree_spec_smc_n256` | `0.003664` |
| | `bfs_dead_end_pruned_pct` | `100.0%` |
| **Metal Silicon** | `metal_q4_0_gemv_gbs` | `113.21 GB/s` |
| | `metal_q8_0_gemv_gbs` | `129.29 GB/s` |
| | `metal_q4_k_gemv_gbs` | `114.76 GB/s` |
| | `metal_q6_k_gemv_gbs` | `128.82 GB/s` |
| | `metal_fused_swiglu_gbs` | `85.77 GB/s` |
| | `metal_roofline_bw_pct` | `86.19%` |
| | `metal_mma_16p_q4_k_effective_gbs` | `228.81 GB/s` |
| | `metal_gpu_graph_4layer_speedup` | `16.01x` |
| | `metal_gpu_graph_16p_4layer_speedup` | `1.47x` |
| | `flash_tiled_cpu_gflops` | `129.78 GFLOPS` |
| | `flash_metal_fp16_mma_gflops` | `272.04 GFLOPS` |
| | `flash_prefix_page_read_reduction_pct` | `93.85%` |
| **Quants & MoE** | `quant_formats_verified` | `13` (`F32..TQ2_0, IQ4_XS`) |
| | `bitnet_tq1_0_compression_vs_fp32` | `18.96x` |
| | `bitnet_tq1_0_cpu_lut_gbs` / `metal_gbs` | `3.15` / `26.68 GB/s` |
| | `bitnet_tq2_0_cpu_lut_gbs` / `metal_gbs` | `2.76` / `63.73 GB/s` |
| | `moe_top2_of_8_weight_reduction_x` | `4.00x` |
| | `hot_decode_heap_allocs` | `0` |
| **KV & Scheduler** | `kv_q8_compression_ratio` / `kv_q4` / `mla` | `3.61x` / `6.49x` / `8.00x` |
| | `kv_zero_copy_bytes_copied` | `0` |
| | `kv_swap_verify_us` / `corruption_detection` | `19.62 us` / `1.0` |
| | `scheduler_cross_request_prefix_reuse_pct` | `83.04%` |
| **Semantic** | `semantic_128k_mask_p50_us` | `23.75 us` |
| | `trie_ebnf_128k_mask_cached_us` | `0.23 us` |
| | `schema_interval_adversarial_violation_rate` | `0.0` |
| **Crypto & Fuzz** | `ed25519_sign_us` / `verify_us` | `15.05` / `51.41 us` |
| | `ed25519_batch16_per_sig_us` | `26.46 us` |
| | `ed25519_torsion_rejection_rate` | `1.0` (`8/8`) |
| | `merkle_inclusion_verify_us` | `1.64 us` |
| | `pcec_ed25519_tamper_detection_rate` | `1.0` |
| | `deterministic_replay_bit_exact` | `true` |
| | `diff_fuzz_cases_passed` | `50000` (Release/ASan/TSan) |
| | `c11_abi_verified` / `pytest_warnings` | `true` / `0` |
| | `lyapunov_bounded` (`10k` steps max norm) | `true` (`11.712694`) |

---

## 6-Method x 5-Domain Comparative Eval (`benchmarks/eval_report.json`, 256 trials/domain)

| Domain | Method | TVD ↓ | Del Moral Z Err ↓ | Soundness ↑ | Trap Avoid ↑ | Compute Savings |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `json_schema` | Greedy | `0.8728` | `0.8326` | `1.0` | `0.000` | `0.0%` |
| | Local Masking | `0.6345` | `0.0060` | `1.0` | `0.238` | `0.0%` |
| | ExactSMC (N=64) | `0.0070` | `0.0015` | `1.0` | `0.866` | `0.0%` |
| | Twisted-SMC (N=64) | `0.0075` | `0.0000` | `1.0` | `0.870` | `0.0%` |
| | Adaptive-N SMC | `0.0313` | `0.0155` | `1.0` | `0.841` | `66.96%` |
| | Depth-6 Tree-Spec SMC | `0.0053` | `0.0188` | `1.0` | `0.869` | `50.0%` |
| `sql_select` | Greedy / Local | `0.8941` / `0.6519` | `0.8588` / `0.0268` | `1.0` | `0.000` / `0.242` | `0.0%` |
| | Twisted-SMC (N=64) | `0.0045` | `0.0000` | `1.0` | `0.895` | `0.0%` |
| | Adaptive-N / Tree-Spec | `0.0360` / `0.0083` | `0.0214` / `0.0139` | `1.0` | `0.861` / `0.886` | `66.93%` / `50.0%` |
| `tool_dsl` | Greedy / Local | `0.8651` / `0.5955` | `0.8177` / `0.0304` | `1.0` | `0.000` / `0.270` | `0.0%` |
| | Twisted-SMC (N=64) | `0.0058` | `0.0000` | `1.0` | `0.865` | `0.0%` |
| | Adaptive-N / Tree-Spec | `0.0272` / `0.0089` | `0.0021` / `0.0231` | `1.0` | `0.838` / `0.864` | `66.96%` / `50.0%` |
| `typed_ast` | Greedy / Local | `0.8868` / `0.6524` | `0.8549` / `0.0559` | `1.0` | `0.000` / `0.234` | `0.0%` |
| | Twisted-SMC (N=64) | `0.0065` | `0.0000` | `1.0` | `0.893` | `0.0%` |
| | Adaptive-N / Tree-Spec | `0.0620` / `0.0083` | `0.0064` / `0.0100` | `1.0` | `0.835` / `0.878` | `67.09%` / `50.0%` |
| `linear_interval` | Greedy / Local | `0.8872` / `0.6645` | `0.8535` / `0.0273` | `1.0` | `0.000` / `0.223` | `0.0%` |
| | Twisted-SMC (N=64) | `0.0035` | `0.0000` | `1.0` | `0.890` | `0.0%` |
| | Adaptive-N / Tree-Spec | `0.0406` / `0.0100` | `0.0158` / `0.0127` | `1.0` | `0.847` / `0.879` | `66.89%` / `50.0%` |

---

## One-Command Reproduction

```bash
# Full 8-gate verification (micro-cells, zero-slop, Release + -Wshadow/-Wformat=2/-Wnull-dereference,
# C11 ABI, zero-malloc, ASan+UBSan, TSan, 50k diff-fuzz, 53 pytest tests, live benchmarks)
./scripts/verify.sh

# CMake build
cmake -S . -B build_cmake && cmake --build build_cmake -j && ctest --test-dir build_cmake

# Standalone zero-Python native CLI
./build/exact-smc --version
./build/exact-smc --hw-caps
./build/exact-smc --self-test

# Python CLI & OpenAI-compatible HTTP server
PYTHONPATH=runtime python3 -m exact_smc.cli --run-evals
PYTHONPATH=runtime python3 -m exact_smc.cli --serve --host 127.0.0.1 --port 8080

# Pure C11 FFI
cc -std=c11 -Wall -Wextra -Werror -Icore/include core/tests/test_c11_abi.c -Lbuild -lexact_smc -o test_c11_abi

# Multi-stage non-root Docker image
docker build -t exact-smc:v1.0.0 . && docker run -p 8080:8080 exact-smc:v1.0.0
```
