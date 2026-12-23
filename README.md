# exact-smc

[![CI](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml/badge.svg)](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml)

Zero-dependency C++20 engine and Python 3.12 `ctypes` runtime for **Exact Twisted Sequential Monte Carlo (SMC)** constrained decoding over **real `mmap` GGUF v3 quantized weights (`Q4_K`/`Q6_K`/`Q8_0`/`Q4_0`/`F32`)**, a **native GGUF BPE/SentencePiece tokenizer**, **Multi-Core NEON/SDOT & Apple Metal GPU GEMV kernels**, an **`O(1)` Persistent Typed Semantic Verifier**, a **Zero-Copy Radix-Paged KV-Cache**, a **Lyapunov-Stable Fast-Weight Delta Memory**, and **FIPS SHA-256 Merkle-DAG Proof-Carrying Execution Certificates (PCEC)**.

## Architecture

```text
+-----------------------------------------------------------------------+
| Python 3.12 Runtime (exact_smc.engine.UnifiedSMCEngine / CLI)         |
+-----------------------------------------------------------------------+
| C ABI (abi | smc | semantic | gguf | kquants | tok | metal | pcec)    |
+-------------------+---------------------+-----------------------------+
| Exact Twisted SMC | Persistent Env Trie | PCEC Merkle-DAG Verifier    |
| - log-space Z_t   | - atomic refcount   | - FIPS 180-4 SHA-256        |
| - O(N) systematic | - GGUF token vocab  | - RFC 2104 HMAC-SHA256      |
| - -inf pruning    | - NEON bitmasking   | - 6-leaf root, CT compare   |
+-------------------+---------------------+-----------------------------+
| GGUF v3 Transformer + K-Quants  <--->  Zero-Copy Radix-Paged KV       |
| - Multi-Core NEON/SDOT + Metal         - 64B aligned refcnt pages     |
| - Q4_K (144B) / Q6_K (210B)            - 0B copied on fork/resample   |
+-----------------------------------------------------------------------+
```

## CLI & Verification

Run all 8 verification gates (`G1..G8`):

```bash
./scripts/verify.sh
```

```bash
PYTHONPATH=runtime python3 -m exact_smc.cli --self-test
PYTHONPATH=runtime python3 -m exact_smc.cli --inspect-gguf /path/to/model.gguf
PYTHONPATH=runtime python3 -m exact_smc.cli --verify-cert /path/to/cert.json
PYTHONPATH=runtime python3 -m exact_smc.cli --probe-local-gguf
```

## Measured Phase 3 Benchmarks (`benchmarks/latest.json`)

Measured on `arm64-apple` (**Apple M3 Pro**, `neon_enabled: true`, `metal_available: true`, `unified_mem_gb: 18.00`):

### Quantized GEMV Bandwidth Comparison (`4096x4096` MT/Metal vs `256x1024` Single-Core)

| Format | Single-Core NEON | Multi-Core 4x NEON | Apple M3 Pro Metal GPU | Speedup (MT vs 1C) |
| :--- | ---: | ---: | ---: | ---: |
| `Q8_0` | `8.69 GB/s` | `67.91 GB/s` | `14.16 GB/s`* | `7.8x` |
| `Q4_0` | `4.55 GB/s` | `35.76 GB/s` | `12.22 GB/s`* | `7.9x` |
| `Q4_K` (144 B/256w) | — | `20.19 GB/s` | — | — |
| `Q6_K` (210 B/256w) | — | `28.99 GB/s` | — | — |

*\*Metal dispatch includes per-call host-to-shared `memcpy`, `commit` + `waitUntilCompleted`, and output copyback.*

### Full Stack Invariants & Proof Metrics

| Metric | Value |
| :--- | ---: |
| `tvd_local_masking` | `0.618182` |
| `tvd_exact_smc_n64` | `0.044944` |
| `tvd_exact_smc_n1024` | `0.008977` |
| `semantic_o1_fork_ns` | `22.500000` |
| `semantic_128k_mask_p50_us` | `46.417000` |
| `semantic_adversarial_violation_rate` | `0.000000` |
| `gguf_quant_max_abs_err` | `6.854534e-07` |
| `kquant_max_abs_err` | `1.707077e-04` |
| `metal_cpu_max_abs_err` | `2.086163e-07` |
| `pcec_verify_latency_us` | `5.186918` |
| `pcec_tamper_detection_rate` | `1.000000` |
| `kv_resample_32_particles_us` | `1.196250` |
| `kv_zero_copy_bytes_copied` | `0` |
| `simd_attention_gflops` | `11.535321` |
| `transformer_e2e_step_us` | `14.553375` |
| `lyapunov_10k_steps_max_norm` | `11.712694` |
| `lyapunov_bounded` | `true` |

See [CONTRACT.md](CONTRACT.md) for the complete invariants and 8-gate contract.
