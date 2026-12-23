# exact-smc

[![CI](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml/badge.svg)](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml)

Zero-dependency C++20 engine and Python 3.12 `ctypes` runtime for **Exact Twisted Sequential Monte Carlo (SMC)** constrained decoding over **real `mmap` GGUF v3 quantized weights**, an **`O(1)` Persistent Typed Semantic Verifier**, a **Zero-Copy Radix-Paged KV-Cache**, and a **Lyapunov-Stable Fast-Weight Delta Memory**.

## Architecture

```text
+-----------------------------------------------------------------------+
| Python 3.12 Runtime (exact_smc.engine.UnifiedSMCEngine / CLI)         |
+-----------------------------------------------------------------------+
| C ABI (exact_smc_abi.h | smc | semantic | gguf | transformer | mem)   |
+-------------------+---------------------+-----------------------------+
| Exact Twisted SMC | Persistent Env Trie | Lyapunov Fast-Weight State  |
| - log-space Z_t   | - atomic refcount   | - Tier-1 exact symbolic KV  |
| - O(N) systematic | - typed automaton   | - Tier-2 delta matrix S_t   |
| - -inf pruning    | - NEON bitmasking   | - bounded Frobenius norm    |
+-------------------+---------------------+-----------------------------+
| Quantized Llama/Qwen Transformer  <--->  Zero-Copy Radix-Paged KV     |
| - mmap GGUF v3 (F32/Q8_0/Q4_0)           - 64B aligned refcnt pages   |
| - RMSNorm / RoPE / GQA / SwiGLU          - 0B copied on fork/resample |
+-----------------------------------------------------------------------+
```

## Mathematical Formulations

1. **Exact Twisted SMC** (eliminates local logit-masking bias):
   $$\log w_t^{(i)} = \log w_{t-1}^{(i)} + \log Z_t(x_{<t}^{(i)}), \qquad Z_t(x_{<t}) = \sum_{v \in V_{\text{valid}}} P(v \mid x_{<t}), \qquad \text{ESS} = \frac{1}{\sum_{i=1}^N (\tilde{w}_t^{(i)})^2}$$
   When $\text{ESS} < \tau N$, deterministic $O(N)$ systematic resampling selects ancestors $a[0..N-1]$ and resets weights to uniform.

2. **Persistent Semantic Automaton**: Immutable atomic-refcounted lexical scopes (`O(1)` fork) compile 64-bit vocabulary bitmasks applied via ARM64 NEON `vbslq_f32` (or branchless scalar fallback), rejecting undeclared symbols, type mismatches, and unauthorized tools before sampling.

3. **Zero-Copy Radix-Paged KV-Cache**: Particle forks and resamplings update page-table pointers and atomic reference counts only (`0` payload bytes copied). Copy-on-Write split occurs solely on mutation of a shared partial tail page.

4. **Lyapunov-Stable Fast-Weight Delta State**:
   $$S_t = \alpha S_{t-1}\left(I - \beta \hat{k}_t \hat{k}_t^\top\right) + \beta v_t \hat{k}_t^\top, \qquad \alpha \in (0, 1),\; \beta \in (0, 2),\; \|\hat{k}_t\|_2 = 1$$
   Contraction $\|I - \beta \hat{k}_t \hat{k}_t^\top\|_2 \le 1$ guarantees bounded Frobenius norm over arbitrarily long horizons without null-space freeze.

## CLI & Verification

Run all 8 verification gates (`G1..G8`):

```bash
./scripts/verify.sh
```

Inspect a local GGUF v3 binary or run the native self-test:

```bash
PYTHONPATH=runtime python3 -m exact_smc.cli --self-test
PYTHONPATH=runtime python3 -m exact_smc.cli --inspect-gguf /path/to/model.gguf
```

## Measured Benchmarks (`benchmarks/latest.json`)

Measured on `arm64-apple` (`neon_enabled: true`, `unified_mem_gb: 18.00`):

| Metric | Value |
| :--- | ---: |
| `tvd_local_masking` | `0.618182` |
| `tvd_exact_smc_n64` | `0.044944` |
| `tvd_exact_smc_n1024` | `0.008977` |
| `semantic_o1_fork_ns` | `27.354150` |
| `semantic_128k_mask_p50_us` | `46.458000` |
| `semantic_adversarial_violation_rate` | `0.000000` |
| `gguf_q8_0_gemv_gbs` | `8.293535` |
| `gguf_q4_0_gemv_gbs` | `4.378120` |
| `gguf_quant_max_abs_err` | `6.854534e-07` |
| `kv_resample_32_particles_us` | `1.500083` |
| `kv_zero_copy_bytes_copied` | `0` |
| `simd_attention_gflops` | `11.301805` |
| `transformer_e2e_step_us` | `14.717438` |
| `lyapunov_10k_steps_max_norm` | `11.712694` |
| `lyapunov_bounded` | `true` |

See [CONTRACT.md](CONTRACT.md) for the complete invariants and 8-gate contract.
