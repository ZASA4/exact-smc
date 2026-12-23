# exact-smc

[![CI](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml/badge.svg)](https://github.com/ZASA4/exact-smc/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ZASA4/exact-smc)](https://github.com/ZASA4/exact-smc/releases/tag/v1.0.0)

Zero-dependency C++20/POSIX/Apple-Silicon inference engine and Python 3.12 `ctypes` runtime unifying:
1. **Exact Twisted Sequential Monte Carlo (SMC)** for unbiased constrained posterior sampling.
2. **`O(1)` Persistent Typed Semantic Automaton** with SIMD bitmask logit enforcement.
3. **Zero-Copy GGUF v3 Reader, Native BPE/SentencePiece Tokenizer, Multi-Core NEON/SDOT & Apple Metal GPU Backends** (`F32`, `F16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`).
4. **Shared-Prefix Batched FlashDecoding (Online Softmax)** over a **Zero-Copy Radix-Paged KV-Cache**.
5. **Lyapunov-Stable Dual-Tier Fast-Weight Delta State**.
6. **FIPS 180-4 SHA-256 / RFC 2104 HMAC-SHA256 Merkle-DAG Proof-Carrying Execution Certificates (PCEC)**.

Dependencies: C++20 STL + OS/Apple native APIs (`-pthread`, `<arm_neon.h>`, `-framework Metal -framework Foundation` on macOS release builds only). Python 3.12 stdlib + `pytest` only.

## Mathematical Core

- **Exact Twisted SMC**: Particle weights evolve as `log w_t = log w_{t-1} + log Z_t(x_{<t})`, where `Z_t = sum_{v in V_valid} P(v | x_{<t})`. Dead-end prefixes (`log Z_t = -inf`) receive zero weight without `NaN`/`Inf`. Deterministic systematic resampling triggers when `ESS < tau * N`.
- **Persistent Semantic Automaton**: Lexical scopes and tool-capability allowlists live in immutable refcounted nodes (`O(1)` fork, `g_live_nodes == 0` at teardown). Compiled 64-bit vocabulary bitmasks block unauthorized tools, undeclared symbols, and type mismatches bit-identically across NEON and scalar paths.
- **Shared-Prefix Batched FlashDecoding**: Given `N` forked SMC particle sequences sharing a common prefix of pages in the Radix-Paged KV-Cache, each shared K/V page is loaded once and reduced with numerically stable Online Softmax (`m_new = max(m, s)`, `l_new = l * exp(m - m_new) + exp(s - m_new)`) and Split-K threadpool parallelism.
- **Lyapunov Fast-Weight Contraction**: Tier-1 symbolic map guarantees exact recall; Tier-2 matrix enforces `S_t = alpha * S_{t-1} * (I - beta * k_hat * k_hat^T) + beta * v * k_hat^T` with `alpha in (0, 1)`, `beta in (0, 2)`, `||k_hat||_2 = 1`.
- **PCEC Merkle-DAG Auditability**: Binds 6 execution leaves (GGUF header, semantic policy, SMC config, ESS resampling trace, output token IDs, Lyapunov state norm) into a domain-separated SHA-256 Merkle root and constant-time verified HMAC-SHA256 `auth_tag`.

## Hardware Benchmarks (`Apple M3 Pro`, `arm64-apple`, 18.00 GB Unified Memory)

Measured directly by `./build/bench_runner benchmarks/latest.json` during `./scripts/verify.sh`:

| Metric | Value | Notes |
| --- | ---: | --- |
| `tvd_local_masking` | `0.618182` | Prior-biased local masking TVD |
| `tvd_exact_smc_n64` | `0.044944` | Exact Twisted SMC (`N=64`) |
| `tvd_exact_smc_n1024` | `0.008977` | Exact Twisted SMC (`N=1024`) |
| `semantic_o1_fork_ns` | `21.96 ns` | Persistent scope node fork |
| `semantic_128k_mask_p50_us` | `26.79 us` | 128k-vocab bitmask compile + apply |
| `semantic_adversarial_violation_rate` | `0.0` | Zero policy/type violations |
| `cpu_mt_q8_0_gemv_gbs` | `47.77 GB/s` | Multi-core NEON/SDOT (`4096x4096`) |
| `cpu_mt_q4_0_gemv_gbs` | `32.19 GB/s` | Multi-core NEON/SDOT (`4096x4096`) |
| `cpu_mt_q4_k_gemv_gbs` | `23.15 GB/s` | Multi-core NEON (`4096x4096`) |
| `cpu_mt_q6_k_gemv_gbs` | `27.80 GB/s` | Multi-core NEON (`4096x4096`) |
| `kquant_max_abs_err` | `3.91e-05` | Scalar vs NEON K-quant parity |
| `metal_q8_0_gemv_gbs` | `64.67 GB/s` | Persistent Metal shared arena (`4096x4096`) |
| `metal_q4_0_gemv_gbs` | `36.53 GB/s` | Persistent Metal shared arena (`4096x4096`) |
| `metal_q4_k_gemv_gbs` | `85.00 GB/s` | Persistent Metal shared arena (`4096x4096`) |
| `metal_q6_k_gemv_gbs` | `123.78 GB/s` | Persistent Metal shared arena (`4096x4096`) |
| `metal_cpu_max_abs_err` | `7.63e-05` | Metal GPU vs CPU across all 4 formats |
| `flash_prefix_page_read_reduction_pct` | `93.85%` | `N=32`, 496 shared + 16 divergent tokens |
| `flash_decode_32p_speedup` | `1.95x` | Shared-prefix batched vs unshared reference |
| `flash_max_abs_err` | `1.04e-07` | Online Softmax vs two-pass reference |
| `kv_resample_32_particles_us` | `1.02 us` | Pointer remap only (`0` bytes copied) |
| `pcec_verify_latency_us` | `5.66 us` | Constant-time SHA-256 Merkle + HMAC verify |
| `pcec_tamper_detection_rate` | `1.0` | `256/256` single-bit flips detected |
| `lyapunov_10k_steps_max_norm` | `11.712694` | Bounded across 10,000 updates |

Linux (`x86_64`) and sanitized (`ASan`/`UBSan`/`TSan`) builds compile cleanly with `core/metal/metal_fallback.cpp` and fall back to multi-core CPU (`metal_available = false`).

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
- `G4`: `ASan` + `UBSan` (`13/13` C++ suites, 0 leaks, 0 UB).
- `G5`: `TSan` (`13/13` C++ suites, 0 data races).
- `G6`: Release test suite (`13/13` C++ suites including Metal GPU parity).
- `G7`: Python `pytest` suite (`18/18` tests).
- `G8`: Live hardware benchmark emission (`benchmarks/latest.json`) with invariant assertions.

## CLI & OpenAI-Compatible Local Server

```bash
# Self-test, GGUF inspection, local model discovery, and 3-domain evals
PYTHONPATH=runtime python3 -m exact_smc.cli --self-test
PYTHONPATH=runtime python3 -m exact_smc.cli --inspect-gguf /path/to/model.gguf
PYTHONPATH=runtime python3 -m exact_smc.cli --probe-local-gguf
PYTHONPATH=runtime python3 -m exact_smc.cli --run-evals
PYTHONPATH=runtime python3 -m exact_smc.cli --verify-cert cert.json

# Start zero-dependency local HTTP server with live PCEC proof headers
PYTHONPATH=runtime python3 -m exact_smc.cli --serve --host 127.0.0.1 --port 8080
```

Example request and independent receipt verification:

```bash
curl -s http://127.0.0.1:8080/health

RESP=$(curl -s -D /tmp/esmc_hdrs.txt http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"exact-smc-v1","messages":[{"role":"user","content":"run search"}],"allowed_tools":["search","calc"],"n_particles":16}')

grep -i X-ExactSMC-Merkle-Root /tmp/esmc_hdrs.txt
echo "$RESP" | curl -s http://127.0.0.1:8080/v1/verify -H 'Content-Type: application/json' -d @-
```
