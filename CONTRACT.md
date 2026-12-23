# exact-smc Engineering Contract (v1.0.0)

## Scope
`exact-smc` is a zero-dependency C++20/POSIX/Apple-Silicon inference engine and Python 3.12 `ctypes` runtime unifying Exact, Lookahead-Twisted, and Lossless Speculative SMC, an `O(1)` Persistent Semantic Automaton + Incremental EBNF/CFG Parser Compiler, a zero-copy `mmap` GGUF v3 parser (`F32`/`F16`/`Q4_0`/`Q5_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`), a native BPE/SentencePiece tokenizer, register-lean Apple Metal GPU GEMV, Fused QKV/SwiGLU, `simdgroup_float8x8` Batched GEMM, Split-K GPU FlashDecoding, Single-CommandBuffer Metal-Resident Layer Decode, `Q8_0`/`Q4_0` Radix-Paged KV-Cache with FP32 Attention Sinks, a Lyapunov-stable dual-tier fast-weight state, and FIPS SHA-256 Merkle-DAG PCEC certificates (including SSE streaming receipts).

## Mathematical & Systems Invariants
1. **Unbiased Exact, Twisted & Speculative SMC**: Untwisted SMC updates `log w_t = log w_{t-1} + log Z_t`. Twisted SMC adds `log psi_t - log psi_{t-1}` with terminal un-twisting (`3.55e-15` FP64). Speculative ExactSMC accepts `x_j` with `min(1, p_j/q_j)` and draws residual `norm(max(0, p_r - q_r))` on rejection, preserving exact constrained posterior (`TVD < 0.015`, `>= 2.5` accepted/step, `0` `NaN`/`Inf`).
2. **Incremental EBNF/CFG & `O(1)` Forking**: Compiles declarative EBNF (literals, char classes, alternation, grouping, `*`/`+`/`?`, non-terminals, `@tool`/`@ident`) into immutable shared Earley columns with `esmc_env_t` scope checks and SIMD vocab bitmasks (`0.0` violations across `2,000` adversarial rollouts).
3. **Zero-Copy GGUF v3 & 8-Format Quantization**: `mmap` reader validates magic, version 3, alignment, bounds, and overflows across `F32`/`F16`/`Q4_0`/`Q5_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`. Differential fuzzing passes `5,000/5,000` cases under Release, ASan+UBSan, and TSan.
4. **Apple Metal Roofline, MMA & Resident Decode**: 2-simdgroup direct coalesced GEMV eliminates TG SRAM barriers; Fused QKV/SwiGLU read `x` once; `simdgroup_float8x8` Batched GEMM (`N=8..32`) uses hardware matrix units (`<= 5e-4` err); single `MTLCommandBuffer` resident decode eliminates intermediate CPU-GPU sync stalls. Sanitizers and Linux fall back cleanly to CPU (`metal_available = false`).
5. **Quantized Radix-Paged KV + Split-K FlashDecoding**: `Q8_0` (`>= 3.5x`) and `Q4_0` (`>= 6.0x`) pages pin the first `S_sink` tokens in lossless FP32 (`cos >= 0.999` Q8_0, `>= 0.99` Q4_0, `0` bytes copied on fork/resampling). Split-K Metal FlashDecoding partitions shared prefixes across parallel threadgroups (`>= 90%` page read reduction, `<= 2e-4` err).
6. **Lyapunov-Stable Fast-Weight State**: Contractive delta rule stays bounded over `>= 10,000` steps.
7. **PCEC Cryptographic Auditability & SSE Server**: FIPS 180-4 SHA-256 + HMAC-SHA256 Merkle-DAG (`100%` 1-bit tamper detection). `/v1/chat/completions` supports `"stream": true` emitting `text/event-stream` chunks and signed `event: pcec_receipt` frames.

## 8-Gate Verification (`./scripts/verify.sh`)
- `G1`: Every `*.h`, `*.hpp`, `*.cpp`, `*.mm`, `*.py` under `core/` and `runtime/` is `<= 300` lines.
- `G2`: Zero matches for forbidden marker tokens in `core/` and `runtime/`.
- `G3`: Clean release build under `-std=c++20 -Wall -Wextra -Werror -O3 -pthread` (Metal Obj-C++ on macOS release only).
- `G4`: `ASan` + `UBSan` (`test_suite_asan`, `21/21` suites, `0` leaks, `0` UB).
- `G5`: `TSan` (`test_suite_tsan`, `21/21` suites, `0` data races).
- `G6`: Release test suite (`build/test_suite`, `21/21` suites including Metal GPU parity & `5,000`-case fuzz).
- `G7`: Python `pytest` suite (`runtime/tests`, `25/25` tests including QuantKV, SpecSMC, EBNF, SSE PCEC).
- `G8`: Live hardware benchmark emission (`benchmarks/latest.json`) enforcing zero-copy, zero violations, bounded Lyapunov norm, `>= 90%` FlashDecoding reduction, GEMM/model parity, Twisted TVD, Speculative TVD/acceptance, QuantKV ratios, and `5,000` fuzz cases.

## Phase 6 Highlights (`Apple M3 Pro`, `arm64-apple`, 18.00 GB Unified Memory)
- **Apple `simdgroup_float8x8` Batched `Q4_K` GEMM (`N=16`)**: `209.04 GB/s` effective (`err=9.92e-05`).
- **Metal-Resident Single-CmdBuf Layer Decode**: `8.25x` speedup vs CPU (`err=3.6e-07`).
- **Metal GEMV & Fused SwiGLU**: `157.9 GB/s` warm `Q6_K`, `89.33 GB/s` `Q8_0` (`59.55%` roofline in cold-burst runner), `70.36 GB/s` Fused SwiGLU.
- **Split-K FlashDecoding (`N=32`, GQA `8:2`)**: `146.40 GFLOPS` CPU NEON, `52.86 GFLOPS` Metal Split-K, `93.85%` page reduction.
- **Quantized KV-Cache + FP32 Sinks**: `3.61x` (`Q8_0`, `cos=1.000000`), `6.49x` (`Q4_0`), `0` bytes copied.
- **Lossless Speculative ExactSMC (`K=4`)**: `TVD=0.002689`, `3.80` accepted tokens/step.
- **Incremental EBNF/CFG Engine**: `21.58 us` 128K mask (`p50`), `0.0` violations (`2,000/2,000` adversarial).
- **Differential Fuzzing**: `5,000/5,000` passed across Release, ASan+UBSan, and TSan.

## Discipline
- Version strictly locked at `v1.0.0`. C++20 STL + OS/Apple native APIs only; Python 3.12 stdlib + `pytest` only.
- Dual-OS parity across `macos-latest` (`arm64`) and `ubuntu-latest` (`x86_64`). Zero AI co-author trailers.
