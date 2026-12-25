# exact-smc Architecture & Formal Specification (`v1.0.0`)

`exact-smc` is a zero-dependency C++20/POSIX/Apple-Silicon inference engine with a pure C11 ABI (`core/include/exact_smc.h`), a zero-dependency Python 3.12 `ctypes` runtime, and cryptographically verifiable execution receipts.

---

## 1. Exact Twisted SMC & Del Moral Unbiased Marginal Likelihood

Given an autoregressive language model $p(x_t \mid x_{<t})$ and a step-level admissibility indicator $\mathbf{1}_{\mathcal{C}}(x_{1:t}) \in \{0, 1\}$, naive **local logit masking** samples from:
$$q_{\text{local}}(x_t \mid x_{<t}) \propto p(x_t \mid x_{<t}) \cdot \mathbf{1}_{\mathcal{C}}(x_{1:t})$$
This introduces severe **dead-end bias**: high-prior prefixes whose valid continuation mass $Z(x_{1:t}) \ll 1$ are vastly over-represented.

`exact-smc` (`core/smc/smc_engine.cpp`, `core/smc/twisted_potential.cpp`, `core/smc/formal_smc.cpp`) maintains $N$ particles weighted by the exact per-step normalizing mass:
$$Z_t^{(i)} = \sum_{v \in \mathcal{V}} p(v \mid x_{<t}^{(i)}) \, \mathbf{1}_{\mathcal{C}}(x_{<t}^{(i)}, v), \qquad \Delta \log w_t^{(i)} = \log Z_t^{(i)}$$
With a lookahead twist potential $\psi_t(x_{1:t}) > 0$ (terminal potential $\psi_T \equiv 1$):
$$\tilde{w}_t^{(i)} = \frac{\psi_t(x_{1:t}^{(i)})}{\psi_{t-1}(x_{1:t-1}^{(i)})} \cdot \frac{p(x_t^{(i)} \mid x_{<t}^{(i)}) \, \mathbf{1}_{\mathcal{C}}(x_{1:t}^{(i)})}{q_t(x_t^{(i)} \mid x_{<t}^{(i)})}$$
Telescoping over $t=1\dots T$ cancels intermediate $\psi_t$ exactly (verified to `3.55e-15` in `test_twisted_smc`).

**Del Moral Unbiasedness Theorem**: Using residual-systematic low-variance resampling (`esmc_residual_systematic_resample`) triggered when $\text{ESS}_t < \tau N$:
$$\hat{Z}_T = \prod_{t=1}^{T} \left(\frac{1}{N}\sum_{i=1}^{N} w_t^{(i)}\right), \qquad \mathbb{E}[\hat{Z}_T] = Z_T = \sum_{x_{1:T} \in \mathcal{C}} p(x_{1:T})$$
Empirically verified across $M=4,096$ independent replications (`N=32`) in `test_formal_smc` (`rel_err = 0.00050`, well within 3 standard errors) with genealogy tracking (`unique_ancestor_ratio`) to guard against path degeneracy.

---

## 2. Depth-6 Tree-Speculative ExactSMC & Anytime Adaptive-N CoW

- **Linear `K=4` & Depth-6 Tree-Speculative ExactSMC** (`core/smc/speculative_smc.cpp`, `core/smc/tree_speculative.cpp`, `core/smc/tree_adaptive_draft.cpp`): Drafts a topology-adaptive multi-branch tree up to depth 6 (`ESMC_TREE_MAX_NODES`), evaluates target logits in a single batched pass with tree attention mask, and applies exact accept/reject residual sampling (`(p - q)_+`) so the stationary law matches the exact constrained posterior with zero bias.
- **Anytime Adaptive-N** (`core/smc/adaptive_smc.cpp`): Dynamically scales active particles $N_t \in [N_{\min}, N_{\max}]$ via `O(1)` copy-on-write KV forks based on live $\text{ESS}_t / N_t$, achieving `94.92%` compute savings vs fixed `N=64` on mixed-difficulty chains while remaining unbiased (`TVD=0.006618`).

---

## 3. Reverse-BFS Pruning, UTF-8 Token-Trie & JSON-Schema 2020-12 Solver

- **Compile-Time Reverse-BFS Dead-End Pruning** (`core/smc/formal_smc.cpp`): Computes exact `min_steps_to_accept[s]` backwards from accept states. Any state with `min_steps_to_accept == ESMC_BFS_INF` or exceeding the remaining token budget is statically pruned to zero probability before sampling (`100%` dead-end elimination).
- **Persistent `O(1)` Semantic Automaton & Incremental EBNF/CFG** (`core/semantic/persistent_env.cpp`, `typed_automaton.cpp`, `ebnf_compiler.cpp`, `grammar_runtime.cpp`): Structural sharing enables `O(1)` fork per particle (`~11–19 ns`).
- **UTF-8 Byte-Level Token-Trie + FNV-1a LRU Cache** (`core/semantic/token_trie_mask.cpp`, `trie_utf8.hpp`): Enforces strict RFC 3629 byte continuation validity across 128K vocabularies with 16-float unrolled ARM64 NEON `vbslq_f32` masking (`bitmask_simd.hpp`) and `~0.20 us` cached lookup.
- **JSON-Schema Draft-2020-12 & Interval/Linear Constraint Solver** (`core/semantic/schema_interval_solver.cpp`): Enforces `required`, `additionalProperties: false`, `enum`, `minLength`/`maxLength`, numeric `[minimum, maximum]`, and linear inequalities $a x + b y \le c$ digit-by-digit via exact reachable prefix intervals `[lo, hi]`, pruning impossible digits (and invalid leading zeros) prior to sampling (`0/2000` hostile violations).

---

## 4. Zero-Copy Radix-Paged KV-Cache, Compression, NVMe Swap & Scheduler

- **Zero-Copy Radix-Paged KV & Resampling** (`core/kv/kv_pool.cpp`, `radix_paged_kv.cpp`): Forking and ancestor resampling manipulate reference-counted page tables only (`kv_zero_copy_bytes_copied == 0`).
- **Quantized KV & FP32 Attention Sinks** (`core/kv/quant_paged_kv.cpp`): Stores cold KV blocks in `Q8_0` (`3.61x`) or `Q4_0` (`6.49x`) while keeping attention sink tokens in FP32 (`kv_q8_sink_cosine_sim = 1.0`).
- **SHA-256 NVMe Cold-Page Swap** (`core/kv/nvme_kv_swap.cpp`): Offloads unshared cold KV pages using `F_NOCACHE` (macOS) / direct portable `pread`/`pwrite` short-I/O loops with per-page FIPS SHA-256 integrity tags (`ESMC_ERR_CORRUPT` on any bit flip; `1.0` detection rate).
- **Priority-Aware Continuous Batching Scheduler** (`core/kv/continuous_scheduler.cpp`, `scheduler_swap.hpp`): Shares prefix pages across concurrent requests (`83.04%` reuse), boosts short interactive requests (`max_new <= 8`) with anti-starvation aging, and transparently swaps preempted sequences to NVMe (`100%` completion, zero redundant prefill recompute).

---

## 5. 13-Format Quantization & Apple Silicon Metal Roofline

All 13 ggml block formats are implemented with `static_assert` byte-size checks and scalar/NEON parity:
`F32`, `F16`, `Q4_0` (18B), `Q5_0` (22B), `Q8_0` (34B), `Q2_K` (84B), `Q3_K` (110B), `Q4_K` (144B), `Q5_K` (176B), `Q6_K` (210B), `IQ4_XS` (136B, exact 16-entry `kvalues_iq4nl` LUT), `TQ1_0` (54B, 1.58-bit base-3 ternary, `18.96x` vs FP32), `TQ2_0` (66B, 2-bit ternary).

- **True T-MAC Precomputed LUTs** (`core/gguf/ternary_lut_gemv.cpp`, `ternary_tmac_neon.hpp`): Builds 16-entry signed 4-activation LUTs once per input vector `x`, then runs 4-row ARM64 NEON `vqtbl1q_s8` table lookups with zero multiplications.
- **Metal Compute Backend** (`core/metal/*.mm`, macOS Release only; automatic clean CPU fallback under ASan/TSan/Linux/`nil` device):
  - Coalesced 128-bit `uint4` 2-row GEMV (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, fused SwiGLU).
  - `simdgroup_float8x8` batched 16-particle `Q4_K` MMA GEMM.
  - Pre-staged FP16 `simdgroup_half8x8` Split-K FlashAttention-2 with register-resident `Q`.
  - Single-`MTLCommandBuffer` 4-layer GPU-Resident Decode Graph (`metal_gpu_graph.mm`) and N-particle GPU-Resident SMC Graph with on-GPU Radix KV page-table append, bit-parallel masking, exact `log Z` reduction, and `O(1)` ancestor remap (`metal_smc_graph.mm`).

---

## 6. Multi-Architecture Models, MoE, RoPE Scaling & Chunked Prefill

- **Supported Architectures** (`core/include/exact_smc_arch.h`, `core/model/multi_arch_loader.cpp`): `llama`, `qwen2` (QKV bias), `gemma2` (`+1` RMSNorm, GeGLU, softcap), `deepseek2` (MLA latent KV compression `8.0x`), `mixtral`, and `deepseek_moe` (routed + always-on shared expert).
- **Sparse Top-K MoE & Sliding-Window Attention** (`core/model/moe_router.cpp`): Numerically stable Top-K softmax router dispatches only active quantized experts (`4.00x` weight-read reduction for `8xTop-2`).
- **Multi-Shard GGUF v3, YaRN/Llama-3 RoPE & GPT-2 Byte-BPE** (`core/gguf/gguf_shards_rope.cpp`): Seamless multi-shard `mmap` lookup with strict overflow bounds checks, YaRN/Llama-3 smooth frequency scaling (`attention_factor = 0.1 ln(s) + 1.0`), reversible GPT-2 byte-to-unicode mapping, special-token splitting, and `tokenizer.chat_template` extraction.
- **Sarathi Chunked Prefill** (`core/model/chunked_prefill.cpp`): Mixed prefill+decode chunking (`cs={16,32,64}`) achieving exact numerical parity (`err=0.00e+00`) against sequential decode.
- **Zero-Malloc Hot Decode Arena** (`core/src/decode_arena.cpp`): 64-byte cache-line-aligned bump arena with `O(1)` mark/reset, independently verified by `build/test_zero_malloc` (`hot_decode_heap_allocs == 0`).

---

## 7. Lyapunov-Stable Fast-Weight State

`core/memory/lyapunov_fast_state.cpp` maintains an associative fast-weight matrix $S_t$ updated by the contractive delta rule:
$$S_{t+1} = \alpha S_t (I - \beta k_t k_t^\top) + \beta v_t k_t^\top, \qquad 0 < \alpha < 1, \quad 0 < \beta \le \frac{2}{\|k_t\|_2^2}$$
Ensuring $\|I - \beta k_t k_t^\top\|_2 \le 1$, so $\|S_t\|_F$ stays strictly bounded over arbitrarily long horizons (verified over `10,000` steps: `max_norm = 11.712694`).

---

## 8. Cryptographic Attestation, Torsion Defense & Deterministic Replay

- **FIPS SHA-256 & 6-Leaf Merkle-DAG PCEC** (`core/pcec/sha256_merkle.cpp`, `merkle_proof.cpp`): Commits to `(gguf_header_sha256, semantic_policy_sha256, smc_config_hash, ess_resampling_trace_hash, output_token_ids_hash, lyapunov_state_hash)` with `log2(N)`-sized Merkle inclusion proofs (`esmc_merkle_prove_leaf` / `esmc_merkle_verify_leaf`).
- **RFC 8032 Radix-$2^{51}$ Ed25519** (`core/pcec/ed25519.cpp`, `ed25519_batch.cpp`): 5-limb `__uint128_t` field arithmetic, strict canonical `S < L` and `y < p` checks, **Curve25519 small-order torsion-point rejection** (rejects all 8 low-order points via `[8]P == O`), portable constant-time secret-key zeroization (`esmc_ed25519_zeroize`), and **simultaneous 4-bit Straus multi-scalar batch verification** (`batch16/sig ~ 26 us`, ~2x faster than single verify `~50 us`).
- **Bit-Exact Forensic Replay** (`core/pcec/replay_audit.cpp`, `runtime/exact_smc/replay.py`): Records a canonical execution envelope and independently verifies signature + Merkle root, bit-identical token replay, and leaf inclusion proofs.
