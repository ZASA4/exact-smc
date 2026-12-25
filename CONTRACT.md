# exact-smc Engineering Contract (v1.0.0)

## Scope
`exact-smc` (`v1.0.0`) is a zero-dependency C++20/POSIX/Apple-Silicon inference engine with a pure C11 umbrella ABI (`core/include/exact_smc.h`), a standalone zero-Python native CLI (`build/exact-smc`), and a Python 3.12 `ctypes` runtime unifying:
- Exact, Lookahead-Twisted, Anytime Adaptive-N (`N=2..64`), Linear `K=4`, and Depth-6 Tree-Speculative SMC with Del Moral unbiased marginal-likelihood estimation and Reverse-BFS dead-end pruning.
- `O(1)` Persistent Typed Semantic Automaton, Incremental EBNF/CFG, UTF-8 Byte-Level Token-Trie LRU Cache (`128K` vocab), and JSON-Schema Draft-2020-12 + Incremental Interval/Linear Constraint Solver (`a*x + b*y <= c`).
- Multi-Shard GGUF v3 `mmap` Loader (`llama`, `qwen2`, `gemma2`, `deepseek2` MLA, `mixtral`, `deepseek_moe`), YaRN/Llama-3 RoPE, GPT-2 Byte-BPE, all **13** ggml quantization formats (`F32`, `F16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `TQ1_0`, `TQ2_0` incl. T-MAC NEON `vqtbl1q_s8` LUT & Metal), Top-K Sparse MoE, Sliding-Window Attention, and Sarathi Chunked Prefill.
- Apple Metal `uint4` 2-row GEMV, fused SwiGLU, `simdgroup_float8x8` 16p MMA GEMM, pre-staged FP16 `simdgroup_half8x8` FlashAttention-2 Split-K, and single-`MTLCommandBuffer` N-particle GPU-Resident SMC Graph (clean CPU fallback on Linux/ASan/TSan/`nil` device).
- Zero-Copy Radix-Paged KV (`Q8_0`/`Q4_0` + FP32 sinks), SHA-256 NVMe Cold-Page Swap (`F_NOCACHE`), Priority-Aware Continuous Batching Scheduler, 64B-aligned Zero-Malloc Decode Arena, Lyapunov-Stable Fast-Weight State, and lock-free Prometheus `/metrics`.
- RFC 8032 Radix-$2^{51}$ Ed25519 (4-bit Straus batch verification, 8/8 torsion-point defense, constant-time zeroization), FIPS SHA-256 6-leaf Merkle-DAG PCEC with `log2(N)` inclusion proofs, and bit-exact deterministic forensic replay.

## Verified Invariants (`Apple M3 Pro`, `arm64-apple`, 18.00 GB Unified Memory)
1. **SMC & Formal Proofs**: `tvd_local_masking=0.738158`, `tvd_twisted_smc_n64=0.002617`, `tvd_adaptive_smc=0.006618` (`94.92%` savings), `del_moral_z_rel_err=0.000000`, `bfs_dead_end_pruned_pct=100.0`, `tree_spec_depth6_tokens_per_step=4.337402 > 3.798828`, `schema_interval_adversarial_violation_rate=0.0`.
2. **Silicon & Quants (13 Formats)**: `metal_q6_k_gemv_gbs=128.82 GB/s`, `metal_q8_0_gemv_gbs=129.29 GB/s` (`86.19%` Roofline), `metal_mma_16p_q4_k_effective_gbs=228.81 GB/s`, `metal_gpu_graph_4layer_speedup=16.01x`, `flash_metal_fp16_mma_gflops=272.04 GFLOPS`, `flash_prefix_page_read_reduction_pct=93.85%`, `bitnet_tq1_0_compression_vs_fp32=18.96x`, `bitnet_tq2_0_metal_gbs=63.73 GB/s`, `moe_top2_of_8_weight_reduction_x=4.00x`, `hot_decode_heap_allocs=0`.
3. **KV, Swap, Scheduler & Semantic**: `kv_q8=3.61x`, `kv_q4=6.49x`, `mla=8.00x`, `kv_zero_copy_bytes_copied=0`, `kv_swap_corruption_detection_rate=1.0`, `scheduler_cross_request_prefix_reuse_pct=83.04%`, `semantic_128k_mask_p50_us=23.75 us`, `trie_ebnf_128k_mask_cached_us=0.23 us`, `lyapunov_bounded=true` (`max_norm=11.712694`).
4. **Cryptography & Replay**: `ed25519_sign_us=15.05 us`, `ed25519_verify_us=51.41 us`, `ed25519_batch16_per_sig_us=26.46 us`, `ed25519_torsion_rejection_rate=1.0`, `merkle_inclusion_verify_us=1.64 us`, `pcec_ed25519_tamper_detection_rate=1.0`, `deterministic_replay_bit_exact=true`.

## 8-Gate Verification (`./scripts/verify.sh`)
- `G1`: Micro-cell law `<= 300` lines (`max_lines=265`, `runtime/exact_smc/pcec.py`).
- `G2`: Zero forbidden marker tokens across `core/` and `runtime/`.
- `G3`: Clean Release build under `-std=c++20 -Wall -Wextra -Werror -Wshadow -Wformat=2 -Wnull-dereference -O3 -pthread` + pure C11 `test_c11_abi` + `build/exact-smc --self-test`.
- `G4`: `ASan` + `UBSan` (`test_suite_asan`, `39/39` suites, `0` leaks, `0` UB).
- `G5`: `TSan` (`test_suite_tsan`, `39/39` suites, `0` data races).
- `G6`: Release `test_suite` (`39/39`, `50,000/50,000` diff-fuzz) + `test_zero_malloc` (`0` hot heap allocs).
- `G7`: `pytest -W error -q runtime/tests` (`53/53` tests, `0` warnings; incl. CMake build & full-stack sign-off).
- `G8`: Live hardware telemetry emission & invariant checks (`benchmarks/latest.json`).

## Permanent Law
- Strictly locked at `v1.0.0`. Zero third-party runtime dependencies. Dual-OS CI (`macos-latest` arm64 + `ubuntu-latest` x86_64). Zero AI co-author trailers.
