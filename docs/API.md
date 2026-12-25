# exact-smc API, ABI, CLI & HTTP Reference (`v1.0.0`)

---

## 1. Pure C11 Umbrella ABI (`core/include/exact_smc.h`)

All public headers under `core/include/exact_smc*.h` compile strictly as pure C11 (`cc -std=c11 -Wall -Wextra -Werror`) and link against `libexact_smc.dylib` (macOS) or `libexact_smc.so` (Linux).

```c
#include "exact_smc.h"
```

| Subsystem | Header | Key Entry Points |
|---|---|---|
| Introspection & HW | `exact_smc_abi.h` | `esmc_abi_version`, `esmc_query_hw_caps`, `esmc_build_platform` |
| Decode Arena | `exact_smc_arena.h` | `esmc_arena_create`, `esmc_arena_alloc`, `esmc_arena_mark`, `esmc_arena_reset_to` |
| SMC Engine | `exact_smc_engine.h`, `exact_smc_twist.h`, `exact_smc_adaptive.h`, `exact_smc_formal_smc.h` | `esmc_log_softmax_valid`, `esmc_smc_create`, `esmc_twisted_smc_create`, `esmc_adaptive_create`, `esmc_bfs_min_steps_to_accept`, `esmc_residual_systematic_resample`, `esmc_formal_smc_run_graph` |
| Speculative SMC | `exact_smc_spec.h`, `exact_smc_tree_spec.h` | `esmc_speculative_smc_step`, `esmc_tree_build_adaptive_draft`, `esmc_tree_spec_smc_step` |
| Semantic & Schema | `exact_smc_semantic.h`, `exact_smc_grammar.h`, `exact_smc_trie_mask.h`, `exact_smc_constraints.h` | `esmc_sem_create`, `esmc_sem_fork`, `esmc_apply_bitmask_simd`, `esmc_token_trie_create`, `esmc_trie_mask_cache_get_or_compile`, `esmc_interval_digit_mask`, `esmc_schema_validate_pair` |
| KV, Swap & Scheduler | `exact_smc_kv.h`, `exact_smc_kv_quant.h`, `exact_smc_kv_swap.h`, `exact_smc_scheduler.h`, `exact_smc_flash.h` | `esmc_kv_pool_create`, `esmc_kv_fork_sequence`, `esmc_kv_apply_resampling`, `esmc_kv_quant_pool_create`, `esmc_kv_swap_evict`, `esmc_kv_swap_restore`, `esmc_scheduler_create`, `esmc_scheduler_attach_swap`, `esmc_flash_decode_gqa_batched` |
| GGUF & Quants (13) | `exact_smc_gguf.h`, `exact_smc_kquants.h`, `exact_smc_extra_quants.h`, `exact_smc_iq_quants.h`, `exact_smc_ternary.h`, `exact_smc_gguf_ext.h`, `exact_smc_tokenizer.h` | `esmc_gguf_open_mmap`, `esmc_gguf_sharded_open`, `esmc_rope_apply_scaled`, `esmc_gpt2_bytes_to_unicode`, `esmc_gemv_q4_k_mt`, `esmc_gemv_iq4_xs_mt`, `esmc_gemv_tq1_0_lut_mt`, `esmc_gemv_tq2_0_lut_mt` |
| Models & Metal | `exact_smc_arch.h`, `exact_smc_moe.h`, `exact_smc_prefill.h`, `exact_smc_metal.h`, `exact_smc_gpu_graph.h` | `esmc_arch_mla_compress_and_attend`, `esmc_moe_route_topk`, `esmc_moe_forward`, `esmc_sliding_window_attention`, `esmc_chunked_prefill_layer`, `esmc_gpu_graph_create`, `esmc_smc_graph_create` |
| Memory & Metrics | `exact_smc_memory.h`, `exact_smc_metrics.h` | `esmc_fast_state_create`, `esmc_fast_state_delta_update`, `esmc_metrics_record_ns`, `esmc_metrics_stage_percentiles` |
| PCEC, Ed25519 & Replay | `exact_smc_pcec.h`, `exact_smc_ed25519.h`, `exact_smc_replay.h` | `esmc_pcec_build`, `esmc_pcec_sign_ed25519`, `esmc_pcec_verify_ed25519`, `esmc_ed25519_verify_batch`, `esmc_ed25519_zeroize`, `esmc_merkle_prove_leaf`, `esmc_merkle_verify_leaf`, `esmc_replay_record`, `esmc_replay_verify_forensic` |

All fallible functions return `esmc_status_t` (`ESMC_OK == 0`, `ESMC_ERR_INVALID_ARG`, `ESMC_ERR_OUT_OF_MEMORY`, `ESMC_ERR_CAPACITY`, `ESMC_ERR_NOT_FOUND`, `ESMC_ERR_NUMERICAL`, `ESMC_ERR_CORRUPT`).

---

## 2. Native Zero-Python CLI (`./build/exact-smc`)

```bash
./build/exact-smc --version                  # prints "exact-smc v1.0.0"
./build/exact-smc --hw-caps                  # JSON hardware/NEON/Metal capabilities
./build/exact-smc --inspect-gguf <path>      # GGUF v3 header, KV count, tensor list
./build/exact-smc --verify-pcec <json_path>  # verifies HMAC/Ed25519 PCEC receipt JSON
./build/exact-smc --replay <envelope_json>   # bit-exact deterministic forensic replay
./build/exact-smc --self-test                # native core self-test
```

---

## 3. Python 3.12 Runtime CLI (`python3 -m exact_smc.cli`)

Installed console script: `exact-smc` (via `pyproject.toml`, zero runtime dependencies).

```bash
python3 -m exact_smc.cli --self-test
python3 -m exact_smc.cli --inspect-gguf model.gguf
python3 -m exact_smc.cli --probe-local-gguf
python3 -m exact_smc.cli --run-gguf model.gguf --prompt "ok" --max-tokens 8 --particles 16 --grammar json --cert-out receipt.json
python3 -m exact_smc.cli --verify-cert receipt.json
python3 -m exact_smc.cli --run-evals > benchmarks/eval_report.json
python3 -m exact_smc.cli --serve --host 127.0.0.1 --port 8080
```

---

## 4. Hardened OpenAI-Compatible HTTP Server

Security controls (`runtime/exact_smc/server_security.py`): `10s` socket timeout, request queue `64`, header/body size limits (`413`), strict `Content-Type: application/json` (`415`), path traversal rejection (`400`), optional `EXACT_SMC_API_KEY` Bearer authentication (`401`), `X-Content-Type-Options: nosniff`, sanitized JSON errors (no stack traces).

### `GET /health`
Returns server health, version (`1.0.0`), ABI version, and Metal availability.

### `GET /metrics`
Returns Prometheus exposition format (`text/plain; version=0.0.4; charset=utf-8`) backed by the lock-free atomic metrics ring buffer (`core/src/metrics_ring.cpp`).

### `POST /v1/completions`
Request JSON: `{ "model": "exact-smc-v1", "prompt": "...", "max_tokens": 8, "n_particles": 16, "seed": 42, "grammar": "json|sql|mcp|expr", "stream": false }`.

### `POST /v1/chat/completions`
Supports standard OpenAI `messages`, SSE streaming (`"stream": true`), and constrained generation via:
- **`response_format`**: `{"type": "json_schema", "json_schema": {"name": "...", "schema": {...}}}`
- **`tools`**: `[{"type": "function", "function": {"name": "calc", "parameters": {...}}}]`

Responses include:
- Header `X-ExactSMC-Merkle-Root: <64-hex>`
- Body fields `exact_smc` (`semantic_violations: 0`, `n_particles`, `ess_min`), `pcec_certificate`, and `ed25519_signature` / `ed25519_public_key`.

### `POST /v1/verify`
Verifies a single PCEC receipt (HMAC-SHA256 and/or Ed25519 signature + canonical Merkle root). Returns `{"valid": true|false}`.

### `POST /v1/verify-batch`
Batch-verifies `K` Ed25519 PCEC receipts via simultaneous 4-bit Straus multi-scalar multiplication (`esmc_ed25519_verify_batch`). Request: `{"receipts": [{"pcec_certificate": {...}, "ed25519_public_key": "<hex>", "ed25519_signature": "<hex>"}, ...]}`. Returns `{"valid": true|false, "count": K, "first_invalid_index": ...}`.
