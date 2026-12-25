# Security Policy & Threat Model (`exact-smc` v1.0.0)

## Cryptographic Primitives (Zero External Dependencies)
- **Hash / MAC**: Pure C++20 FIPS 180-4 SHA-256 and RFC 4231 HMAC-SHA256 with domain-separated Merkle leaves (`0x00 || leaf`) and internal nodes (`0x01 || left || right`), plus depth-3 Merkle inclusion proofs (`esmc_merkle_prove_leaf` / `esmc_merkle_verify_leaf`).
- **Digital Signatures**: Pure C++20 Radix-$2^{51}$ RFC 8032 Ed25519 with SHA-512, canonical scalar encoding ($S < L$), canonical field encoding ($y < p$), **small-order Curve25519 torsion-point rejection** (all 8 low-order points rejected via $[8]P = \mathcal{O}$), and simultaneous 4-bit Straus batch verification (`esmc_ed25519_verify_batch`).
- **Secret Key Zeroization**: Ephemeral signing state (`h`, `r`, `r_wide`) and caller buffers are wiped via `esmc_ed25519_zeroize` using a `volatile uint8_t*` loop plus compiler memory barrier.
- **Constant-Time Equality**: Digest and signature comparisons use branch-free XOR accumulation (`ct_eq32`).

## Memory Safety & Input Validation
- **GGUF v3 Bounds Checking**: Every string length, array count, tensor dimension product, alignment offset, and file slice is overflow-checked against mapped size before pointer dereference.
- **Zero-Malloc Hot Decode**: 64-byte aligned bump-pointer arena (`esmc_arena_t`) enforces power-of-two alignment and integer-overflow bounds; verified with global `operator new` hook (`hot_decode_heap_allocs == 0`).
- **Sanitizers & Fuzzing**: All C++ core code runs cleanly under `ASan + UBSan` (0 leaks, 0 UB) and `TSan` (0 data races), including a 50,000-case deterministic adversarial differential fuzzer.

## Storage & NVMe Swap Integrity
- Cold KV pages evicted via `F_NOCACHE` NVMe swap carry per-page SHA-256 digests (`esmc_kv_swap_evict` / `esmc_kv_swap_restore`). Any 1-bit on-disk corruption returns `ESMC_ERR_CORRUPT` (`1.0` detection rate) and prevents silent state poisoning.

## HTTP Server Hardening (`runtime/exact_smc/server_security.py`)
- **Slowloris Defense**: `10s` per-connection socket timeout and bounded `request_queue_size = 64`.
- **Header & Body Limits**: Rejects `> 64` headers, `> 8 KiB` headers, or `> 1 MiB` request body with `413`.
- **Strict Media Type**: Rejects non-`application/json` POST bodies with `415`.
- **Path Traversal Guard**: Rejects `..`, `%2e%2e`, `\x00`, and `\` with `400`.
- **Optional Bearer Auth**: When `EXACT_SMC_API_KEY` is set, requires constant-time `hmac.compare_digest` match on `Authorization: Bearer <key>` (`401`).
- **Sanitized Errors**: Exceptions return generic JSON `{"error": "internal_error"}` with `X-Content-Type-Options: nosniff` and zero stacktrace leakage.

## Reporting Vulnerabilities
Do not open public issues with exploit payloads against production deployments. Provide a minimal reproducible test case targeting `v1.0.0` alongside sanitizer output (`ASan`/`UBSan`/`TSan`).
