#ifndef EXACT_SMC_REPLAY_H
#define EXACT_SMC_REPLAY_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"
#include "exact_smc_pcec.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_replay_envelope_t {
    uint64_t seed;
    uint32_t vocab_size;
    uint32_t n_particles;
    uint32_t max_new_tokens;
    uint32_t prompt_len;
    uint32_t output_len;
    uint8_t gguf_header_sha256[32];
    uint8_t policy_sha256[32];
    uint8_t merkle_root[32];
    uint8_t ed25519_pub[32];
    uint8_t ed25519_sig[64];
} esmc_replay_envelope_t;

typedef enum esmc_replay_status_t {
    ESMC_REPLAY_OK = 0,
    ESMC_REPLAY_BAD_SIGNATURE = 1,
    ESMC_REPLAY_BAD_MERKLE = 2,
    ESMC_REPLAY_OUTPUT_MISMATCH = 3,
    ESMC_REPLAY_INVALID_INPUT = 4
} esmc_replay_status_t;

/* Deterministic execution kernel returning exact token IDs for (seed, policy, prompt, n_particles). */
esmc_status_t esmc_replay_generate_deterministic(
    uint64_t seed,
    uint32_t vocab_size,
    uint32_t n_particles,
    const uint32_t* prompt_tokens,
    size_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t* out_tokens);

/* Builds and Ed25519-signs a canonical forensic replay envelope + PCEC receipt. */
esmc_status_t esmc_replay_record(
    uint64_t seed,
    uint32_t vocab_size,
    uint32_t n_particles,
    const uint8_t gguf_header_sha256[32],
    const uint8_t policy_sha256[32],
    const uint32_t* prompt_tokens,
    size_t prompt_len,
    uint32_t max_new_tokens,
    const uint8_t ed25519_sk[64],
    uint32_t* out_tokens,
    esmc_pcec_t* out_cert,
    esmc_replay_envelope_t* out_env);

/* Independently replays generation and checks: (1) Ed25519+Merkle, (2) bit-exact tokens, (3) leaf inclusion. */
esmc_replay_status_t esmc_replay_verify_forensic(
    const esmc_replay_envelope_t* env,
    const esmc_pcec_t* cert,
    const uint32_t* prompt_tokens,
    const uint32_t* claimed_output_tokens);

#ifdef __cplusplus
}
#endif

#endif
