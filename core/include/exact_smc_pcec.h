#ifndef EXACT_SMC_PCEC_H
#define EXACT_SMC_PCEC_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct esmc_pcec_t {
    uint8_t gguf_header_sha256[32];
    uint8_t semantic_policy_sha256[32];
    uint8_t smc_config_hash[32];
    uint8_t ess_resampling_trace_hash[32];
    uint8_t output_token_ids_hash[32];
    uint8_t lyapunov_state_hash[32];
    uint8_t merkle_root[32];
    uint8_t auth_tag[32];
} esmc_pcec_t;

esmc_status_t esmc_sha256(
    const uint8_t* data,
    size_t len,
    uint8_t out_digest[32]);

esmc_status_t esmc_hmac_sha256(
    const uint8_t* key,
    size_t key_len,
    const uint8_t* data,
    size_t data_len,
    uint8_t out_mac[32]);

esmc_status_t esmc_pcec_build(
    const uint8_t leaves[6][32],
    const uint8_t* hmac_key,
    size_t key_len,
    esmc_pcec_t* out_cert);

int esmc_pcec_verify(
    const esmc_pcec_t* cert,
    const uint8_t* hmac_key,
    size_t key_len);

esmc_status_t esmc_pcec_sign_ed25519(
    const esmc_pcec_t* cert,
    const uint8_t ed25519_sk[64],
    uint8_t out_sig[64]);

int esmc_pcec_verify_ed25519(
    const esmc_pcec_t* cert,
    const uint8_t ed25519_pk[32],
    const uint8_t sig[64]);

typedef struct esmc_merkle_proof_t {
    uint8_t leaf_index;
    uint8_t path_len;
    uint8_t sibling_is_left[4];
    uint8_t siblings[4][32];
} esmc_merkle_proof_t;

esmc_status_t esmc_merkle_prove_leaf(
    const esmc_pcec_t* cert,
    uint8_t leaf_index,
    esmc_merkle_proof_t* out_proof);

int esmc_merkle_verify_leaf(
    const uint8_t leaf_hash[32],
    const uint8_t merkle_root[32],
    const esmc_merkle_proof_t* proof);

#ifdef __cplusplus
}
#endif

#endif
