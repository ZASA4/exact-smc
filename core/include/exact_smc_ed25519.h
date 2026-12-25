#ifndef EXACT_SMC_ED25519_H
#define EXACT_SMC_ED25519_H

#include <stddef.h>
#include <stdint.h>

#include "exact_smc_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

esmc_status_t esmc_ed25519_keypair(
    const uint8_t seed[32],
    uint8_t out_pk[32],
    uint8_t out_sk[64]);

esmc_status_t esmc_ed25519_sign(
    const uint8_t* msg,
    size_t msg_len,
    const uint8_t sk[64],
    uint8_t out_sig[64]);

// Returns 1 if signature is strictly valid under RFC 8032 canonical rules, 0 otherwise.
int esmc_ed25519_verify(
    const uint8_t* msg,
    size_t msg_len,
    const uint8_t pk[32],
    const uint8_t sig[64]);

// Deterministic randomized linear combination batch verifier for K Ed25519 signatures.
// Returns 1 if all K signatures are valid, 0 otherwise (writing first invalid index if non-null).
int esmc_ed25519_verify_batch(
    const uint8_t* const* msgs,
    const size_t* msg_lens,
    const uint8_t* const* pks,
    const uint8_t* const* sigs,
    size_t count,
    size_t* out_first_invalid_idx);

/* Portable constant-time secret-key wipe loop with compiler memory barrier. */
void esmc_ed25519_zeroize(void* buf, size_t len);

#ifdef __cplusplus
}
#endif

#endif
