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

#ifdef __cplusplus
}
#endif

#endif
