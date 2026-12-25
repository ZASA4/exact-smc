#include "exact_smc.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    esmc_hw_caps_t caps;
    memset(&caps, 0, sizeof(caps));
    if (esmc_query_hw_caps(&caps) != ESMC_OK) {
        fprintf(stderr, "FAIL: c11 esmc_query_hw_caps\n");
        return 1;
    }

    uint8_t digest[32];
    const uint8_t msg[3] = {'a', 'b', 'c'};
    if (esmc_sha256(msg, 3u, digest) != ESMC_OK) return 2;

    esmc_arena_t* arena = NULL;
    if (esmc_arena_create(1024u, &arena) != ESMC_OK) return 3;
    void* ptr = esmc_arena_alloc(arena, 64u, 64u);
    if (ptr == NULL || ((uintptr_t)ptr % 64u) != 0u) {
        esmc_arena_destroy(arena);
        return 4;
    }
    esmc_arena_destroy(arena);

    uint8_t seed[32];
    memset(seed, 0x42, sizeof(seed));
    uint8_t pk[32], sk[64], sig[64];
    if (esmc_ed25519_keypair(seed, pk, sk) != ESMC_OK) return 5;
    if (esmc_ed25519_sign(msg, 3u, sk, sig) != ESMC_OK) return 6;
    if (esmc_ed25519_verify(msg, 3u, pk, sig) != 1) return 7;
    esmc_ed25519_zeroize(sk, sizeof(sk));

    printf("[PASS] c11/umbrella_abi_verified (arch=%s, iq4_nl0=%d)\n",
           caps.arch_name, (int)esmc_kvalues_iq4nl[0]);
    return 0;
}
