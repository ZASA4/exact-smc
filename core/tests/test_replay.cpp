#include "exact_smc_replay.h"
#include "exact_smc_ed25519.h"

#include <cstdio>
#include <cstring>
#include <vector>

int test_replay() {
    uint8_t seed_bytes[32];
    for (int i = 0; i < 32; ++i) seed_bytes[i] = uint8_t(i * 5 + 3);
    uint8_t pk[32], sk[64];
    if (esmc_ed25519_keypair(seed_bytes, pk, sk) != ESMC_OK) return 1;

    uint8_t gguf_h[32], pol_h[32];
    std::memset(gguf_h, 0x11, 32);
    std::memset(pol_h, 0x22, 32);
    const uint32_t prompt[6] = {1, 42, 7, 13, 99, 256};
    uint32_t out_toks[16]{};
    esmc_pcec_t cert{};
    esmc_replay_envelope_t env{};

    if (esmc_replay_record(0x123456789ABCDEF0ULL, 1024u, 32u, gguf_h, pol_h,
                           prompt, 6u, 16u, sk, out_toks, &cert, &env) != ESMC_OK) return 2;

    if (esmc_replay_verify_forensic(&env, &cert, prompt, out_toks) != ESMC_REPLAY_OK) return 3;

    // Tamper 1: altered seed must fail.
    esmc_replay_envelope_t bad_seed = env;
    bad_seed.seed ^= 1ULL;
    if (esmc_replay_verify_forensic(&bad_seed, &cert, prompt, out_toks) == ESMC_REPLAY_OK) return 4;

    // Tamper 2: altered prompt token must fail.
    uint32_t bad_prompt[6];
    std::memcpy(bad_prompt, prompt, sizeof(prompt));
    bad_prompt[3] ^= 1u;
    if (esmc_replay_verify_forensic(&env, &cert, bad_prompt, out_toks) == ESMC_REPLAY_OK) return 5;

    // Tamper 3: altered output token must fail.
    uint32_t bad_out[16];
    std::memcpy(bad_out, out_toks, sizeof(out_toks));
    bad_out[7] = (bad_out[7] + 1u) % 1024u;
    if (esmc_replay_verify_forensic(&env, &cert, prompt, bad_out) == ESMC_REPLAY_OK) return 6;

    // Tamper 4: altered Ed25519 signature must fail.
    esmc_replay_envelope_t bad_sig = env;
    bad_sig.ed25519_sig[10] ^= 0x80u;
    if (esmc_replay_verify_forensic(&bad_sig, &cert, prompt, out_toks) != ESMC_REPLAY_BAD_SIGNATURE) return 7;

    std::printf("  ForensicReplay(16 tok, Ed25519+Merkle3): bit-exact=PASS tamper_detect=4/4\n");
    return 0;
}
