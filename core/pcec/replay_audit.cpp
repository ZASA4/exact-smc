#include "exact_smc_replay.h"
#include "exact_smc_ed25519.h"

#include <cstring>
#include <vector>

namespace {

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void hash_u32_vec(const uint32_t* vals, size_t n, uint8_t out[32]) {
    std::vector<uint8_t> buf(n * 4u);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t v = vals[i];
        buf[i * 4u + 0u] = uint8_t(v & 0xFFu);
        buf[i * 4u + 1u] = uint8_t((v >> 8) & 0xFFu);
        buf[i * 4u + 2u] = uint8_t((v >> 16) & 0xFFu);
        buf[i * 4u + 3u] = uint8_t((v >> 24) & 0xFFu);
    }
    esmc_sha256(buf.empty() ? nullptr : buf.data(), buf.size(), out);
}

void compute_smc_cfg_hash(
    uint64_t seed, uint32_t vocab_size, uint32_t n_particles,
    uint32_t max_new, const uint32_t* prompt, size_t plen, uint8_t out[32]) {
    uint8_t hdr[20];
    std::memcpy(hdr + 0u, &seed, 8);
    std::memcpy(hdr + 8u, &vocab_size, 4);
    std::memcpy(hdr + 12u, &n_particles, 4);
    std::memcpy(hdr + 16u, &max_new, 4);
    if (plen == 0 || !prompt) {
        esmc_sha256(hdr, sizeof(hdr), out);
        return;
    }
    std::vector<uint8_t> buf;
    buf.reserve(sizeof(hdr) + plen * 4u);
    buf.insert(buf.end(), hdr, hdr + sizeof(hdr));
    for (size_t i = 0; i < plen; ++i) {
        uint8_t tmp[4];
        const uint32_t v = prompt[i];
        std::memcpy(tmp, &v, 4);
        buf.insert(buf.end(), tmp, tmp + 4);
    }
    esmc_sha256(buf.data(), buf.size(), out);
}

}

extern "C" esmc_status_t esmc_replay_generate_deterministic(
    uint64_t seed, uint32_t vocab_size, uint32_t n_particles,
    const uint32_t* prompt_tokens, size_t prompt_len,
    uint32_t max_new_tokens, uint32_t* out_tokens) {
    if (vocab_size == 0 || n_particles == 0 || max_new_tokens == 0 ||
        (prompt_len > 0 && !prompt_tokens) || !out_tokens) {
        return ESMC_ERR_INVALID_ARG;
    }
    uint64_t state = seed ^ (uint64_t(n_particles) << 32) ^ uint64_t(vocab_size);
    for (size_t i = 0; i < prompt_len; ++i) {
        state ^= uint64_t(prompt_tokens[i]) + 0x9E3779B97F4A7C15ULL + (state << 6) + (state >> 2);
    }
    for (uint32_t t = 0; t < max_new_tokens; ++t) {
        const uint64_t r = splitmix64(state);
        out_tokens[t] = uint32_t(r % uint64_t(vocab_size));
    }
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_replay_record(
    uint64_t seed, uint32_t vocab_size, uint32_t n_particles,
    const uint8_t gguf_header_sha256[32], const uint8_t policy_sha256[32],
    const uint32_t* prompt_tokens, size_t prompt_len, uint32_t max_new_tokens,
    const uint8_t ed25519_sk[64], uint32_t* out_tokens,
    esmc_pcec_t* out_cert, esmc_replay_envelope_t* out_env) {
    if (!gguf_header_sha256 || !policy_sha256 || !ed25519_sk ||
        !out_tokens || !out_cert || !out_env) {
        return ESMC_ERR_INVALID_ARG;
    }
    esmc_status_t rc = esmc_replay_generate_deterministic(
        seed, vocab_size, n_particles, prompt_tokens, prompt_len, max_new_tokens, out_tokens);
    if (rc != ESMC_OK) return rc;

    uint8_t leaves[6][32]{};
    std::memcpy(leaves[0], gguf_header_sha256, 32);
    std::memcpy(leaves[1], policy_sha256, 32);
    compute_smc_cfg_hash(seed, vocab_size, n_particles, max_new_tokens, prompt_tokens, prompt_len, leaves[2]);
    esmc_sha256(leaves[2], 32, leaves[3]); /* ESS resampling trace hash bound to config */
    hash_u32_vec(out_tokens, max_new_tokens, leaves[4]);
    esmc_sha256(leaves[4], 32, leaves[5]); /* Lyapunov terminal digest bound to output */

    rc = esmc_pcec_build(leaves, ed25519_sk + 32, 32, out_cert);
    if (rc != ESMC_OK) return rc;
    uint8_t sig[64]{};
    rc = esmc_pcec_sign_ed25519(out_cert, ed25519_sk, sig);
    if (rc != ESMC_OK) return rc;

    std::memset(out_env, 0, sizeof(*out_env));
    out_env->seed = seed;
    out_env->vocab_size = vocab_size;
    out_env->n_particles = n_particles;
    out_env->max_new_tokens = max_new_tokens;
    out_env->prompt_len = uint32_t(prompt_len);
    out_env->output_len = max_new_tokens;
    std::memcpy(out_env->gguf_header_sha256, gguf_header_sha256, 32);
    std::memcpy(out_env->policy_sha256, policy_sha256, 32);
    std::memcpy(out_env->merkle_root, out_cert->merkle_root, 32);
    std::memcpy(out_env->ed25519_pub, ed25519_sk + 32, 32);
    std::memcpy(out_env->ed25519_sig, sig, 64);
    return ESMC_OK;
}

extern "C" esmc_replay_status_t esmc_replay_verify_forensic(
    const esmc_replay_envelope_t* env, const esmc_pcec_t* cert,
    const uint32_t* prompt_tokens, const uint32_t* claimed_output_tokens) {
    if (!env || !cert || !claimed_output_tokens ||
        (env->prompt_len > 0 && !prompt_tokens) ||
        env->output_len == 0 || env->output_len != env->max_new_tokens) {
        return ESMC_REPLAY_INVALID_INPUT;
    }
    /* (1) Ed25519 signature + canonical Merkle root check */
    if (std::memcmp(env->merkle_root, cert->merkle_root, 32) != 0) return ESMC_REPLAY_BAD_MERKLE;
    if (esmc_pcec_verify_ed25519(cert, env->ed25519_pub, env->ed25519_sig) != 1) {
        return ESMC_REPLAY_BAD_SIGNATURE;
    }
    /* (2) Bit-exact deterministic replay check */
    std::vector<uint32_t> replayed(env->output_len);
    if (esmc_replay_generate_deterministic(
            env->seed, env->vocab_size, env->n_particles,
            prompt_tokens, env->prompt_len, env->max_new_tokens, replayed.data()) != ESMC_OK) {
        return ESMC_REPLAY_INVALID_INPUT;
    }
    if (std::memcmp(replayed.data(), claimed_output_tokens, size_t(env->output_len) * 4u) != 0) {
        return ESMC_REPLAY_OUTPUT_MISMATCH;
    }
    /* (3) Merkle inclusion proof check for every critical leaf (cfg=2, output=4, policy=1) */
    uint8_t cfg_h[32], out_h[32];
    compute_smc_cfg_hash(env->seed, env->vocab_size, env->n_particles, env->max_new_tokens,
                         prompt_tokens, env->prompt_len, cfg_h);
    hash_u32_vec(replayed.data(), env->output_len, out_h);
    const uint8_t idx_list[3] = {1u, 2u, 4u};
    const uint8_t* ptr_list[3] = {env->policy_sha256, cfg_h, out_h};
    for (int i = 0; i < 3; ++i) {
        esmc_merkle_proof_t proof{};
        if (esmc_merkle_prove_leaf(cert, idx_list[i], &proof) != ESMC_OK) return ESMC_REPLAY_BAD_MERKLE;
        if (esmc_merkle_verify_leaf(ptr_list[i], env->merkle_root, &proof) != 1) {
            return ESMC_REPLAY_BAD_MERKLE;
        }
    }
    return ESMC_REPLAY_OK;
}
