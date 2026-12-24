#include "exact_smc_pcec.h"
#include "exact_smc_ed25519.h"

#include <cstring>

namespace {

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

inline uint32_t load_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

inline void store_be32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}

struct Sha256Ctx {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t buf[64];
    size_t buflen;

    void init() {
        state[0] = 0x6a09e667u;
        state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u;
        state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu;
        state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu;
        state[7] = 0x5be0cd19u;
        bitlen = 0;
        buflen = 0;
    }

    void compress(const uint8_t block[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) w[i] = load_be32(block + i * 4);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* data, size_t len) {
        if (!data || len == 0) return;
        for (size_t i = 0; i < len; ++i) {
            buf[buflen++] = data[i];
            if (buflen == 64) {
                compress(buf);
                bitlen += 512u;
                buflen = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        bitlen += static_cast<uint64_t>(buflen) * 8u;
        buf[buflen++] = 0x80u;
        if (buflen > 56u) {
            while (buflen < 64u) buf[buflen++] = 0x00u;
            compress(buf);
            buflen = 0;
        }
        while (buflen < 56u) buf[buflen++] = 0x00u;
        store_be32(buf + 56, static_cast<uint32_t>(bitlen >> 32));
        store_be32(buf + 60, static_cast<uint32_t>(bitlen & 0xFFFFFFFFu));
        compress(buf);
        for (int i = 0; i < 8; ++i) store_be32(out + i * 4, state[i]);
    }
};

int ct_equal32(const uint8_t a[32], const uint8_t b[32]) {
    volatile uint8_t diff = 0;
    for (int i = 0; i < 32; ++i) {
        diff = static_cast<uint8_t>(diff | static_cast<uint8_t>(a[i] ^ b[i]));
    }
    return diff == 0 ? 1 : 0;
}

void hash_leaf(const uint8_t leaf[32], uint8_t out[32]) {
    uint8_t msg[33];
    msg[0] = 0x00u;
    std::memcpy(msg + 1, leaf, 32);
    esmc_sha256(msg, sizeof(msg), out);
}

void hash_node(const uint8_t left[32], const uint8_t right[32], uint8_t out[32]) {
    uint8_t msg[65];
    msg[0] = 0x01u;
    std::memcpy(msg + 1, left, 32);
    std::memcpy(msg + 33, right, 32);
    esmc_sha256(msg, sizeof(msg), out);
}

void compute_merkle_root(const uint8_t leaves[6][32], uint8_t out_root[32]) {
    uint8_t l[6][32];
    for (int i = 0; i < 6; ++i) hash_leaf(leaves[i], l[i]);
    uint8_t n01[32], n23[32], n45[32];
    hash_node(l[0], l[1], n01);
    hash_node(l[2], l[3], n23);
    hash_node(l[4], l[5], n45);
    uint8_t m0[32], m1[32];
    hash_node(n01, n23, m0);
    hash_node(n45, n45, m1);
    hash_node(m0, m1, out_root);
}

}

extern "C" esmc_status_t esmc_sha256(
    const uint8_t* data, size_t len, uint8_t out_digest[32]) {
    if (!out_digest || (len > 0 && !data)) return ESMC_ERR_INVALID_ARG;
    Sha256Ctx ctx;
    ctx.init();
    ctx.update(data, len);
    ctx.finish(out_digest);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_hmac_sha256(
    const uint8_t* key,
    size_t key_len,
    const uint8_t* data,
    size_t data_len,
    uint8_t out_mac[32]) {
    if (!out_mac || (key_len > 0 && !key) || (data_len > 0 && !data)) {
        return ESMC_ERR_INVALID_ARG;
    }
    uint8_t kblock[64]{};
    if (key_len > 64u) {
        esmc_sha256(key, key_len, kblock);
    } else if (key_len > 0) {
        std::memcpy(kblock, key, key_len);
    }
    uint8_t ipad[64], opad[64];
    for (int i = 0; i < 64; ++i) {
        ipad[i] = static_cast<uint8_t>(kblock[i] ^ 0x36u);
        opad[i] = static_cast<uint8_t>(kblock[i] ^ 0x5Cu);
    }
    uint8_t inner[32];
    Sha256Ctx ctx;
    ctx.init();
    ctx.update(ipad, 64);
    ctx.update(data, data_len);
    ctx.finish(inner);

    ctx.init();
    ctx.update(opad, 64);
    ctx.update(inner, 32);
    ctx.finish(out_mac);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_pcec_build(
    const uint8_t leaves[6][32],
    const uint8_t* hmac_key,
    size_t key_len,
    esmc_pcec_t* out_cert) {
    if (!leaves || !out_cert || (key_len > 0 && !hmac_key)) {
        return ESMC_ERR_INVALID_ARG;
    }
    std::memcpy(out_cert->gguf_header_sha256, leaves[0], 32);
    std::memcpy(out_cert->semantic_policy_sha256, leaves[1], 32);
    std::memcpy(out_cert->smc_config_hash, leaves[2], 32);
    std::memcpy(out_cert->ess_resampling_trace_hash, leaves[3], 32);
    std::memcpy(out_cert->output_token_ids_hash, leaves[4], 32);
    std::memcpy(out_cert->lyapunov_state_hash, leaves[5], 32);
    compute_merkle_root(leaves, out_cert->merkle_root);
    return esmc_hmac_sha256(hmac_key, key_len, out_cert->merkle_root, 32, out_cert->auth_tag);
}

extern "C" int esmc_pcec_verify(
    const esmc_pcec_t* cert,
    const uint8_t* hmac_key,
    size_t key_len) {
    if (!cert || (key_len > 0 && !hmac_key)) return 0;
    uint8_t leaves[6][32];
    std::memcpy(leaves[0], cert->gguf_header_sha256, 32);
    std::memcpy(leaves[1], cert->semantic_policy_sha256, 32);
    std::memcpy(leaves[2], cert->smc_config_hash, 32);
    std::memcpy(leaves[3], cert->ess_resampling_trace_hash, 32);
    std::memcpy(leaves[4], cert->output_token_ids_hash, 32);
    std::memcpy(leaves[5], cert->lyapunov_state_hash, 32);
    uint8_t root[32], tag[32];
    compute_merkle_root(leaves, root);
    if (!ct_equal32(root, cert->merkle_root)) return 0;
    if (esmc_hmac_sha256(hmac_key, key_len, root, 32, tag) != ESMC_OK) return 0;
    return ct_equal32(tag, cert->auth_tag);
}

extern "C" esmc_status_t esmc_pcec_sign_ed25519(
    const esmc_pcec_t* cert, const uint8_t ed25519_sk[64], uint8_t out_sig[64]) {
    if (!cert || !ed25519_sk || !out_sig) return ESMC_ERR_INVALID_ARG;
    uint8_t leaves[6][32];
    std::memcpy(leaves[0], cert->gguf_header_sha256, 32);
    std::memcpy(leaves[1], cert->semantic_policy_sha256, 32);
    std::memcpy(leaves[2], cert->smc_config_hash, 32);
    std::memcpy(leaves[3], cert->ess_resampling_trace_hash, 32);
    std::memcpy(leaves[4], cert->output_token_ids_hash, 32);
    std::memcpy(leaves[5], cert->lyapunov_state_hash, 32);
    uint8_t root[32];
    compute_merkle_root(leaves, root);
    if (!ct_equal32(root, cert->merkle_root)) return ESMC_ERR_NUMERICAL;
    return esmc_ed25519_sign(root, 32, ed25519_sk, out_sig);
}

extern "C" int esmc_pcec_verify_ed25519(
    const esmc_pcec_t* cert, const uint8_t ed25519_pk[32], const uint8_t sig[64]) {
    if (!cert || !ed25519_pk || !sig) return 0;
    uint8_t leaves[6][32];
    std::memcpy(leaves[0], cert->gguf_header_sha256, 32);
    std::memcpy(leaves[1], cert->semantic_policy_sha256, 32);
    std::memcpy(leaves[2], cert->smc_config_hash, 32);
    std::memcpy(leaves[3], cert->ess_resampling_trace_hash, 32);
    std::memcpy(leaves[4], cert->output_token_ids_hash, 32);
    std::memcpy(leaves[5], cert->lyapunov_state_hash, 32);
    uint8_t root[32];
    compute_merkle_root(leaves, root);
    if (!ct_equal32(root, cert->merkle_root)) return 0;
    return esmc_ed25519_verify(root, 32, ed25519_pk, sig);
}
