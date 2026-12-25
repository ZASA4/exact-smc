#include "exact_smc_pcec.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

std::string to_hex(const uint8_t d[32]) {
    static const char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; ++i) {
        out[i * 2] = kHex[d[i] >> 4];
        out[i * 2 + 1] = kHex[d[i] & 0x0Fu];
    }
    return out;
}

int check_sha(const char* msg, const char* expected_hex) {
    uint8_t digest[32]{};
    if (esmc_sha256(reinterpret_cast<const uint8_t*>(msg), std::strlen(msg), digest) != ESMC_OK) {
        return 1;
    }
    const std::string got = to_hex(digest);
    if (got != expected_hex) {
        std::fprintf(stderr, "FAIL: sha256('%s') got %s expected %s\n", msg, got.c_str(), expected_hex);
        return 2;
    }
    return 0;
}

int check_hmac(const uint8_t* k, size_t kl, const uint8_t* d, size_t dl, const char* expected_hex) {
    uint8_t mac[32]{};
    if (esmc_hmac_sha256(k, kl, d, dl, mac) != ESMC_OK) return 3;
    const std::string got = to_hex(mac);
    if (got != expected_hex) {
        std::fprintf(stderr, "FAIL: hmac got %s expected %s\n", got.c_str(), expected_hex);
        return 4;
    }
    return 0;
}

}

int test_pcec() {
    // NIST FIPS 180-4 SHA-256 test vectors.
    if (check_sha("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")) return 1;
    if (check_sha("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")) return 2;
    if (check_sha("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                  "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1")) return 3;

    // RFC 4231 HMAC-SHA256 test vectors 1, 2, 3.
    uint8_t k1[20]; std::memset(k1, 0x0B, sizeof(k1));
    const char* d1 = "Hi There";
    if (check_hmac(k1, sizeof(k1), reinterpret_cast<const uint8_t*>(d1), std::strlen(d1),
                   "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7")) return 4;
    const char* k2 = "Jefe";
    const char* d2 = "what do ya want for nothing?";
    if (check_hmac(reinterpret_cast<const uint8_t*>(k2), std::strlen(k2),
                   reinterpret_cast<const uint8_t*>(d2), std::strlen(d2),
                   "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843")) return 5;
    uint8_t k3[20]; std::memset(k3, 0xAA, sizeof(k3));
    uint8_t d3[50]; std::memset(d3, 0xDD, sizeof(d3));
    if (check_hmac(k3, sizeof(k3), d3, sizeof(d3),
                   "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe")) return 6;

    // PCEC build + verify + latency + 256-bit tamper sweep.
    uint8_t leaves[6][32];
    for (int i = 0; i < 6; ++i) {
        const uint8_t b = static_cast<uint8_t>(0xA0 + i);
        esmc_sha256(&b, 1, leaves[i]);
    }
    const uint8_t key[] = "exact-smc-pcec-audit-key";
    esmc_pcec_t cert{};
    if (esmc_pcec_build(leaves, key, sizeof(key) - 1u, &cert) != ESMC_OK) return 7;
    if (esmc_pcec_verify(&cert, key, sizeof(key) - 1u) != 1) return 8;

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 200; ++it) {
        if (esmc_pcec_verify(&cert, key, sizeof(key) - 1u) != 1) return 9;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 200.0;
    if (us > 500.0) {
        std::fprintf(stderr, "FAIL: pcec verify latency %.2f us > 500 us\n", us);
        return 10;
    }

    uint8_t raw[sizeof(esmc_pcec_t)];
    std::memcpy(raw, &cert, sizeof(cert));
    int detected = 0;
    for (size_t i = 0; i < 256u; ++i) {
        const size_t byte_idx = (i * 17u) % sizeof(cert);
        const uint8_t bit = static_cast<uint8_t>(1u << (i & 7u));
        raw[byte_idx] ^= bit;
        esmc_pcec_t bad{};
        std::memcpy(&bad, raw, sizeof(cert));
        if (esmc_pcec_verify(&bad, key, sizeof(key) - 1u) == 0) ++detected;
        raw[byte_idx] ^= bit;
    }
    if (detected != 256) {
        std::fprintf(stderr, "FAIL: tamper detected %d/256\n", detected);
        return 11;
    }
    // Wrong key must also fail.
    const uint8_t bad_key[] = "wrong-key";
    if (esmc_pcec_verify(&cert, bad_key, sizeof(bad_key) - 1u) != 0) return 12;

    // Merkle inclusion proof verification & 1-bit tamper rejection across all 6 leaves.
    for (uint8_t li = 0; li < 6u; ++li) {
        esmc_merkle_proof_t proof{};
        if (esmc_merkle_prove_leaf(&cert, li, &proof) != ESMC_OK) return 13;
        if (esmc_merkle_verify_leaf(leaves[li], cert.merkle_root, &proof) != 1) return 14;
        uint8_t bad_leaf[32]; std::memcpy(bad_leaf, leaves[li], 32);
        bad_leaf[li] ^= 1u;
        if (esmc_merkle_verify_leaf(bad_leaf, cert.merkle_root, &proof) != 0) return 15;
    }

    std::printf("  PCEC verify=%.2f us tamper_detected=%d/256 merkle_inclusion=6/6\n", us, detected);
    return 0;
}
