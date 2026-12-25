#include "exact_smc_ed25519.h"
#include "exact_smc_pcec.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::vector<uint8_t> from_hex(const char* s) {
    const size_t n = std::strlen(s);
    std::vector<uint8_t> out(n / 2u);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = uint8_t((hex_nibble(s[2 * i]) << 4) | hex_nibble(s[2 * i + 1]));
    }
    return out;
}

constexpr uint8_t kOrderL[32] = {
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58,
    0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10
};

int check_rfc8032_vec(const char* sk_hex, const char* pk_hex, const char* msg_hex, const char* sig_hex) {
    const auto seed = from_hex(sk_hex);
    const auto exp_pk = from_hex(pk_hex);
    const auto msg = from_hex(msg_hex);
    const auto exp_sig = from_hex(sig_hex);
    uint8_t pk[32], sk[64], sig[64];
    if (esmc_ed25519_keypair(seed.data(), pk, sk) != ESMC_OK) return 1;
    if (std::memcmp(pk, exp_pk.data(), 32) != 0) return 2;
    if (esmc_ed25519_sign(msg.empty() ? nullptr : msg.data(), msg.size(), sk, sig) != ESMC_OK) return 3;
    if (std::memcmp(sig, exp_sig.data(), 64) != 0) return 4;
    if (esmc_ed25519_verify(msg.empty() ? nullptr : msg.data(), msg.size(), pk, sig) != 1) return 5;
    return 0;
}

}

int test_ed25519() {
    // RFC 8032 Section 7.1 Test Vector 1 (empty message).
    if (check_rfc8032_vec(
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            "",
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b") != 0) {
        std::fprintf(stderr, "FAIL: RFC 8032 vector 1\n"); return 1;
    }
    // RFC 8032 Section 7.1 Test Vector 2 (1-byte message 0x72).
    if (check_rfc8032_vec(
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            "72",
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00") != 0) {
        std::fprintf(stderr, "FAIL: RFC 8032 vector 2\n"); return 2;
    }
    // RFC 8032 Section 7.1 Test Vector 3 (2-byte message 0xaf82).
    if (check_rfc8032_vec(
            "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
            "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
            "af82",
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
            "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a") != 0) {
        std::fprintf(stderr, "FAIL: RFC 8032 vector 3\n"); return 3;
    }

    // PCEC Ed25519 signing + public-key-only verification + 500 adversarial attacks.
    const auto seed = from_hex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60");
    const auto seed2 = from_hex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb");
    uint8_t pk[32], sk[64], pk2[32], sk2[64];
    esmc_ed25519_keypair(seed.data(), pk, sk);
    esmc_ed25519_keypair(seed2.data(), pk2, sk2);

    uint8_t leaves[6][32];
    for (int i = 0; i < 6; ++i) for (int j = 0; j < 32; ++j) leaves[i][j] = uint8_t(i * 31 + j * 7);
    const uint8_t hkey[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    esmc_pcec_t cert{};
    if (esmc_pcec_build(leaves, hkey, sizeof(hkey), &cert) != ESMC_OK) return 4;
    uint8_t sig[64];
    if (esmc_pcec_sign_ed25519(&cert, sk, sig) != ESMC_OK) return 5;
    if (esmc_pcec_verify_ed25519(&cert, pk, sig) != 1) return 6;
    if (esmc_pcec_verify_ed25519(&cert, pk2, sig) != 0) return 7;

    int rejected = 0;
    // 500 adversarial cases: 256 sig bit-flips + 128 pk swaps/flips + 64 leaf mutations + 52 S+L malleability.
    for (int i = 0; i < 256; ++i) {
        uint8_t bad[64]; std::memcpy(bad, sig, 64);
        bad[i >> 3] ^= uint8_t(1u << (i & 7));
        if (esmc_pcec_verify_ed25519(&cert, pk, bad) == 0) ++rejected;
    }
    for (int i = 0; i < 128; ++i) {
        uint8_t bpk[32]; std::memcpy(bpk, pk, 32);
        bpk[i & 31] ^= uint8_t(1u << ((i >> 5) & 7));
        if (esmc_pcec_verify_ed25519(&cert, bpk, sig) == 0) ++rejected;
    }
    for (int i = 0; i < 64; ++i) {
        esmc_pcec_t bc = cert;
        bc.output_token_ids_hash[i & 31] ^= uint8_t(1u << (i & 7));
        if (esmc_pcec_verify_ed25519(&bc, pk, sig) == 0) ++rejected;
    }
    for (int i = 0; i < 52; ++i) {
        uint8_t mal[64]; std::memcpy(mal, sig, 64);
        uint32_t carry = 0;
        const uint32_t mult = uint32_t(i + 1);
        for (int b = 0; b < 32; ++b) {
            const uint32_t sum = uint32_t(mal[32 + b]) + uint32_t(kOrderL[b]) * mult + carry;
            mal[32 + b] = uint8_t(sum & 0xFFu);
            carry = sum >> 8;
        }
        if (esmc_pcec_verify_ed25519(&cert, pk, mal) == 0) ++rejected;
    }
    if (rejected != 500) {
        std::fprintf(stderr, "FAIL: Ed25519 rejected %d/500\n", rejected); return 8;
    }

    // Batch verification: K=16 distinct PCEC receipts + 1-bit tamper in every single slot.
    constexpr size_t kBatch = 16;
    uint8_t b_pks[kBatch][32], b_sks[kBatch][64], b_sigs[kBatch][64], b_msgs[kBatch][32];
    const uint8_t* m_ptrs[kBatch]; size_t m_lens[kBatch];
    const uint8_t* pk_ptrs[kBatch]; const uint8_t* sig_ptrs[kBatch];
    for (size_t i = 0; i < kBatch; ++i) {
        uint8_t s[32]; for (int j = 0; j < 32; ++j) { s[j] = uint8_t(i * 19u + j * 3u + 1u); b_msgs[i][j] = uint8_t(i * 7u + j); }
        esmc_ed25519_keypair(s, b_pks[i], b_sks[i]);
        esmc_ed25519_sign(b_msgs[i], 32, b_sks[i], b_sigs[i]);
        m_ptrs[i] = b_msgs[i]; m_lens[i] = 32; pk_ptrs[i] = b_pks[i]; sig_ptrs[i] = b_sigs[i];
    }
    size_t first_bad = 999;
    if (esmc_ed25519_verify_batch(m_ptrs, m_lens, pk_ptrs, sig_ptrs, kBatch, &first_bad) != 1) {
        std::fprintf(stderr, "FAIL: Ed25519 batch16 valid rejected\n"); return 9;
    }
    for (size_t victim = 0; victim < kBatch; ++victim) {
        uint8_t bad_sig[64]; std::memcpy(bad_sig, b_sigs[victim], 64);
        bad_sig[victim & 63u] ^= 1u;
        const uint8_t* saved = sig_ptrs[victim];
        sig_ptrs[victim] = bad_sig;
        first_bad = 999;
        const int ok = esmc_ed25519_verify_batch(m_ptrs, m_lens, pk_ptrs, sig_ptrs, kBatch, &first_bad);
        sig_ptrs[victim] = saved;
        if (ok != 0 || first_bad != victim) {
            std::fprintf(stderr, "FAIL: Ed25519 batch16 victim=%zu ok=%d first_bad=%zu\n", victim, ok, first_bad);
            return 10;
        }
    }

    // Small-order Curve25519 torsion-point rejection (all 8 canonical low-order points).
    static const char* kTorsionHex[8] = {
        "0100000000000000000000000000000000000000000000000000000000000000",
        "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
        "0000000000000000000000000000000000000000000000000000000000000000",
        "0000000000000000000000000000000000000000000000000000000000000080",
        "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
        "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85",
        "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
        "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa",
    };
    int torsion_rejected = 0;
    for (int t = 0; t < 8; ++t) {
        const auto tpk = from_hex(kTorsionHex[t]);
        uint8_t zero_sig[64]{};
        std::memcpy(zero_sig, tpk.data(), 32);
        if (esmc_ed25519_verify(cert.merkle_root, 32, tpk.data(), zero_sig) == 0) ++torsion_rejected;
    }
    if (torsion_rejected != 8) {
        std::fprintf(stderr, "FAIL: torsion rejected %d/8\n", torsion_rejected); return 11;
    }
    // Verify constant-time secret-key zeroization.
    uint8_t secret_tmp[32]; std::memset(secret_tmp, 0xA5, sizeof(secret_tmp));
    esmc_ed25519_zeroize(secret_tmp, sizeof(secret_tmp));
    for (int i = 0; i < 32; ++i) if (secret_tmp[i] != 0) return 12;

    const auto ts0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) esmc_ed25519_sign(cert.merkle_root, 32, sk, sig);
    const auto ts1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) esmc_ed25519_verify(cert.merkle_root, 32, pk, sig);
    const auto ts2 = std::chrono::steady_clock::now();
    for (int i = 0; i < 5; ++i) esmc_ed25519_verify_batch(m_ptrs, m_lens, pk_ptrs, sig_ptrs, kBatch, &first_bad);
    const auto ts3 = std::chrono::steady_clock::now();
    const double sus = std::chrono::duration<double, std::micro>(ts1 - ts0).count() / 20.0;
    const double vus = std::chrono::duration<double, std::micro>(ts2 - ts1).count() / 20.0;
    const double bus = std::chrono::duration<double, std::micro>(ts3 - ts2).count() / (5.0 * double(kBatch));
    std::printf("  Ed25519 RFC8032(v1,v2,v3)=PASS torsion=8/8 tamper=500/500 batch16=16/16 sign=%.1fus verify=%.1fus batch/sig=%.1fus\n",
                sus, vus, bus);
    return 0;
}
