#include "test_fuzz_helpers.hpp"
#include "test_fuzz_part2.hpp"

#include <cstdio>

namespace {

int fuzz_trie_utf8_2500(uint64_t& rng) {
    for (int i = 0; i < 2500; ++i) {
        esmc_utf8_state_t st{0, 0x80u, 0xBFu, 0};
        const int len = 1 + int(fuzz_p7::xorshift(rng) % 8u);
        bool ok = true;
        for (int k = 0; k < len; ++k) {
            const uint8_t b = uint8_t(fuzz_p7::xorshift(rng) & 0xFFu);
            if (!esmc_utf8_step_byte(&st, b)) { ok = false; break; }
        }
        if (ok && (st.expected_cont > 3u || st.min_cont > st.max_cont)) return -1;
    }
    return 2500;
}

int fuzz_ed25519_pcec_3000(uint64_t& rng) {
    uint8_t leaves[6][32]{};
    for (int l = 0; l < 6; ++l) for (int j = 0; j < 32; ++j) leaves[l][j] = uint8_t(l * 31 + j);
    const uint8_t hkey[16] = "exact-smc-fuzz!";
    esmc_pcec_t cert{};
    if (esmc_pcec_build(leaves, hkey, sizeof(hkey), &cert) != ESMC_OK) return -1;
    if (!esmc_pcec_verify(&cert, hkey, sizeof(hkey))) return -1;

    uint8_t seed[32]{}, pk[32]{}, sk[64]{}, sig[64]{};
    for (int i = 0; i < 32; ++i) seed[i] = uint8_t(i + 1);
    if (esmc_ed25519_keypair(seed, pk, sk) != ESMC_OK) return -1;
    if (esmc_pcec_sign_ed25519(&cert, sk, sig) != ESMC_OK) return -1;
    if (esmc_pcec_verify_ed25519(&cert, pk, sig) != 1) return -1;

    // 2,000 HMAC-SHA256 PCEC single-bit tamper checks.
    for (int i = 0; i < 2000; ++i) {
        esmc_pcec_t bad = cert;
        auto* raw = reinterpret_cast<uint8_t*>(&bad);
        raw[fuzz_p7::xorshift(rng) % sizeof(bad)] ^= uint8_t(1u << (fuzz_p7::xorshift(rng) & 7u));
        if (esmc_pcec_verify(&bad, hkey, sizeof(hkey)) != 0) return -1;
    }
    // 700 Ed25519 S >= L malleability attacks.
    constexpr uint8_t kL[32] = {
        0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10
    };
    for (int i = 0; i < 700; ++i) {
        uint8_t mal[64]; std::memcpy(mal, sig, 64);
        uint32_t carry = 0;
        const uint32_t mult = uint32_t(i + 1);
        for (int b = 0; b < 32; ++b) {
            const uint32_t sum = uint32_t(mal[32 + b]) + uint32_t(kL[b]) * mult + carry;
            mal[32 + b] = uint8_t(sum & 0xFFu); carry = sum >> 8;
        }
        if (esmc_pcec_verify_ed25519(&cert, pk, mal) != 0) return -1;
    }
    // 200 single Ed25519 signature bit-flip rejections.
    for (int i = 0; i < 200; ++i) {
        uint8_t bad[64]; std::memcpy(bad, sig, 64);
        bad[fuzz_p7::xorshift(rng) % 64u] ^= uint8_t(1u << (fuzz_p7::xorshift(rng) & 7u));
        if (esmc_pcec_verify_ed25519(&cert, pk, bad) != 0) return -1;
    }
    // 100 batch-4 Ed25519 tamper detection rejections.
    const uint8_t* msgs[4] = {cert.merkle_root, cert.merkle_root, cert.merkle_root, cert.merkle_root};
    const size_t lens[4] = {32u, 32u, 32u, 32u};
    const uint8_t* pks[4] = {pk, pk, pk, pk};
    for (int i = 0; i < 100; ++i) {
        uint8_t bsig[64]; std::memcpy(bsig, sig, 64);
        const size_t vic = size_t(i & 3);
        bsig[fuzz_p7::xorshift(rng) % 64u] ^= uint8_t(1u << (fuzz_p7::xorshift(rng) & 7u));
        const uint8_t* sigs[4] = {sig, sig, sig, sig};
        sigs[vic] = bsig;
        size_t first_bad = 99;
        if (esmc_ed25519_verify_batch(msgs, lens, pks, sigs, 4u, &first_bad) != 0 || first_bad != vic) {
            return -1;
        }
    }
    return 3000;
}

}

int test_diff_fuzz() {
    uint64_t rng = 0xDEADC0DEBEEFCAFEULL;
    const int c1 = fuzz_p7::fuzz_gguf_2000(rng);
    const int c2 = fuzz_p7::fuzz_quants_2000(rng) + fuzz_p8::fuzz_ternary_1000(rng);
    const int c3 = fuzz_p7::fuzz_multi_arch_1000(rng) + fuzz_p8::fuzz_prefill_1000(rng);
    const int c4 = fuzz_p7::fuzz_kv_sched_1500(rng) + fuzz_p8::fuzz_kv_swap_1500(rng);
    const int c5 = fuzz_p8::fuzz_adaptive_and_tree_2500(rng);
    const int c6 = fuzz_trie_utf8_2500(rng);
    const int c7 = fuzz_ed25519_pcec_3000(rng);
    const int c8 = fuzz_p8::fuzz_metrics_wraparound_2000(rng);
    if (c1 != 2000 || c2 != 3000 || c3 != 2000 || c4 != 3000 ||
        c5 != 2500 || c6 != 2500 || c7 != 3000 || c8 != 2000) return 1;
    const int total = c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8;
    std::printf("  DiffFuzz: %d/20000 passed (gguf=%d q10=%d arch_pf=%d kv_swap=%d adapt_tree=%d trie=%d ed=%d met=%d)\n",
                total, c1, c2, c3, c4, c5, c6, c7, c8);
    return 0;
}
