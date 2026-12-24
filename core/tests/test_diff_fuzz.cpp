#include "test_fuzz_helpers.hpp"

#include <cstdio>

namespace {

int fuzz_tree_spec_1000(uint64_t& rng) {
    esmc_spec_tree_t tree{};
    tree.num_nodes = 5;
    tree.parent[0] = -1; tree.token_id[0] = 0;
    tree.parent[1] = 0; tree.token_id[1] = 0;
    tree.parent[2] = 0; tree.token_id[2] = 1;
    tree.parent[3] = 1; tree.token_id[3] = 2;
    tree.parent[4] = 2; tree.token_id[4] = 3;
    if (esmc_tree_build_masks(&tree) != ESMC_OK) return -1;

    uint64_t srng = 0x99887766ULL;
    float dq[5]{}, lg[20]{};
    double psi[5]{};
    uint8_t vm[20]{};
    uint32_t em[ESMC_TREE_MAX_NODES]{};
    for (int i = 0; i < 1000; ++i) {
        for (int n = 0; n < 5; ++n) {
            dq[n] = float(fuzz_p7::xorshift(rng) % 10u) * 0.08f;
            psi[n] = double(int(fuzz_p7::xorshift(rng) % 10u) - 5) * 0.1;
            for (int v = 0; v < 4; ++v) {
                lg[n * 4 + v] = float(int(fuzz_p7::xorshift(rng) % 20u) - 10) * 0.3f;
                vm[n * 4 + v] = uint8_t(fuzz_p7::xorshift(rng) % 2u);
            }
        }
        esmc_tree_spec_result_t r{};
        if (esmc_tree_spec_smc_step(&tree, 4, dq, lg, vm, psi, 0.0, &srng, em, &r) != ESMC_OK) return -1;
        if (!std::isfinite(r.delta_log_weight) || !std::isfinite(r.final_log_psi)) return -1;
    }
    return 1000;
}

int fuzz_trie_utf8_1500(uint64_t& rng) {
    for (int i = 0; i < 1500; ++i) {
        esmc_utf8_state_t st{0, 0x80u, 0xBFu, 0};
        const int len = 1 + int(fuzz_p7::xorshift(rng) % 8u);
        bool ok = true;
        for (int k = 0; k < len; ++k) {
            const uint8_t b = uint8_t(fuzz_p7::xorshift(rng) & 0xFFu);
            if (!esmc_utf8_step_byte(&st, b)) { ok = false; break; }
        }
        if (ok && (st.expected_cont > 3u || st.min_cont > st.max_cont)) return -1;
    }
    return 1500;
}

int fuzz_ed25519_pcec_1500(uint64_t& rng) {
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

    // 1,200 HMAC-SHA256 PCEC single-bit tamper checks.
    for (int i = 0; i < 1200; ++i) {
        esmc_pcec_t bad = cert;
        auto* raw = reinterpret_cast<uint8_t*>(&bad);
        raw[fuzz_p7::xorshift(rng) % sizeof(bad)] ^= uint8_t(1u << (fuzz_p7::xorshift(rng) & 7u));
        if (esmc_pcec_verify(&bad, hkey, sizeof(hkey)) != 0) return -1;
    }
    // 250 Ed25519 S >= L malleability attacks (instant canonical scalar reject).
    constexpr uint8_t kL[32] = {
        0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10
    };
    for (int i = 0; i < 250; ++i) {
        uint8_t mal[64]; std::memcpy(mal, sig, 64);
        uint32_t carry = 0;
        const uint32_t mult = uint32_t(i + 1);
        for (int b = 0; b < 32; ++b) {
            const uint32_t sum = uint32_t(mal[32 + b]) + uint32_t(kL[b]) * mult + carry;
            mal[32 + b] = uint8_t(sum & 0xFFu); carry = sum >> 8;
        }
        if (esmc_pcec_verify_ed25519(&cert, pk, mal) != 0) return -1;
    }
    // 50 full Ed25519 curve-point signature bit-flip rejections.
    for (int i = 0; i < 50; ++i) {
        uint8_t bad[64]; std::memcpy(bad, sig, 64);
        bad[fuzz_p7::xorshift(rng) % 64u] ^= uint8_t(1u << (fuzz_p7::xorshift(rng) & 7u));
        if (esmc_pcec_verify_ed25519(&cert, pk, bad) != 0) return -1;
    }
    return 1500;
}

}

int test_diff_fuzz() {
    uint64_t rng = 0xDEADC0DEBEEFCAFEULL;
    const int c1 = fuzz_p7::fuzz_gguf_1500(rng);
    const int c2 = fuzz_p7::fuzz_quants_2000(rng);
    const int c3 = fuzz_p7::fuzz_multi_arch_1000(rng);
    const int c4 = fuzz_p7::fuzz_kv_sched_1500(rng);
    const int c5 = fuzz_tree_spec_1000(rng);
    const int c6 = fuzz_trie_utf8_1500(rng);
    const int c7 = fuzz_ed25519_pcec_1500(rng);
    if (c1 < 0 || c2 < 0 || c3 < 0 || c4 < 0 || c5 < 0 || c6 < 0 || c7 < 0) return 1;
    const int total = c1 + c2 + c3 + c4 + c5 + c6 + c7;
    if (total != 10000) return 2;
    std::printf("  DiffFuzz: %d/10000 passed (gguf=%d quants=%d arch=%d kv_sched=%d tree=%d trie=%d ed_pcec=%d)\n",
                total, c1, c2, c3, c4, c5, c6, c7);
    return 0;
}
