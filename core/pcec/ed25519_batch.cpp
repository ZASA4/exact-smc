#include "exact_smc_ed25519.h"
#include "ed25519_internal.hpp"

#include <cstring>
#include <vector>

namespace {

using namespace esmc_ed25519_internal;

void pt_scalarmult_128_vartime(Point& r, const Point& p, const uint8_t z[16]) {
    pt_identity(r);
    for (int i = 127; i >= 0; --i) {
        pt_dbl(r, r);
        if ((z[i >> 3] >> (i & 7)) & 1) pt_add(r, r, p);
    }
}

void scalar_mul_128_256_modL(uint8_t out[32], const uint8_t z[16], const uint8_t s[32]) {
    uint64_t t[64]{};
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 32; ++j) t[i + j] += uint64_t(z[i]) * uint64_t(s[j]);
    }
    uint8_t wide[64];
    uint64_t carry = 0;
    for (int i = 0; i < 64; ++i) {
        const uint64_t v = t[i] + carry;
        wide[i] = uint8_t(v & 0xFFu);
        carry = v >> 8;
    }
    modL(out, wide);
}

void scalar_add_modL(uint8_t acc[32], const uint8_t add[32]) {
    uint8_t wide[64]{};
    uint32_t carry = 0;
    for (int i = 0; i < 32; ++i) {
        const uint32_t v = uint32_t(acc[i]) + uint32_t(add[i]) + carry;
        wide[i] = uint8_t(v & 0xFFu);
        carry = v >> 8;
    }
    wide[32] = uint8_t(carry);
    modL(acc, wide);
}

int scan_first_invalid(
    const uint8_t* const* msgs, const size_t* msg_lens,
    const uint8_t* const* pks, const uint8_t* const* sigs,
    size_t count, size_t* out_first_invalid_idx) {
    for (size_t i = 0; i < count; ++i) {
        if (esmc_ed25519_verify(msgs[i], msg_lens[i], pks[i], sigs[i]) != 1) {
            if (out_first_invalid_idx) *out_first_invalid_idx = i;
            return 0;
        }
    }
    return 1;
}

}

extern "C" int esmc_ed25519_verify_batch(
    const uint8_t* const* msgs, const size_t* msg_lens,
    const uint8_t* const* pks, const uint8_t* const* sigs,
    size_t count, size_t* out_first_invalid_idx) {
    if (out_first_invalid_idx) *out_first_invalid_idx = count;
    if (count == 0) return 1;
    if (!msgs || !msg_lens || !pks || !sigs) return 0;
    if (count == 1) return scan_first_invalid(msgs, msg_lens, pks, sigs, 1, out_first_invalid_idx);

    std::vector<Point> pts_A(count), pts_R(count);
    std::vector<uint8_t> h_all(count * 32u);
    std::vector<uint8_t> seed_buf;
    seed_buf.reserve(count * 128u);

    for (size_t i = 0; i < count; ++i) {
        if (!pks[i] || !sigs[i] || (msg_lens[i] > 0 && !msgs[i]) ||
            !scalar_lt_L(sigs[i] + 32) ||
            !pt_unpack_strict(pts_A[i], pks[i]) ||
            !pt_unpack_strict(pts_R[i], sigs[i])) {
            if (out_first_invalid_idx) *out_first_invalid_idx = i;
            return 0;
        }
        uint8_t h_wide[64];
        sha512_3(sigs[i], 32, pks[i], 32, msgs[i], msg_lens[i], h_wide);
        modL(h_all.data() + i * 32u, h_wide);
        seed_buf.insert(seed_buf.end(), pks[i], pks[i] + 32);
        seed_buf.insert(seed_buf.end(), sigs[i], sigs[i] + 64);
        seed_buf.insert(seed_buf.end(), h_all.data() + i * 32u, h_all.data() + (i + 1u) * 32u);
    }

    uint8_t master_seed[64];
    sha512(seed_buf.data(), seed_buf.size(), master_seed);

    uint8_t sum_zS[32]{};
    Point rhs;
    pt_identity(rhs);

    for (size_t i = 0; i < count; ++i) {
        uint8_t idx_le[8];
        for (int b = 0; b < 8; ++b) idx_le[b] = uint8_t((uint64_t(i) >> (8 * b)) & 0xFFu);
        uint8_t z_full[64];
        sha512_2(master_seed, 64, idx_le, 8, z_full);
        z_full[0] |= 1u; // Guarantee strictly non-zero 128-bit weight.

        uint8_t zS[32], zh[32];
        scalar_mul_128_256_modL(zS, z_full, sigs[i] + 32);
        scalar_add_modL(sum_zS, zS);
        scalar_mul_128_256_modL(zh, z_full, h_all.data() + i * 32u);

        Point zR, zhA;
        pt_scalarmult_128_vartime(zR, pts_R[i], z_full);
        pt_scalarmult(zhA, pts_A[i], zh);
        pt_add(rhs, rhs, zR);
        pt_add(rhs, rhs, zhA);
    }

    Point lhs;
    pt_scalarmult_base(lhs, sum_zS);
    uint8_t packed_lhs[32], packed_rhs[32];
    pt_pack(packed_lhs, lhs);
    pt_pack(packed_rhs, rhs);
    if (ct_eq32(packed_lhs, packed_rhs) == 1) return 1;
    return scan_first_invalid(msgs, msg_lens, pks, sigs, count, out_first_invalid_idx);
}
