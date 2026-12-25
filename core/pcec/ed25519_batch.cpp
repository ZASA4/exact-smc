#include "exact_smc_ed25519.h"
#include "ed25519_internal.hpp"

#include <cstring>
#include <vector>

namespace {

using namespace esmc_ed25519_internal;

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

inline int nibble_at(const uint8_t s[32], int w) {
    const uint8_t b = s[w >> 1];
    return (w & 1) ? int(b >> 4) : int(b & 0x0Fu);
}

inline void build_win4_table(Point tbl[15], const Point& P) {
    pt_copy(tbl[0], P);
    for (int j = 1; j < 15; ++j) pt_add(tbl[j], tbl[j - 1], P);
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
    std::vector<uint8_t> z_all(count * 16u, 0u);
    std::vector<uint8_t> zh_all(count * 32u, 0u);
    std::vector<Point> tbl_R(count * 15u);
    std::vector<Point> tbl_A(count * 15u);

    for (size_t i = 0; i < count; ++i) {
        uint8_t idx_le[8];
        for (int b = 0; b < 8; ++b) idx_le[b] = uint8_t((uint64_t(i) >> (8 * b)) & 0xFFu);
        uint8_t z_full[64];
        sha512_2(master_seed, 64, idx_le, 8, z_full);
        z_full[0] |= 1u;
        std::memcpy(z_all.data() + i * 16u, z_full, 16u);

        uint8_t zS[32];
        scalar_mul_128_256_modL(zS, z_full, sigs[i] + 32);
        scalar_add_modL(sum_zS, zS);
        scalar_mul_128_256_modL(zh_all.data() + i * 32u, z_full, h_all.data() + i * 32u);

        build_win4_table(tbl_R.data() + i * 15u, pts_R[i]);
        build_win4_table(tbl_A.data() + i * 15u, pts_A[i]);
    }

    /* Simultaneous 4-bit windowed Straus MSM: ONE shared 64-window doubling loop! */
    Point rhs;
    pt_identity(rhs);
    for (int w = 63; w >= 0; --w) {
        if (w < 63) {
            pt_dbl(rhs, rhs); pt_dbl(rhs, rhs); pt_dbl(rhs, rhs); pt_dbl(rhs, rhs);
        }
        for (size_t i = 0; i < count; ++i) {
            const int na = nibble_at(zh_all.data() + i * 32u, w);
            if (na != 0) pt_add(rhs, rhs, tbl_A[i * 15u + size_t(na - 1)]);
            if (w < 32) {
                const uint8_t b = z_all[i * 16u + size_t(w >> 1)];
                const int nr = (w & 1) ? int(b >> 4) : int(b & 0x0Fu);
                if (nr != 0) pt_add(rhs, rhs, tbl_R[i * 15u + size_t(nr - 1)]);
            }
        }
    }

    Point lhs;
    pt_scalarmult_base(lhs, sum_zS);
    uint8_t packed_lhs[32], packed_rhs[32];
    pt_pack(packed_lhs, lhs);
    pt_pack(packed_rhs, rhs);
    if (ct_eq32(packed_lhs, packed_rhs) == 1) return 1;
    return scan_first_invalid(msgs, msg_lens, pks, sigs, count, out_first_invalid_idx);
}
