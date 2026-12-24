#ifndef EXACT_SMC_ED25519_FE_HPP
#define EXACT_SMC_ED25519_FE_HPP

#include <cstdint>
#include <cstring>

namespace esmc_ed25519_internal {

#ifdef __SIZEOF_INT128__
__extension__ using u128 = unsigned __int128;

// 5-limb radix-2^51 constant-time field arithmetic mod p = 2^255 - 19.
using Fe = uint64_t[5];
constexpr uint64_t kMask51 = (1ULL << 51) - 1ULL;
constexpr uint64_t k2P0 = 0xFFFFFFFFFFFDAULL;
constexpr uint64_t k2P1 = 0xFFFFFFFFFFFFEULL;

inline void fe_set(Fe r, const Fe a) {
    r[0] = a[0]; r[1] = a[1]; r[2] = a[2]; r[3] = a[3]; r[4] = a[4];
}

inline void fe_set_int(Fe r, int64_t v) {
    if (v >= 0) {
        r[0] = uint64_t(v); r[1] = 0; r[2] = 0; r[3] = 0; r[4] = 0;
    } else {
        r[0] = k2P0 - uint64_t(-v);
        r[1] = k2P1; r[2] = k2P1; r[3] = k2P1; r[4] = k2P1;
        uint64_t c = r[0] >> 51; r[1] += c; r[0] &= kMask51;
        c = r[1] >> 51; r[2] += c; r[1] &= kMask51;
        c = r[2] >> 51; r[3] += c; r[2] &= kMask51;
        c = r[3] >> 51; r[4] += c; r[3] &= kMask51;
        c = r[4] >> 51; r[0] += c * 19ULL; r[4] &= kMask51;
    }
}

inline void fe_cswap(Fe p, Fe q, int b) {
    const uint64_t mask = uint64_t(0) - uint64_t(b & 1);
    for (int i = 0; i < 5; ++i) {
        const uint64_t t = mask & (p[i] ^ q[i]);
        p[i] ^= t; q[i] ^= t;
    }
}

inline void fe_car(Fe r) {
    uint64_t c = r[0] >> 51; r[1] += c; r[0] &= kMask51;
    c = r[1] >> 51; r[2] += c; r[1] &= kMask51;
    c = r[2] >> 51; r[3] += c; r[2] &= kMask51;
    c = r[3] >> 51; r[4] += c; r[3] &= kMask51;
    c = r[4] >> 51; r[0] += c * 19ULL; r[4] &= kMask51;
    c = r[0] >> 51; r[1] += c; r[0] &= kMask51;
}

inline void fe_add(Fe r, const Fe a, const Fe b) {
    r[0] = a[0] + b[0]; r[1] = a[1] + b[1]; r[2] = a[2] + b[2];
    r[3] = a[3] + b[3]; r[4] = a[4] + b[4];
    fe_car(r);
}

inline void fe_sub(Fe r, const Fe a, const Fe b) {
    r[0] = (a[0] + k2P0) - b[0]; r[1] = (a[1] + k2P1) - b[1];
    r[2] = (a[2] + k2P1) - b[2]; r[3] = (a[3] + k2P1) - b[3];
    r[4] = (a[4] + k2P1) - b[4];
    fe_car(r);
}

inline void fe_neg(Fe r, const Fe a) {
    r[0] = k2P0 - a[0]; r[1] = k2P1 - a[1]; r[2] = k2P1 - a[2];
    r[3] = k2P1 - a[3]; r[4] = k2P1 - a[4];
    fe_car(r);
}

inline void fe_mul(Fe r, const Fe a, const Fe b) {
    const uint64_t a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4];
    const uint64_t b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3], b4 = b[4];
    const uint64_t b1_19 = b1 * 19ULL, b2_19 = b2 * 19ULL, b3_19 = b3 * 19ULL, b4_19 = b4 * 19ULL;
    u128 t0 = u128(a0) * b0 + u128(a1) * b4_19 + u128(a2) * b3_19 + u128(a3) * b2_19 + u128(a4) * b1_19;
    u128 t1 = u128(a0) * b1 + u128(a1) * b0    + u128(a2) * b4_19 + u128(a3) * b3_19 + u128(a4) * b2_19;
    u128 t2 = u128(a0) * b2 + u128(a1) * b1    + u128(a2) * b0    + u128(a3) * b4_19 + u128(a4) * b3_19;
    u128 t3 = u128(a0) * b3 + u128(a1) * b2    + u128(a2) * b1    + u128(a3) * b0    + u128(a4) * b4_19;
    u128 t4 = u128(a0) * b4 + u128(a1) * b3    + u128(a2) * b2    + u128(a3) * b1    + u128(a4) * b0;
    t1 += (t0 >> 51); uint64_t r0 = uint64_t(t0) & kMask51;
    t2 += (t1 >> 51); uint64_t r1 = uint64_t(t1) & kMask51;
    t3 += (t2 >> 51); uint64_t r2 = uint64_t(t2) & kMask51;
    t4 += (t3 >> 51); uint64_t r3 = uint64_t(t3) & kMask51;
    uint64_t c = uint64_t(t4 >> 51); uint64_t r4 = uint64_t(t4) & kMask51;
    r0 += c * 19ULL;
    r1 += (r0 >> 51); r0 &= kMask51;
    r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3; r[4] = r4;
}

inline void fe_sq(Fe r, const Fe a) {
    const uint64_t a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4];
    const uint64_t a0_2 = a0 * 2ULL, a1_2 = a1 * 2ULL;
    const uint64_t a3_19 = a3 * 19ULL, a4_19 = a4 * 19ULL;
    const uint64_t a1_38 = a1 * 38ULL, a2_38 = a2 * 38ULL, a3_38 = a3 * 38ULL;
    u128 t0 = u128(a0) * a0   + u128(a1_38) * a4 + u128(a2_38) * a3;
    u128 t1 = u128(a0_2) * a1 + u128(a2_38) * a4 + u128(a3_19) * a3;
    u128 t2 = u128(a0_2) * a2 + u128(a1) * a1    + u128(a3_38) * a4;
    u128 t3 = u128(a0_2) * a3 + u128(a1_2) * a2  + u128(a4_19) * a4;
    u128 t4 = u128(a0_2) * a4 + u128(a1_2) * a3  + u128(a2) * a2;
    t1 += (t0 >> 51); uint64_t r0 = uint64_t(t0) & kMask51;
    t2 += (t1 >> 51); uint64_t r1 = uint64_t(t1) & kMask51;
    t3 += (t2 >> 51); uint64_t r2 = uint64_t(t2) & kMask51;
    t4 += (t3 >> 51); uint64_t r3 = uint64_t(t3) & kMask51;
    uint64_t c = uint64_t(t4 >> 51); uint64_t r4 = uint64_t(t4) & kMask51;
    r0 += c * 19ULL;
    r1 += (r0 >> 51); r0 &= kMask51;
    r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3; r[4] = r4;
}

inline void fe_pack(uint8_t out[32], const Fe n) {
    Fe t = {n[0], n[1], n[2], n[3], n[4]};
    fe_car(t);
    uint64_t h0 = t[0], h1 = t[1], h2 = t[2], h3 = t[3], h4 = t[4];
    uint64_t q = (19ULL + h0) >> 51;
    q = (h1 + q) >> 51; q = (h2 + q) >> 51; q = (h3 + q) >> 51; q = (h4 + q) >> 51;
    h0 += 19ULL * q;
    uint64_t c = h0 >> 51; h0 &= kMask51; h1 += c;
    c = h1 >> 51; h1 &= kMask51; h2 += c;
    c = h2 >> 51; h2 &= kMask51; h3 += c;
    c = h3 >> 51; h3 &= kMask51; h4 += c;
    h4 &= kMask51;
    const u128 lo = u128(h0) | (u128(h1) << 51) | (u128(h2) << 102);
    const u128 hi = u128(h2 >> 26) | (u128(h3) << 25) | (u128(h4) << 76);
    for (int i = 0; i < 16; ++i) out[i] = uint8_t(lo >> (8 * i));
    for (int i = 0; i < 16; ++i) out[16 + i] = uint8_t(hi >> (8 * i));
}

inline uint64_t load_le64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}

inline int fe_unpack_strict(Fe r, const uint8_t in[32]) {
    uint8_t tmp[32];
    std::memcpy(tmp, in, 32);
    tmp[31] &= 0x7Fu;
    int valid = 1;
    if (tmp[31] == 0x7Fu) {
        bool all_ff = true;
        for (int i = 1; i < 31; ++i) {
            if (tmp[i] != 0xFFu) { all_ff = false; break; }
        }
        if (all_ff && tmp[0] >= 0xEDu) valid = 0;
    }
    const uint64_t w0 = load_le64(tmp), w1 = load_le64(tmp + 8);
    const uint64_t w2 = load_le64(tmp + 16), w3 = load_le64(tmp + 24);
    r[0] = w0 & kMask51;
    r[1] = ((w0 >> 51) | (w1 << 13)) & kMask51;
    r[2] = ((w1 >> 38) | (w2 << 26)) & kMask51;
    r[3] = ((w2 >> 25) | (w3 << 39)) & kMask51;
    r[4] = (w3 >> 12) & kMask51;
    return valid;
}

#else
using Fe = int64_t[16];
inline void fe_set(Fe r, const Fe a) { for (int i = 0; i < 16; ++i) r[i] = a[i]; }
inline void fe_set_int(Fe r, int64_t v) { for (int i = 0; i < 16; ++i) r[i] = 0; r[0] = v; }
inline void fe_cswap(Fe p, Fe q, int b) {
    const int64_t mask = -int64_t(b & 1);
    for (int i = 0; i < 16; ++i) { const int64_t t = mask & (p[i] ^ q[i]); p[i] ^= t; q[i] ^= t; }
}
inline void fe_car(Fe o) {
    for (int i = 0; i < 16; ++i) {
        o[i] += (1LL << 16); const int64_t c = o[i] >> 16;
        o[(i + 1) * (i < 15)] += c - 1 + 37 * (c - 1) * (i == 15);
        o[i] -= c * (1LL << 16);
    }
}
inline void fe_add(Fe r, const Fe a, const Fe b) { for (int i = 0; i < 16; ++i) r[i] = a[i] + b[i]; }
inline void fe_sub(Fe r, const Fe a, const Fe b) { for (int i = 0; i < 16; ++i) r[i] = a[i] - b[i]; }
inline void fe_neg(Fe r, const Fe a) { for (int i = 0; i < 16; ++i) r[i] = -a[i]; }
inline void fe_mul(Fe r, const Fe a, const Fe b) {
    int64_t t[31]{};
    for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) t[i + j] += a[i] * b[j];
    for (int i = 0; i < 15; ++i) t[i] += 38 * t[i + 16];
    for (int i = 0; i < 16; ++i) r[i] = t[i];
    fe_car(r); fe_car(r);
}
inline void fe_sq(Fe r, const Fe a) { fe_mul(r, a, a); }
inline void fe_pack(uint8_t out[32], const Fe n) {
    Fe t, m; for (int i = 0; i < 16; ++i) t[i] = n[i];
    fe_car(t); fe_car(t); fe_car(t);
    for (int j = 0; j < 2; ++j) {
        m[0] = t[0] - 0xFFED;
        for (int i = 1; i < 15; ++i) { m[i] = t[i] - 0xFFFF - ((m[i - 1] >> 16) & 1); m[i - 1] &= 0xFFFF; }
        m[15] = t[15] - 0x7FFF - ((m[14] >> 16) & 1);
        const int b = int((m[15] >> 16) & 1); m[14] &= 0xFFFF; fe_cswap(t, m, 1 - b);
    }
    for (int i = 0; i < 16; ++i) { out[2 * i] = uint8_t(t[i] & 0xFF); out[2 * i + 1] = uint8_t(t[i] >> 8); }
}
inline int fe_unpack_strict(Fe r, const uint8_t in[32]) {
    uint8_t tmp[32]; std::memcpy(tmp, in, 32); tmp[31] &= 0x7Fu;
    int valid = 1;
    if (tmp[31] == 0x7Fu) {
        bool all_ff = true; for (int i = 1; i < 31; ++i) if (tmp[i] != 0xFFu) { all_ff = false; break; }
        if (all_ff && tmp[0] >= 0xEDu) valid = 0;
    }
    for (int i = 0; i < 16; ++i) r[i] = int64_t(tmp[2 * i]) + (int64_t(tmp[2 * i + 1]) << 8);
    return valid;
}
#endif

inline int fe_is_zero(const Fe a) {
    uint8_t b[32]; fe_pack(b, a); uint8_t acc = 0;
    for (int i = 0; i < 32; ++i) acc |= b[i];
    return acc == 0 ? 1 : 0;
}

inline int fe_parity(const Fe a) { uint8_t b[32]; fe_pack(b, a); return b[0] & 1; }

inline int fe_equal(const Fe a, const Fe b) {
    uint8_t pa[32], pb[32]; fe_pack(pa, a); fe_pack(pb, b); uint8_t diff = 0;
    for (int i = 0; i < 32; ++i) diff |= uint8_t(pa[i] ^ pb[i]);
    return diff == 0 ? 1 : 0;
}

inline void fe_inv(Fe r, const Fe z) {
    Fe c; fe_set(c, z);
    for (int a = 253; a >= 0; --a) { fe_sq(c, c); if (a != 2 && a != 4) fe_mul(c, c, z); }
    fe_set(r, c);
}

inline void fe_pow2523(Fe r, const Fe z) {
    Fe c; fe_set(c, z);
    for (int a = 250; a >= 0; --a) { fe_sq(c, c); if (a != 1) fe_mul(c, c, z); }
    fe_set(r, c);
}

}

#endif
