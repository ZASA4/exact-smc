#ifndef EXACT_SMC_ED25519_FE_HPP
#define EXACT_SMC_ED25519_FE_HPP

#include <cstdint>
#include <cstring>

namespace esmc_ed25519_internal {

// Field element mod p = 2^255 - 19 using 16 signed 64-bit limbs (radix 2^16).
using Fe = int64_t[16];

inline void fe_set(Fe r, const Fe a) {
    for (int i = 0; i < 16; ++i) r[i] = a[i];
}

inline void fe_set_int(Fe r, int64_t v) {
    for (int i = 0; i < 16; ++i) r[i] = 0;
    r[0] = v;
}

inline void fe_cswap(Fe p, Fe q, int b) {
    const int64_t mask = -int64_t(b & 1);
    for (int i = 0; i < 16; ++i) {
        const int64_t t = mask & (p[i] ^ q[i]);
        p[i] ^= t;
        q[i] ^= t;
    }
}

inline void fe_car(Fe o) {
    for (int i = 0; i < 16; ++i) {
        o[i] += (1LL << 16);
        const int64_t c = o[i] >> 16;
        o[(i + 1) * (i < 15)] += c - 1 + 37 * (c - 1) * (i == 15);
        o[i] -= c * (1LL << 16);
    }
}

inline void fe_add(Fe r, const Fe a, const Fe b) {
    for (int i = 0; i < 16; ++i) r[i] = a[i] + b[i];
}

inline void fe_sub(Fe r, const Fe a, const Fe b) {
    for (int i = 0; i < 16; ++i) r[i] = a[i] - b[i];
}

inline void fe_neg(Fe r, const Fe a) {
    for (int i = 0; i < 16; ++i) r[i] = -a[i];
}

inline void fe_mul(Fe r, const Fe a, const Fe b) {
    int64_t t[31]{};
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) t[i + j] += a[i] * b[j];
    }
    for (int i = 0; i < 15; ++i) t[i] += 38 * t[i + 16];
    for (int i = 0; i < 16; ++i) r[i] = t[i];
    fe_car(r);
    fe_car(r);
}

inline void fe_sq(Fe r, const Fe a) { fe_mul(r, a, a); }

// Canonical encoding into 32 little-endian bytes (always reduced into [0, p-1]).
inline void fe_pack(uint8_t out[32], const Fe n) {
    Fe t, m;
    for (int i = 0; i < 16; ++i) t[i] = n[i];
    fe_car(t); fe_car(t); fe_car(t);
    for (int j = 0; j < 2; ++j) {
        m[0] = t[0] - 0xFFED;
        for (int i = 1; i < 15; ++i) {
            m[i] = t[i] - 0xFFFF - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xFFFF;
        }
        m[15] = t[15] - 0x7FFF - ((m[14] >> 16) & 1);
        const int b = int((m[15] >> 16) & 1);
        m[14] &= 0xFFFF;
        fe_cswap(t, m, 1 - b);
    }
    for (int i = 0; i < 16; ++i) {
        out[2 * i] = uint8_t(t[i] & 0xFF);
        out[2 * i + 1] = uint8_t(t[i] >> 8);
    }
}

// Strict RFC 8032 canonical check: returns 1 iff little-endian 255-bit value < p = 2^255 - 19.
inline int fe_unpack_strict(Fe r, const uint8_t in[32]) {
    // Compare 255-bit value against 0x7fff...ffed (bit 255 masked by caller).
    uint8_t tmp[32];
    std::memcpy(tmp, in, 32);
    tmp[31] &= 0x7Fu;
    int64_t val_ge_p = 1;
    // Check if tmp == 0x7fff...ffed..ffff.
    if (tmp[31] == 0x7Fu) {
        bool all_ff = true;
        for (int i = 1; i < 31; ++i) {
            if (tmp[i] != 0xFFu) { all_ff = false; break; }
        }
        if (all_ff && tmp[0] >= 0xEDu) val_ge_p = 0;
    }
    for (int i = 0; i < 16; ++i) {
        r[i] = int64_t(tmp[2 * i]) + (int64_t(tmp[2 * i + 1]) << 8);
    }
    return int(val_ge_p);
}

inline int fe_is_zero(const Fe a) {
    uint8_t b[32];
    fe_pack(b, a);
    uint8_t acc = 0;
    for (int i = 0; i < 32; ++i) acc |= b[i];
    return acc == 0 ? 1 : 0;
}

inline int fe_parity(const Fe a) {
    uint8_t b[32];
    fe_pack(b, a);
    return b[0] & 1;
}

inline int fe_equal(const Fe a, const Fe b) {
    uint8_t pa[32], pb[32];
    fe_pack(pa, a);
    fe_pack(pb, b);
    uint8_t diff = 0;
    for (int i = 0; i < 32; ++i) diff |= uint8_t(pa[i] ^ pb[i]);
    return diff == 0 ? 1 : 0;
}

inline void fe_inv(Fe r, const Fe z) {
    Fe c;
    fe_set(c, z);
    for (int a = 253; a >= 0; --a) {
        fe_sq(c, c);
        if (a != 2 && a != 4) fe_mul(c, c, z);
    }
    fe_set(r, c);
}

inline void fe_pow2523(Fe r, const Fe z) {
    Fe c;
    fe_set(c, z);
    for (int a = 250; a >= 0; --a) {
        fe_sq(c, c);
        if (a != 1) fe_mul(c, c, z);
    }
    fe_set(r, c);
}

}

#endif
