#include "exact_smc_ed25519.h"
#include "ed25519_fe.hpp"

#include <cstring>

namespace esmc_ed25519_internal {

void sha512(const uint8_t* data, size_t len, uint8_t out[64]);
void sha512_2(const uint8_t* a, size_t alen, const uint8_t* b, size_t blen, uint8_t out[64]);
void sha512_3(const uint8_t* a, size_t alen, const uint8_t* b, size_t blen,
              const uint8_t* c, size_t clen, uint8_t out[64]);

namespace {

// Group order L = 2^252 + 27742317777372353535851937790883648493 (little-endian).
constexpr uint8_t kOrderL[32] = {
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58,
    0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10
};

struct Point { Fe x, y, z, t; };

struct Constants {
    Fe d, d2, sqrtm1;
    Point base;
    Constants() {
        Fe num, den, inv_den;
        fe_set_int(num, -121665);
        fe_set_int(den, 121666);
        fe_inv(inv_den, den);
        fe_mul(d, num, inv_den);
        fe_add(d2, d, d);

        // sqrt(-1) = 2^((p-1)/4) mod p.
        Fe two, e;
        fe_set_int(two, 2);
        fe_pow2523(e, two);
        fe_sq(sqrtm1, e);
        fe_mul(sqrtm1, sqrtm1, two); // 2^(2^253 - 5) = 2^((p-1)/4)

        // Base point By = 4/5 mod p, Bx = positive (even) root of (By^2 - 1)/(d*By^2 + 1).
        Fe four, five, inv5, by, by2, one, u, v, v3, v7, x, check;
        fe_set_int(four, 4); fe_set_int(five, 5); fe_set_int(one, 1);
        fe_inv(inv5, five);
        fe_mul(by, four, inv5);
        fe_sq(by2, by);
        fe_sub(u, by2, one);
        fe_mul(v, d, by2);
        fe_add(v, v, one);
        fe_sq(v3, v); fe_mul(v3, v3, v);
        fe_sq(v7, v3); fe_mul(v7, v7, v);
        fe_mul(x, u, v7);
        fe_pow2523(x, x);
        fe_mul(x, x, u);
        fe_mul(x, x, v3);
        fe_sq(check, x); fe_mul(check, check, v);
        if (!fe_equal(check, u)) fe_mul(x, x, sqrtm1);
        if (fe_parity(x) != 0) fe_neg(x, x);
        fe_set(base.x, x);
        fe_set(base.y, by);
        fe_set_int(base.z, 1);
        fe_mul(base.t, base.x, base.y);
    }
};

const Constants& K() {
    static const Constants c;
    return c;
}

// Extended twisted Edwards addition (RFC 8032 Section 5.1.4).
void pt_add(Point& r, const Point& p, const Point& q) {
    Fe a, b, c, dd, e, f, g, h, t;
    fe_sub(a, p.y, p.x); fe_sub(t, q.y, q.x); fe_mul(a, a, t);
    fe_add(b, p.x, p.y); fe_add(t, q.x, q.y); fe_mul(b, b, t);
    fe_mul(c, p.t, q.t); fe_mul(c, c, K().d2);
    fe_mul(dd, p.z, q.z); fe_add(dd, dd, dd);
    fe_sub(e, b, a);
    fe_sub(f, dd, c);
    fe_add(g, dd, c);
    fe_add(h, b, a);
    fe_mul(r.x, e, f);
    fe_mul(r.y, g, h);
    fe_mul(r.z, f, g);
    fe_mul(r.t, e, h);
}

void pt_cswap(Point& p, Point& q, int b) {
    fe_cswap(p.x, q.x, b); fe_cswap(p.y, q.y, b);
    fe_cswap(p.z, q.z, b); fe_cswap(p.t, q.t, b);
}

void pt_scalarmult(Point& r, const Point& p, const uint8_t s[32]) {
    Point q;
    fe_set(q.x, p.x); fe_set(q.y, p.y); fe_set(q.z, p.z); fe_set(q.t, p.t);
    fe_set_int(r.x, 0); fe_set_int(r.y, 1); fe_set_int(r.z, 1); fe_set_int(r.t, 0);
    for (int i = 255; i >= 0; --i) {
        const int b = (s[i >> 3] >> (i & 7)) & 1;
        pt_cswap(r, q, b);
        pt_add(q, q, r);
        pt_add(r, r, r);
        pt_cswap(r, q, b);
    }
}

void pt_pack(uint8_t out[32], const Point& p) {
    Fe zi, x, y;
    fe_inv(zi, p.z);
    fe_mul(x, p.x, zi);
    fe_mul(y, p.y, zi);
    fe_pack(out, y);
    out[31] ^= uint8_t(fe_parity(x) << 7);
}

// Strict RFC 8032 Section 5.1.3 point decompression.
int pt_unpack_strict(Point& r, const uint8_t s[32]) {
    const int sign = (s[31] >> 7) & 1;
    if (!fe_unpack_strict(r.y, s)) return 0;
    Fe y2, one, u, v, v3, v7, check, neg_u;
    fe_set_int(one, 1);
    fe_sq(y2, r.y);
    fe_sub(u, y2, one);
    fe_mul(v, K().d, y2);
    fe_add(v, v, one);
    fe_sq(v3, v); fe_mul(v3, v3, v);
    fe_sq(v7, v3); fe_mul(v7, v7, v);
    fe_mul(r.x, u, v7);
    fe_pow2523(r.x, r.x);
    fe_mul(r.x, r.x, u);
    fe_mul(r.x, r.x, v3);
    fe_sq(check, r.x); fe_mul(check, check, v);
    fe_neg(neg_u, u);
    if (!fe_equal(check, u)) {
        if (!fe_equal(check, neg_u)) return 0;
        fe_mul(r.x, r.x, K().sqrtm1);
    }
    if (fe_is_zero(r.x) && sign == 1) return 0;
    if (fe_parity(r.x) != sign) fe_neg(r.x, r.x);
    fe_set_int(r.z, 1);
    fe_mul(r.t, r.x, r.y);
    return 1;
}

int scalar_lt_L(const uint8_t s[32]) {
    for (int i = 31; i >= 0; --i) {
        if (s[i] < kOrderL[i]) return 1;
        if (s[i] > kOrderL[i]) return 0;
    }
    return 0;
}

// Constant-time reduction of 64-byte little-endian integer mod L.
void modL(uint8_t out[32], const uint8_t in[64]) {
    int64_t x[64];
    for (int i = 0; i < 64; ++i) x[i] = int64_t(in[i]);
    for (int i = 63; i >= 32; --i) {
        int64_t carry = 0;
        for (int j = i - 32, k = i - 12; j < k; ++j) {
            x[j] += carry - 16 * x[i] * int64_t(kOrderL[j - (i - 32)]);
            carry = (x[j] + 128) >> 8;
            x[j] -= carry * 256;
        }
        x[i - 12] += carry;
        x[i] = 0;
    }
    int64_t carry = 0;
    for (int j = 0; j < 32; ++j) {
        x[j] += carry - (x[31] >> 4) * int64_t(kOrderL[j]);
        carry = x[j] >> 8;
        x[j] &= 255;
    }
    for (int j = 0; j < 32; ++j) x[j] -= carry * int64_t(kOrderL[j]);
    for (int i = 0; i < 32; ++i) {
        x[i + 1] += x[i] >> 8;
        out[i] = uint8_t(x[i] & 255);
    }
}

void scalar_add_mul_modL(uint8_t out[32], const uint8_t r[32], const uint8_t k[32], const uint8_t a[32]) {
    uint64_t t[64]{};
    for (int i = 0; i < 32; ++i) t[i] = r[i];
    for (int i = 0; i < 32; ++i) {
        for (int j = 0; j < 32; ++j) t[i + j] += uint64_t(k[i]) * uint64_t(a[j]);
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

int ct_eq32(const uint8_t a[32], const uint8_t b[32]) {
    volatile uint8_t diff = 0;
    for (int i = 0; i < 32; ++i) diff = uint8_t(diff | uint8_t(a[i] ^ b[i]));
    return diff == 0 ? 1 : 0;
}

}

}

extern "C" esmc_status_t esmc_ed25519_keypair(
    const uint8_t seed[32], uint8_t out_pk[32], uint8_t out_sk[64]) {
    if (!seed || !out_pk || !out_sk) return ESMC_ERR_INVALID_ARG;
    using namespace esmc_ed25519_internal;
    uint8_t h[64];
    sha512(seed, 32, h);
    h[0] &= 248u; h[31] &= 127u; h[31] |= 64u;
    Point A;
    pt_scalarmult(A, K().base, h);
    pt_pack(out_pk, A);
    std::memcpy(out_sk, seed, 32);
    std::memcpy(out_sk + 32, out_pk, 32);
    return ESMC_OK;
}

extern "C" esmc_status_t esmc_ed25519_sign(
    const uint8_t* msg, size_t msg_len, const uint8_t sk[64], uint8_t out_sig[64]) {
    if (!sk || !out_sig || (msg_len > 0 && !msg)) return ESMC_ERR_INVALID_ARG;
    using namespace esmc_ed25519_internal;
    uint8_t h[64], r_wide[64], r[32], k_wide[64], k[32];
    sha512(sk, 32, h);
    h[0] &= 248u; h[31] &= 127u; h[31] |= 64u;
    sha512_2(h + 32, 32, msg, msg_len, r_wide);
    modL(r, r_wide);
    Point R;
    pt_scalarmult(R, K().base, r);
    pt_pack(out_sig, R);
    sha512_3(out_sig, 32, sk + 32, 32, msg, msg_len, k_wide);
    modL(k, k_wide);
    scalar_add_mul_modL(out_sig + 32, r, k, h);
    return ESMC_OK;
}

extern "C" int esmc_ed25519_verify(
    const uint8_t* msg, size_t msg_len, const uint8_t pk[32], const uint8_t sig[64]) {
    if (!pk || !sig || (msg_len > 0 && !msg)) return 0;
    using namespace esmc_ed25519_internal;
    if (!scalar_lt_L(sig + 32)) return 0;
    Point A, R_check, SB, kA, neg_kA, R_comp;
    if (!pt_unpack_strict(A, pk)) return 0;
    if (!pt_unpack_strict(R_check, sig)) return 0;
    uint8_t k_wide[64], k[32], packed_r[32];
    sha512_3(sig, 32, pk, 32, msg, msg_len, k_wide);
    modL(k, k_wide);
    pt_scalarmult(SB, K().base, sig + 32);
    pt_scalarmult(kA, A, k);
    // R' = [S]B - [k]A
    fe_neg(neg_kA.x, kA.x); fe_set(neg_kA.y, kA.y);
    fe_set(neg_kA.z, kA.z); fe_neg(neg_kA.t, kA.t);
    pt_add(R_comp, SB, neg_kA);
    pt_pack(packed_r, R_comp);
    return ct_eq32(packed_r, sig);
}
