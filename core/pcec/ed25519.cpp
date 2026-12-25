#include "exact_smc_ed25519.h"
#include "ed25519_internal.hpp"

#include <cstring>

namespace esmc_ed25519_internal {

static void pt_add_d2(Point& r, const Point& p, const Point& q, const Fe d2) {
    Fe a, b, c, dd, e, f, g, h, t;
    fe_sub(a, p.y, p.x); fe_sub(t, q.y, q.x); fe_mul(a, a, t);
    fe_add(b, p.x, p.y); fe_add(t, q.x, q.y); fe_mul(b, b, t);
    fe_mul(c, p.t, q.t); fe_mul(c, c, d2);
    fe_mul(dd, p.z, q.z); fe_add(dd, dd, dd);
    fe_sub(e, b, a); fe_sub(f, dd, c); fe_add(g, dd, c); fe_add(h, b, a);
    fe_mul(r.x, e, f); fe_mul(r.y, g, h); fe_mul(r.z, f, g); fe_mul(r.t, e, h);
}

Constants::Constants() {
    Fe num, den, inv_den;
    fe_set_int(num, -121665); fe_set_int(den, 121666);
    fe_inv(inv_den, den); fe_mul(d, num, inv_den); fe_add(d2, d, d);

    Fe two, e; fe_set_int(two, 2); fe_pow2523(e, two);
    fe_sq(sqrtm1, e); fe_mul(sqrtm1, sqrtm1, two);

    Fe four, five, inv5, by, by2, one, u, v, v3, v7, x, check;
    fe_set_int(four, 4); fe_set_int(five, 5); fe_set_int(one, 1);
    fe_inv(inv5, five); fe_mul(by, four, inv5); fe_sq(by2, by);
    fe_sub(u, by2, one); fe_mul(v, d, by2); fe_add(v, v, one);
    fe_sq(v3, v); fe_mul(v3, v3, v); fe_sq(v7, v3); fe_mul(v7, v7, v);
    fe_mul(x, u, v7); fe_pow2523(x, x); fe_mul(x, x, u); fe_mul(x, x, v3);
    fe_sq(check, x); fe_mul(check, check, v);
    if (!fe_equal(check, u)) fe_mul(x, x, sqrtm1);
    if (fe_parity(x) != 0) fe_neg(x, x);
    fe_set(base.x, x); fe_set(base.y, by); fe_set_int(base.z, 1); fe_mul(base.t, base.x, base.y);

    // Build signed 4-bit window table: base_table[i][j] = (j + 1) * 16^i * B.
    Point cur;
    pt_copy(cur, base);
    for (int i = 0; i < 64; ++i) {
        pt_copy(base_table[i][0], cur);
        for (int j = 1; j < 8; ++j) pt_add_d2(base_table[i][j], base_table[i][j - 1], cur, d2);
        pt_dbl(cur, cur); pt_dbl(cur, cur); pt_dbl(cur, cur); pt_dbl(cur, cur);
    }
}

const Constants& K() { static const Constants c; return c; }

void pt_identity(Point& r) {
    fe_set_int(r.x, 0); fe_set_int(r.y, 1); fe_set_int(r.z, 1); fe_set_int(r.t, 0);
}

void pt_copy(Point& r, const Point& a) {
    fe_set(r.x, a.x); fe_set(r.y, a.y); fe_set(r.z, a.z); fe_set(r.t, a.t);
}

void pt_neg(Point& r, const Point& a) {
    fe_neg(r.x, a.x); fe_set(r.y, a.y); fe_set(r.z, a.z); fe_neg(r.t, a.t);
}

void pt_add(Point& r, const Point& p, const Point& q) {
    pt_add_d2(r, p, q, K().d2);
}

void pt_dbl(Point& r, const Point& p) {
    Fe a, b, c, d, e, f, g, h, t;
    fe_sq(a, p.x); fe_sq(b, p.y); fe_sq(c, p.z); fe_add(c, c, c);
    fe_neg(d, a);
    fe_add(t, p.x, p.y); fe_sq(e, t); fe_sub(e, e, a); fe_sub(e, e, b);
    fe_add(g, d, b); fe_sub(f, g, c); fe_sub(h, d, b);
    fe_mul(r.x, e, f); fe_mul(r.y, g, h); fe_mul(r.z, f, g); fe_mul(r.t, e, h);
}

void pt_cswap(Point& p, Point& q, int b) {
    fe_cswap(p.x, q.x, b); fe_cswap(p.y, q.y, b); fe_cswap(p.z, q.z, b); fe_cswap(p.t, q.t, b);
}

static void pt_cmov(Point& r, const Point& a, int b) {
    const int bit = b & 1;
    Point tmp; pt_copy(tmp, a);
    fe_cswap(r.x, tmp.x, bit); fe_cswap(r.y, tmp.y, bit);
    fe_cswap(r.z, tmp.z, bit); fe_cswap(r.t, tmp.t, bit);
}

void pt_scalarmult(Point& r, const Point& p, const uint8_t s[32]) {
    Point q; pt_copy(q, p); pt_identity(r);
    for (int i = 255; i >= 0; --i) {
        const int b = (s[i >> 3] >> (i & 7)) & 1;
        pt_cswap(r, q, b); pt_add(q, q, r); pt_dbl(r, r); pt_cswap(r, q, b);
    }
}

void pt_scalarmult_base(Point& r, const uint8_t s[32]) {
    int8_t e[64];
    for (int i = 0; i < 32; ++i) { e[2 * i] = int8_t(s[i] & 15u); e[2 * i + 1] = int8_t((s[i] >> 4) & 15u); }
    int8_t carry = 0;
    for (int i = 0; i < 63; ++i) {
        e[i] = int8_t(e[i] + carry);
        carry = int8_t((e[i] + 8) >> 4);
        e[i] = int8_t(e[i] - (carry << 4));
    }
    e[63] = int8_t(e[63] + carry);
    pt_identity(r);
    for (int i = 0; i < 64; ++i) {
        const int8_t ei = e[i];
        const int neg = (ei < 0) ? 1 : 0;
        const int mag = neg ? -ei : ei;
        Point sel; pt_identity(sel);
        for (int j = 0; j < 8; ++j) pt_cmov(sel, K().base_table[i][j], mag == (j + 1));
        if (mag == 0) continue;
        Point neg_sel; pt_neg(neg_sel, sel);
        pt_cmov(sel, neg_sel, neg);
        pt_add(r, r, sel);
    }
}

// Variable-time Straus/Shamir double-scalar mult: R = [s]B + [k](-A) (for public verification).
void pt_double_scalarmult_vartime(Point& r, const uint8_t s[32], const Point& A, const uint8_t k[32]) {
    Point negA; pt_neg(negA, A);
    Point T[4];
    pt_identity(T[0]); pt_copy(T[1], K().base); pt_copy(T[2], negA); pt_add(T[3], K().base, negA);
    pt_identity(r);
    for (int i = 255; i >= 0; --i) {
        pt_dbl(r, r);
        const int bs = (s[i >> 3] >> (i & 7)) & 1;
        const int bk = (k[i >> 3] >> (i & 7)) & 1;
        const int idx = bs | (bk << 1);
        if (idx != 0) pt_add(r, r, T[idx]);
    }
}

void pt_pack(uint8_t out[32], const Point& p) {
    Fe zi, x, y; fe_inv(zi, p.z); fe_mul(x, p.x, zi); fe_mul(y, p.y, zi);
    fe_pack(out, y); out[31] ^= uint8_t(fe_parity(x) << 7);
}

int pt_unpack_strict(Point& r, const uint8_t s[32]) {
    const int sign = (s[31] >> 7) & 1;
    if (!fe_unpack_strict(r.y, s)) return 0;
    Fe y2, one, u, v, v3, v7, check, neg_u;
    fe_set_int(one, 1); fe_sq(y2, r.y); fe_sub(u, y2, one);
    fe_mul(v, K().d, y2); fe_add(v, v, one);
    fe_sq(v3, v); fe_mul(v3, v3, v); fe_sq(v7, v3); fe_mul(v7, v7, v);
    fe_mul(r.x, u, v7); fe_pow2523(r.x, r.x); fe_mul(r.x, r.x, u); fe_mul(r.x, r.x, v3);
    fe_sq(check, r.x); fe_mul(check, check, v); fe_neg(neg_u, u);
    if (!fe_equal(check, u)) { if (!fe_equal(check, neg_u)) return 0; fe_mul(r.x, r.x, K().sqrtm1); }
    if (fe_is_zero(r.x) && sign == 1) return 0;
    if (fe_parity(r.x) != sign) fe_neg(r.x, r.x);
    fe_set_int(r.z, 1); fe_mul(r.t, r.x, r.y);
    /* Reject all 8 small-order Curve25519 torsion points: [8]P == O iff torsion. */
    Point t8; pt_dbl(t8, r); pt_dbl(t8, t8); pt_dbl(t8, t8);
    if (fe_is_zero(t8.x) && fe_equal(t8.y, t8.z)) return 0;
    return 1;
}

int scalar_lt_L(const uint8_t s[32]) {
    for (int i = 31; i >= 0; --i) {
        if (s[i] < kOrderL[i]) return 1;
        if (s[i] > kOrderL[i]) return 0;
    }
    return 0;
}

void modL(uint8_t out[32], const uint8_t in[64]) {
    int64_t x[64];
    for (int i = 0; i < 64; ++i) x[i] = int64_t(in[i]);
    for (int i = 63; i >= 32; --i) {
        int64_t carry = 0;
        for (int j = i - 32, k = i - 12; j < k; ++j) {
            x[j] += carry - 16 * x[i] * int64_t(kOrderL[j - (i - 32)]);
            carry = (x[j] + 128) >> 8; x[j] -= carry * 256;
        }
        x[i - 12] += carry; x[i] = 0;
    }
    int64_t carry = 0;
    for (int j = 0; j < 32; ++j) {
        x[j] += carry - (x[31] >> 4) * int64_t(kOrderL[j]);
        carry = x[j] >> 8; x[j] &= 255;
    }
    for (int j = 0; j < 32; ++j) x[j] -= carry * int64_t(kOrderL[j]);
    for (int i = 0; i < 32; ++i) { x[i + 1] += x[i] >> 8; out[i] = uint8_t(x[i] & 255); }
}

void scalar_add_mul_modL(uint8_t out[32], const uint8_t r[32], const uint8_t k[32], const uint8_t a[32]) {
    uint64_t t[64]{};
    for (int i = 0; i < 32; ++i) t[i] = r[i];
    for (int i = 0; i < 32; ++i) for (int j = 0; j < 32; ++j) t[i + j] += uint64_t(k[i]) * uint64_t(a[j]);
    uint8_t wide[64]; uint64_t carry = 0;
    for (int i = 0; i < 64; ++i) { const uint64_t v = t[i] + carry; wide[i] = uint8_t(v & 0xFFu); carry = v >> 8; }
    modL(out, wide);
}

int ct_eq32(const uint8_t a[32], const uint8_t b[32]) {
    volatile uint8_t diff = 0;
    for (int i = 0; i < 32; ++i) diff = uint8_t(diff | uint8_t(a[i] ^ b[i]));
    return diff == 0 ? 1 : 0;
}

}

extern "C" esmc_status_t esmc_ed25519_keypair(
    const uint8_t seed[32], uint8_t out_pk[32], uint8_t out_sk[64]) {
    if (!seed || !out_pk || !out_sk) return ESMC_ERR_INVALID_ARG;
    using namespace esmc_ed25519_internal;
    uint8_t h[64]; sha512(seed, 32, h);
    h[0] &= 248u; h[31] &= 127u; h[31] |= 64u;
    Point A; pt_scalarmult_base(A, h); pt_pack(out_pk, A);
    std::memcpy(out_sk, seed, 32); std::memcpy(out_sk + 32, out_pk, 32);
    return ESMC_OK;
}

extern "C" void esmc_ed25519_zeroize(void* buf, size_t len) {
    if (!buf || len == 0) return;
    volatile uint8_t* p = static_cast<volatile uint8_t*>(buf);
    for (size_t i = 0; i < len; ++i) p[i] = 0u;
    asm volatile("" : : "r"(buf) : "memory");
}

extern "C" esmc_status_t esmc_ed25519_sign(
    const uint8_t* msg, size_t msg_len, const uint8_t sk[64], uint8_t out_sig[64]) {
    if (!sk || !out_sig || (msg_len > 0 && !msg)) return ESMC_ERR_INVALID_ARG;
    using namespace esmc_ed25519_internal;
    uint8_t h[64], r_wide[64], r[32], k_wide[64], k[32];
    sha512(sk, 32, h); h[0] &= 248u; h[31] &= 127u; h[31] |= 64u;
    sha512_2(h + 32, 32, msg, msg_len, r_wide); modL(r, r_wide);
    Point R; pt_scalarmult_base(R, r); pt_pack(out_sig, R);
    sha512_3(out_sig, 32, sk + 32, 32, msg, msg_len, k_wide); modL(k, k_wide);
    scalar_add_mul_modL(out_sig + 32, r, k, h);
    esmc_ed25519_zeroize(h, sizeof(h));
    esmc_ed25519_zeroize(r_wide, sizeof(r_wide));
    esmc_ed25519_zeroize(r, sizeof(r));
    return ESMC_OK;
}

extern "C" int esmc_ed25519_verify(
    const uint8_t* msg, size_t msg_len, const uint8_t pk[32], const uint8_t sig[64]) {
    if (!pk || !sig || (msg_len > 0 && !msg)) return 0;
    using namespace esmc_ed25519_internal;
    if (!scalar_lt_L(sig + 32)) return 0;
    Point A, R_check, R_comp;
    if (!pt_unpack_strict(A, pk) || !pt_unpack_strict(R_check, sig)) return 0;
    uint8_t k_wide[64], k[32], packed_r[32];
    sha512_3(sig, 32, pk, 32, msg, msg_len, k_wide); modL(k, k_wide);
    pt_double_scalarmult_vartime(R_comp, sig + 32, A, k);
    pt_pack(packed_r, R_comp);
    return ct_eq32(packed_r, sig);
}
