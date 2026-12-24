#ifndef EXACT_SMC_ED25519_INTERNAL_HPP
#define EXACT_SMC_ED25519_INTERNAL_HPP

#include "ed25519_fe.hpp"

#include <cstddef>
#include <cstdint>

namespace esmc_ed25519_internal {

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
    // Signed 4-bit window table: base_table[i][j] = (j + 1) * 16^i * B (i=0..63, j=0..7).
    Point base_table[64][8];
    Constants();
};

const Constants& K();

void sha512(const uint8_t* data, size_t len, uint8_t out[64]);
void sha512_2(const uint8_t* a, size_t alen, const uint8_t* b, size_t blen, uint8_t out[64]);
void sha512_3(const uint8_t* a, size_t alen, const uint8_t* b, size_t blen,
              const uint8_t* c, size_t clen, uint8_t out[64]);

void pt_identity(Point& r);
void pt_copy(Point& r, const Point& a);
void pt_neg(Point& r, const Point& a);
void pt_add(Point& r, const Point& p, const Point& q);
void pt_dbl(Point& r, const Point& p);
void pt_cswap(Point& p, Point& q, int b);
void pt_scalarmult(Point& r, const Point& p, const uint8_t s[32]);
void pt_scalarmult_base(Point& r, const uint8_t s[32]);
void pt_double_scalarmult_vartime(Point& r, const uint8_t s[32], const Point& A, const uint8_t k[32]);
void pt_pack(uint8_t out[32], const Point& p);
int pt_unpack_strict(Point& r, const uint8_t s[32]);

int scalar_lt_L(const uint8_t s[32]);
void modL(uint8_t out[32], const uint8_t in[64]);
void scalar_add_mul_modL(uint8_t out[32], const uint8_t r[32], const uint8_t k[32], const uint8_t a[32]);
int ct_eq32(const uint8_t a[32], const uint8_t b[32]);

}

#endif
