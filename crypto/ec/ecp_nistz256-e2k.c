/*
 * Copyright 2026 The OpenSSL Project Authors. All Rights Reserved.
 *
 * Licensed under the Apache License 2.0 (the "License").  You may not use
 * this file except in compliance with the License.  You can obtain a copy
 * in the file LICENSE in the source distribution or at
 * https://www.openssl.org/source/license.html
 */

/*
 * P-256 field arithmetic and point operations for ecp_nistz256.c, in C with
 * unsigned __int128, for Elbrus (e2k), which has no assembly backend: on a
 * wide in-order VLIW machine the compiler schedules straight-line C well,
 * as long as the field operations are inlined into the point formulae.
 *
 * Montgomery representation with R = 2^256, four 64-bit limbs at the
 * interface, with the same "fully reduced in, fully reduced out" contract
 * as the assembly modules.  Multiplications and the point formulae work in
 * carry-free 5 x 52-bit limbs (see below), as do the multiplications
 * modulo the group order.  Constant-time: no secret-dependent branches or
 * memory indices; table lookups scan the whole table.
 */

#include <string.h>
#include <stdint.h>
#include <openssl/bn.h>

#if !defined(__SIZEOF_INT128__) || !defined(SIXTY_FOUR_BIT_LONG)
#error "ecp_nistz256-e2k.c needs unsigned __int128 and a 64-bit BN_ULONG"
#endif

typedef BN_ULONG u64; /* 64 bits, see above */
typedef unsigned __int128 u128;

#define P256_LIMBS 4

typedef struct {
    BN_ULONG X[P256_LIMBS];
    BN_ULONG Y[P256_LIMBS];
    BN_ULONG Z[P256_LIMBS];
} P256_POINT;

typedef struct {
    BN_ULONG X[P256_LIMBS];
    BN_ULONG Y[P256_LIMBS];
} P256_POINT_AFFINE;

#define FE_INLINE static inline __attribute__((always_inline))

#define P0 0xffffffffffffffffULL
#define P1 0x00000000ffffffffULL
#define P3 0xffffffff00000001ULL

/* r = t - p if t >= p else t; t = (t4:t3:t2:t1:t0) < 2p */
FE_INLINE void fe_final(u64 r[4], u64 t0, u64 t1, u64 t2, u64 t3, u64 t4)
{
    u128 d;
    u64 s0, s1, s2, s3, b, m;

    d = (u128)t0 - P0;
    s0 = (u64)d;
    b = (u64)(d >> 64) & 1;
    d = (u128)t1 - P1 - b;
    s1 = (u64)d;
    b = (u64)(d >> 64) & 1;
    d = (u128)t2 - b;
    s2 = (u64)d;
    b = (u64)(d >> 64) & 1;
    d = (u128)t3 - P3 - b;
    s3 = (u64)d;
    b = (u64)(d >> 64) & 1;
    b = (u64)(((u128)t4 - b) >> 64) & 1; /* 1 if t < p */
    m = 0 - b;
    r[0] = (t0 & m) | (s0 & ~m);
    r[1] = (t1 & m) | (s1 & ~m);
    r[2] = (t2 & m) | (s2 & ~m);
    r[3] = (t3 & m) | (s3 & ~m);
}

/*
 * One Montgomery reduction step: m = w0 (-p^-1 mod 2^64 = 1), add m*p
 * shifted so that w0 becomes zero.  m*p0 + w0 = m*2^64 and m*p1 + m =
 * m*2^32, so only m*p3 needs the multiplier.  k is the carry into w4 on
 * entry and the carry out of w4 on exit; the next step adds it to its own
 * w4, the next word up.
 */
#define RED(m, w1, w2, w3, w4, k)                         \
    do {                                                  \
        u128 _x;                                          \
        _x = (u128)w1 + ((m) << 32);                      \
        w1 = (u64)_x;                                     \
        _x = (u128)w2 + ((m) >> 32) + (u64)(_x >> 64);    \
        w2 = (u64)_x;                                     \
        _x = (u128)w3 + (u128)(m) * P3 + (u64)(_x >> 64); \
        w3 = (u64)_x;                                     \
        _x = (u128)w4 + (u64)(_x >> 64) + k;              \
        w4 = (u64)_x;                                     \
        k = (u64)(_x >> 64);                              \
    } while (0)

/* 3-word column accumulator += x*y */
#define MULADD(c0, c1, c2, x, y)                           \
    do {                                                   \
        u128 _p = (u128)(x) * (y);                         \
        u128 _s = (u128)c0 + (u64)_p;                      \
        c0 = (u64)_s;                                      \
        _s = (u128)c1 + (u64)(_p >> 64) + (u64)(_s >> 64); \
        c1 = (u64)_s;                                      \
        c2 += (u64)(_s >> 64);                             \
    } while (0)

#define SHIFTCOL(t, c0, c1, c2) \
    do {                        \
        t = c0;                 \
        c0 = c1;                \
        c1 = c2;                \
        c2 = 0;                 \
    } while (0)

FE_INLINE void fe_reduce8(u64 r[4], u64 t0, u64 t1, u64 t2, u64 t3,
    u64 t4, u64 t5, u64 t6, u64 t7)
{
    u64 k = 0;

    RED(t0, t1, t2, t3, t4, k);
    RED(t1, t2, t3, t4, t5, k);
    RED(t2, t3, t4, t5, t6, k);
    RED(t3, t4, t5, t6, t7, k);
    fe_final(r, t4, t5, t6, t7, k);
}

FE_INLINE void fe_mul(u64 r[4], const u64 a[4], const u64 b[4])
{
    u64 a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    u64 b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
    u64 t0, t1, t2, t3, t4, t5, t6, t7;
    u64 c0 = 0, c1 = 0, c2 = 0;

    MULADD(c0, c1, c2, a0, b0);
    SHIFTCOL(t0, c0, c1, c2);
    MULADD(c0, c1, c2, a0, b1);
    MULADD(c0, c1, c2, a1, b0);
    SHIFTCOL(t1, c0, c1, c2);
    MULADD(c0, c1, c2, a0, b2);
    MULADD(c0, c1, c2, a1, b1);
    MULADD(c0, c1, c2, a2, b0);
    SHIFTCOL(t2, c0, c1, c2);
    MULADD(c0, c1, c2, a0, b3);
    MULADD(c0, c1, c2, a1, b2);
    MULADD(c0, c1, c2, a2, b1);
    MULADD(c0, c1, c2, a3, b0);
    SHIFTCOL(t3, c0, c1, c2);
    MULADD(c0, c1, c2, a1, b3);
    MULADD(c0, c1, c2, a2, b2);
    MULADD(c0, c1, c2, a3, b1);
    SHIFTCOL(t4, c0, c1, c2);
    MULADD(c0, c1, c2, a2, b3);
    MULADD(c0, c1, c2, a3, b2);
    SHIFTCOL(t5, c0, c1, c2);
    MULADD(c0, c1, c2, a3, b3);
    t6 = c0;
    t7 = c1;
    fe_reduce8(r, t0, t1, t2, t3, t4, t5, t6, t7);
}

FE_INLINE void fe_add(u64 r[4], const u64 a[4], const u64 b[4])
{
    u128 x;
    u64 t0, t1, t2, t3;

    x = (u128)a[0] + b[0];
    t0 = (u64)x;
    x = (u128)a[1] + b[1] + (u64)(x >> 64);
    t1 = (u64)x;
    x = (u128)a[2] + b[2] + (u64)(x >> 64);
    t2 = (u64)x;
    x = (u128)a[3] + b[3] + (u64)(x >> 64);
    t3 = (u64)x;
    fe_final(r, t0, t1, t2, t3, (u64)(x >> 64));
}

FE_INLINE void fe_sub(u64 r[4], const u64 a[4], const u64 b[4])
{
    u128 d, x;
    u64 t0, t1, t2, t3, m;

    d = (u128)a[0] - b[0];
    t0 = (u64)d;
    d = (u128)a[1] - b[1] - ((u64)(d >> 64) & 1);
    t1 = (u64)d;
    d = (u128)a[2] - b[2] - ((u64)(d >> 64) & 1);
    t2 = (u64)d;
    d = (u128)a[3] - b[3] - ((u64)(d >> 64) & 1);
    t3 = (u64)d;
    m = 0 - ((u64)(d >> 64) & 1); /* borrow: add p back */
    x = (u128)t0 + (P0 & m);
    r[0] = (u64)x;
    x = (u128)t1 + (P1 & m) + (u64)(x >> 64);
    r[1] = (u64)x;
    x = (u128)t2 + (u64)(x >> 64);
    r[2] = (u64)x;
    r[3] = t3 + (P3 & m) + (u64)(x >> 64);
}

FE_INLINE void fe_div_by_2(u64 r[4], const u64 a[4])
{
    u128 x;
    u64 t0, t1, t2, t3, t4, m = 0 - (a[0] & 1);

    x = (u128)a[0] + (P0 & m);
    t0 = (u64)x;
    x = (u128)a[1] + (P1 & m) + (u64)(x >> 64);
    t1 = (u64)x;
    x = (u128)a[2] + (u64)(x >> 64);
    t2 = (u64)x;
    x = (u128)a[3] + (P3 & m) + (u64)(x >> 64);
    t3 = (u64)x;
    t4 = (u64)(x >> 64);
    r[0] = (t0 >> 1) | (t1 << 63);
    r[1] = (t1 >> 1) | (t2 << 63);
    r[2] = (t2 >> 1) | (t3 << 63);
    r[3] = (t3 >> 1) | (t4 << 63);
}

/* Exported interface expected by ecp_nistz256.c */

void ecp_nistz256_add(BN_ULONG res[P256_LIMBS], const BN_ULONG a[P256_LIMBS],
    const BN_ULONG b[P256_LIMBS])
{
    fe_add(res, a, b);
}

void ecp_nistz256_mul_by_2(BN_ULONG res[P256_LIMBS],
    const BN_ULONG a[P256_LIMBS])
{
    fe_add(res, a, a);
}

void ecp_nistz256_mul_by_3(BN_ULONG res[P256_LIMBS],
    const BN_ULONG a[P256_LIMBS])
{
    u64 t[4];

    fe_add(t, a, a);
    fe_add(res, t, a);
}

void ecp_nistz256_div_by_2(BN_ULONG res[P256_LIMBS],
    const BN_ULONG a[P256_LIMBS])
{
    fe_div_by_2(res, a);
}

void ecp_nistz256_sub(BN_ULONG res[P256_LIMBS], const BN_ULONG a[P256_LIMBS],
    const BN_ULONG b[P256_LIMBS])
{
    fe_sub(res, a, b);
}

void ecp_nistz256_neg(BN_ULONG res[P256_LIMBS], const BN_ULONG a[P256_LIMBS])
{
    static const u64 zero[4] = { 0, 0, 0, 0 };

    fe_sub(res, zero, a);
}

void ecp_nistz256_from_mont(BN_ULONG res[P256_LIMBS],
    const BN_ULONG in[P256_LIMBS])
{
    static const u64 one[4] = { 1, 0, 0, 0 };

    fe_mul(res, in, one);
}

void ecp_nistz256_to_mont(BN_ULONG res[P256_LIMBS],
    const BN_ULONG in[P256_LIMBS])
{
    /* 2^512 mod p */
    static const u64 RR[4] = {
        0x0000000000000003ULL, 0xfffffffbffffffffULL,
        0xfffffffffffffffeULL, 0x00000004fffffffdULL
    };

    fe_mul(res, in, RR);
}

/* Constant-time table access; idx 0 yields the all-zero point */

void ecp_nistz256_scatter_w5(P256_POINT *val, const P256_POINT *in_t, int idx)
{
    memcpy(&val[idx - 1], in_t, sizeof(P256_POINT));
}

void ecp_nistz256_gather_w5(P256_POINT *val, const P256_POINT *in_t, int idx)
{
    u64 acc[12] = { 0 };
    const u64 *p = (const u64 *)in_t;
    int i, j;

    for (i = 1; i <= 16; i++, p += 12) {
        u64 m = 0 - (((u64)(i ^ idx) - 1) >> 63);

        for (j = 0; j < 12; j++)
            acc[j] |= p[j] & m;
    }
    memcpy(val, acc, sizeof(acc));
}

void ecp_nistz256_scatter_w7(P256_POINT_AFFINE *val,
    const P256_POINT_AFFINE *in_t, int idx)
{
    memcpy(&val[idx], in_t, sizeof(P256_POINT_AFFINE));
}

void ecp_nistz256_gather_w7(P256_POINT_AFFINE *val,
    const P256_POINT_AFFINE *in_t, int idx)
{
    u64 acc[8] = { 0 };
    const u64 *p = (const u64 *)in_t;
    int i, j;

    for (i = 1; i <= 64; i++, p += 8) {
        u64 m = 0 - (((u64)(i ^ idx) - 1) >> 63);

        for (j = 0; j < 8; j++)
            acc[j] |= p[j] & m;
    }
    memcpy(val, acc, sizeof(acc));
}

/* Point operations: helpers */

static const u64 ONE_MONT[4] = {
    0x0000000000000001ULL, 0xffffffff00000000ULL,
    0xffffffffffffffffULL, 0x00000000fffffffeULL
};

FE_INLINE u64 is_zero_w(u64 in)
{
    in |= (0 - in);
    in = ~in;
    in >>= 63;
    return in;
}

FE_INLINE void copy_cond(u64 dst[4], const u64 src[4], u64 move)
{
    u64 mask1 = 0 - move;
    u64 mask2 = ~mask1;

    dst[0] = (src[0] & mask1) ^ (dst[0] & mask2);
    dst[1] = (src[1] & mask1) ^ (dst[1] & mask2);
    dst[2] = (src[2] & mask1) ^ (dst[2] & mask2);
    dst[3] = (src[3] & mask1) ^ (dst[3] & mask2);
}

/*
 * Carry-free 5 x 52-bit arithmetic for 256-bit Montgomery fields on e2k (and any 64-bit target
 * with a fast 64x64->128 multiplier).
 *
 * Why: lcc compiles "unsigned __int128" accumulation into addd + cmpbdb + merged chains (one
 * predicate round trip per carry), which leaves 1-3 operations per wide instruction.  Here a limb
 * product is split without any carry:
 *     S = sum of muld(x, y)                       (wraps mod 2^64)
 *     H = sum of umulhd(x << 8, y << 8)           = sum floor(x*y / 2^48), no wrap
 *     sum(x*y mod 2^48) = S - (H << 48)           (exact, the true value is < 5 * 2^48)
 * The split at bit 48 instead of 52 multiplies the product by 16, which turns the natural
 * Montgomery constant 2^260 of five 52-bit limbs into the 2^256 the callers use.
 *
 * Representation "tight": limbs 0..3 < 2^52 + 2^13, limb 4 < 2^48 + 2^23, value < 2^256 + 2^231.
 * Multiplier inputs may be loose: every limb < 2^54.5 (so that five high parts sum below 2^64).
 */
#define M52 0xfffffffffffffULL
#define M48 0xffffffffffffULL
static inline __attribute__((always_inline)) u64 mulhi(u64 a, u64 b) { return (u64)(((u128)a * b) >> 64); }

#define FE(a) u64 a##0, a##1, a##2, a##3, a##4
#define FE10(c) u64 c##0, c##1, c##2, c##3, c##4, c##5, c##6, c##7, c##8, c##9

/* c = 16 * a * b as ten loose columns of weight 2^(52k) */
#define PROD16(c, a, b)                                                                                              \
    do {                                                                                                             \
        const u64 x0_ = a##0, x1_ = a##1, x2_ = a##2, x3_ = a##3, x4_ = a##4;                                        \
        const u64 y0_ = b##0, y1_ = b##1, y2_ = b##2, y3_ = b##3, y4_ = b##4;                                        \
        const u64 p0_ = x0_ << 8, p1_ = x1_ << 8, p2_ = x2_ << 8, p3_ = x3_ << 8, p4_ = x4_ << 8;                    \
        const u64 q0_ = y0_ << 8, q1_ = y1_ << 8, q2_ = y2_ << 8, q3_ = y3_ << 8, q4_ = y4_ << 8;                    \
        const u64 S0_ = x0_ * y0_;                                                                                   \
        const u64 S1_ = x0_ * y1_ + x1_ * y0_;                                                                       \
        const u64 S2_ = (x0_ * y2_ + x1_ * y1_) + x2_ * y0_;                                                         \
        const u64 S3_ = (x0_ * y3_ + x1_ * y2_) + (x2_ * y1_ + x3_ * y0_);                                           \
        const u64 S4_ = (x0_ * y4_ + x1_ * y3_) + (x2_ * y2_ + x3_ * y1_) + x4_ * y0_;                               \
        const u64 S5_ = (x1_ * y4_ + x2_ * y3_) + (x3_ * y2_ + x4_ * y1_);                                           \
        const u64 S6_ = (x2_ * y4_ + x3_ * y3_) + x4_ * y2_;                                                         \
        const u64 S7_ = x3_ * y4_ + x4_ * y3_;                                                                       \
        const u64 S8_ = x4_ * y4_;                                                                                   \
        const u64 H0_ = mulhi(p0_, q0_);                                                                             \
        const u64 H1_ = mulhi(p0_, q1_) + mulhi(p1_, q0_);                                                           \
        const u64 H2_ = (mulhi(p0_, q2_) + mulhi(p1_, q1_)) + mulhi(p2_, q0_);                                       \
        const u64 H3_ = (mulhi(p0_, q3_) + mulhi(p1_, q2_)) + (mulhi(p2_, q1_) + mulhi(p3_, q0_));                   \
        const u64 H4_ = (mulhi(p0_, q4_) + mulhi(p1_, q3_)) + (mulhi(p2_, q2_) + mulhi(p3_, q1_)) + mulhi(p4_, q0_); \
        const u64 H5_ = (mulhi(p1_, q4_) + mulhi(p2_, q3_)) + (mulhi(p3_, q2_) + mulhi(p4_, q1_));                   \
        const u64 H6_ = (mulhi(p2_, q4_) + mulhi(p3_, q3_)) + mulhi(p4_, q2_);                                       \
        const u64 H7_ = mulhi(p3_, q4_) + mulhi(p4_, q3_);                                                           \
        const u64 H8_ = mulhi(p4_, q4_);                                                                             \
        c##0 = (S0_ << 4) - (H0_ << 52);                                                                             \
        c##1 = (S1_ << 4) - (H1_ << 52) + H0_;                                                                       \
        c##2 = (S2_ << 4) - (H2_ << 52) + H1_;                                                                       \
        c##3 = (S3_ << 4) - (H3_ << 52) + H2_;                                                                       \
        c##4 = (S4_ << 4) - (H4_ << 52) + H3_;                                                                       \
        c##5 = (S5_ << 4) - (H5_ << 52) + H4_;                                                                       \
        c##6 = (S6_ << 4) - (H6_ << 52) + H5_;                                                                       \
        c##7 = (S7_ << 4) - (H7_ << 52) + H6_;                                                                       \
        c##8 = (S8_ << 4) - (H8_ << 52) + H7_;                                                                       \
        c##9 = H8_;                                                                                                  \
    } while (0)

/* c = 16 * a * a: 15 products instead of 25 (the doubling is folded into the shifts) */
#define SQR16(c, a)                                                                               \
    do {                                                                                          \
        const u64 x0_ = a##0, x1_ = a##1, x2_ = a##2, x3_ = a##3, x4_ = a##4;                     \
        const u64 p0_ = x0_ << 8, p1_ = x1_ << 8, p2_ = x2_ << 8, p3_ = x3_ << 8, p4_ = x4_ << 8; \
        const u64 S0_ = x0_ * x0_, H0_ = mulhi(p0_, p0_);                                         \
        const u64 S1_ = x0_ * x1_, H1_ = mulhi(p0_, p1_); /* x2 */                                \
        const u64 S2_ = x0_ * x2_, H2_ = mulhi(p0_, p2_);                                         \
        const u64 T2_ = x1_ * x1_, G2_ = mulhi(p1_, p1_);                                         \
        const u64 S3_ = x0_ * x3_ + x1_ * x2_, H3_ = mulhi(p0_, p3_) + mulhi(p1_, p2_); /* x2 */  \
        const u64 S4_ = x0_ * x4_ + x1_ * x3_, H4_ = mulhi(p0_, p4_) + mulhi(p1_, p3_);           \
        const u64 T4_ = x2_ * x2_, G4_ = mulhi(p2_, p2_);                                         \
        const u64 S5_ = x1_ * x4_ + x2_ * x3_, H5_ = mulhi(p1_, p4_) + mulhi(p2_, p3_); /* x2 */  \
        const u64 S6_ = x2_ * x4_, H6_ = mulhi(p2_, p4_);                                         \
        const u64 T6_ = x3_ * x3_, G6_ = mulhi(p3_, p3_);                                         \
        const u64 S7_ = x3_ * x4_, H7_ = mulhi(p3_, p4_); /* x2 */                                \
        const u64 S8_ = x4_ * x4_, H8_ = mulhi(p4_, p4_);                                         \
        const u64 K1_ = H1_ << 1, K2_ = (H2_ << 1) + G2_, K3_ = H3_ << 1, K4_ = (H4_ << 1) + G4_; \
        const u64 K5_ = H5_ << 1, K6_ = (H6_ << 1) + G6_, K7_ = H7_ << 1;                         \
        c##0 = (S0_ << 4) - (H0_ << 52);                                                          \
        c##1 = (S1_ << 5) - (K1_ << 52) + H0_;                                                    \
        c##2 = (S2_ << 5) + (T2_ << 4) - (K2_ << 52) + K1_;                                       \
        c##3 = (S3_ << 5) - (K3_ << 52) + K2_;                                                    \
        c##4 = (S4_ << 5) + (T4_ << 4) - (K4_ << 52) + K3_;                                       \
        c##5 = (S5_ << 5) - (K5_ << 52) + K4_;                                                    \
        c##6 = (S6_ << 5) + (T6_ << 4) - (K6_ << 52) + K5_;                                       \
        c##7 = (S7_ << 5) - (K7_ << 52) + K6_;                                                    \
        c##8 = (S8_ << 4) - (H8_ << 52) + K7_;                                                    \
        c##9 = H8_;                                                                               \
    } while (0)

/*
 * Fold the part above 2^256 and take one parallel carry: r = (R - q * mod) tight, where
 * q = floor(top / 2^48) and D = 2^256 - mod (five non-negative limbs).  R limbs < 2^63.
 */
#define FOLD_CARRY(r, R0, R1, R2, R3, R4, D)                                                 \
    do {                                                                                     \
        const u64 t4_ = (R4) + ((R3) >> 52);                                                 \
        const u64 q_ = t4_ >> 48;                                                            \
        const u64 e0_ = (R0) + q_ * D##_0, e1_ = (R1) + q_ * D##_1, e2_ = (R2) + q_ * D##_2; \
        const u64 e3_ = ((R3) & M52) + q_ * D##_3, e4_ = (t4_ & M48) + q_ * D##_4;           \
        r##0 = e0_ & M52;                                                                    \
        r##1 = (e1_ & M52) + (e0_ >> 52);                                                    \
        r##2 = (e2_ & M52) + (e1_ >> 52);                                                    \
        r##3 = (e3_ & M52) + (e2_ >> 52);                                                    \
        r##4 = e4_ + (e3_ >> 52);                                                            \
    } while (0)

/* 4 x 64 canonical -> 5 x 52 */
#define FROM4(r, a)                                                       \
    do {                                                                  \
        const u64 a0_ = (a)[0], a1_ = (a)[1], a2_ = (a)[2], a3_ = (a)[3]; \
        r##0 = a0_ & M52;                                                 \
        r##1 = ((a0_ >> 52) | (a1_ << 12)) & M52;                         \
        r##2 = ((a1_ >> 40) | (a2_ << 24)) & M52;                         \
        r##3 = ((a2_ >> 28) | (a3_ << 36)) & M52;                         \
        r##4 = a3_ >> 16;                                                 \
    } while (0)

/*
 * tight (value < 2^256 + 2^231 < 2 * mod) -> canonical 4 x 64 in [0, mod).
 * Adding D = 2^256 - mod tests value >= mod: bit 256 of value + D.  One serial carry chain.
 */
#define TO4(out, a, D)                                                             \
    do {                                                                           \
        u64 v0_ = a##0, v1_ = a##1, v2_ = a##2, v3_ = a##3, v4_ = a##4;            \
        u64 w0_, w1_, w2_, w3_, w4_, k_;                                           \
        v1_ += v0_ >> 52;                                                          \
        v0_ &= M52;                                                                \
        v2_ += v1_ >> 52;                                                          \
        v1_ &= M52;                                                                \
        v3_ += v2_ >> 52;                                                          \
        v2_ &= M52;                                                                \
        v4_ += v3_ >> 52;                                                          \
        v3_ &= M52;                                                                \
        w0_ = v0_ + D##_0;                                                         \
        w1_ = v1_ + D##_1 + (w0_ >> 52);                                           \
        w0_ &= M52;                                                                \
        w2_ = v2_ + D##_2 + (w1_ >> 52);                                           \
        w1_ &= M52;                                                                \
        w3_ = v3_ + D##_3 + (w2_ >> 52);                                           \
        w2_ &= M52;                                                                \
        w4_ = v4_ + D##_4 + (w3_ >> 52);                                           \
        w3_ &= M52;                                                                \
        k_ = 0 - (w4_ >> 48); /* all ones if value >= mod: take w (minus 2^256) */ \
        w4_ &= M48;                                                                \
        v0_ ^= (v0_ ^ w0_) & k_;                                                   \
        v1_ ^= (v1_ ^ w1_) & k_;                                                   \
        v2_ ^= (v2_ ^ w2_) & k_;                                                   \
        v3_ ^= (v3_ ^ w3_) & k_;                                                   \
        v4_ ^= (v4_ ^ w4_) & k_;                                                   \
        (out)[0] = v0_ | (v1_ << 52);                                              \
        (out)[1] = (v1_ >> 12) | (v2_ << 40);                                      \
        (out)[2] = (v2_ >> 24) | (v3_ << 28);                                      \
        (out)[3] = (v3_ >> 36) | (v4_ << 16);                                      \
    } while (0)

/*
 * P-256 field in carry-free 5 x 52 limbs (see the notes above PROD16).
 * Values stay in the Montgomery domain of the callers (R = 2^256).
 *
 * Montgomery reduction, five steps of 52 bits.  p = -1 mod 2^96, so the
 * multiplier of a step is the low limb itself, and
 *     m * p = m * 2^96  +  m * 2^192  +  m * P4 * 2^208  -  m
 * with P4 = 2^48 - 2^16: three shifted copies and one real product.
 */
#define FLD_P4 0x0ffffffff0000ULL
#define FLD_D_0 0x0000000000001ULL
#define FLD_D_1 0xff00000000000ULL
#define FLD_D_2 0xfffffffffffffULL
#define FLD_D_3 0xfffefffffffffULL
#define FLD_D_4 0x000000000ffffULL
/* 2p and 4p with every limb lifted above the limbs of what is subtracted */
#define BIAS2P_0 0x2ffffffffffffeULL
#define BIAS2P_1 0x201ffffffffffdULL
#define BIAS2P_2 0x1ffffffffffffeULL
#define BIAS2P_3 0x20001ffffffffeULL
#define BIAS2P_4 0x1fffffffdfffeULL
#define BIAS4P_0 0x4ffffffffffffcULL
#define BIAS4P_1 0x403ffffffffffbULL
#define BIAS4P_2 0x3ffffffffffffcULL
#define BIAS4P_3 0x40003ffffffffcULL
#define BIAS4P_4 0x3fffffffbfffcULL

#define FLD_STEP(L0, L1, L2, L3, L4, L5)           \
    do {                                           \
        const u64 m_ = (L0) & M52;                 \
        L1 += ((L0) >> 52) + (((L0) << 44) & M52); \
        L2 += m_ >> 8;                             \
        L3 += (m_ << 36) & M52;                    \
        L4 += (m_ >> 16) + ((m_ * FLD_P4) & M52);  \
        L5 += mulhi(m_ << 12, FLD_P4);             \
    } while (0)

/* r (tight) = c / 2^260 mod p for ten loose columns */
#define FLD_RED(r, c)                                                   \
    do {                                                                \
        u64 l1_ = c##1, l2_ = c##2, l3_ = c##3, l4_ = c##4, l5_ = c##5; \
        u64 l6_ = c##6, l7_ = c##7, l8_ = c##8, l9_ = c##9;             \
        FLD_STEP(c##0, l1_, l2_, l3_, l4_, l5_);                        \
        FLD_STEP(l1_, l2_, l3_, l4_, l5_, l6_);                         \
        FLD_STEP(l2_, l3_, l4_, l5_, l6_, l7_);                         \
        FLD_STEP(l3_, l4_, l5_, l6_, l7_, l8_);                         \
        FLD_STEP(l4_, l5_, l6_, l7_, l8_, l9_);                         \
        FOLD_CARRY(r, l5_, l6_, l7_, l8_, l9_, FLD_D);                  \
    } while (0)

#define FMUL(r, a, b)     \
    do {                  \
        FE10(c_);         \
        PROD16(c_, a, b); \
        FLD_RED(r, c_);   \
    } while (0)
#define FSQR(r, a)      \
    do {                \
        FE10(c_);       \
        SQR16(c_, a);   \
        FLD_RED(r, c_); \
    } while (0)
#define FADD(r, a, b)       \
    do {                    \
        r##0 = a##0 + b##0; \
        r##1 = a##1 + b##1; \
        r##2 = a##2 + b##2; \
        r##3 = a##3 + b##3; \
        r##4 = a##4 + b##4; \
    } while (0)
#define FMULK(r, a, k)     \
    do {                   \
        r##0 = a##0 * (k); \
        r##1 = a##1 * (k); \
        r##2 = a##2 * (k); \
        r##3 = a##3 * (k); \
        r##4 = a##4 * (k); \
    } while (0)
/* r = a - b + 2p, b tight */
#define FSUB(r, a, b)                  \
    do {                               \
        r##0 = a##0 + BIAS2P_0 - b##0; \
        r##1 = a##1 + BIAS2P_1 - b##1; \
        r##2 = a##2 + BIAS2P_2 - b##2; \
        r##3 = a##3 + BIAS2P_3 - b##3; \
        r##4 = a##4 + BIAS2P_4 - b##4; \
    } while (0)
/* r = a - 2b + 4p, b tight */
#define FSUB2(r, a, b)                     \
    do {                                   \
        r##0 = a##0 + BIAS4P_0 - 2 * b##0; \
        r##1 = a##1 + BIAS4P_1 - 2 * b##1; \
        r##2 = a##2 + BIAS4P_2 - 2 * b##2; \
        r##3 = a##3 + BIAS4P_3 - 2 * b##3; \
        r##4 = a##4 + BIAS4P_4 - 2 * b##4; \
    } while (0)
/* loose -> tight */
#define FTIGHT(r, a) FOLD_CARRY(r, a##0, a##1, a##2, a##3, a##4, FLD_D)
#define FOUT(out, a)         \
    do {                     \
        FE(t_);              \
        FTIGHT(t_, a);       \
        TO4(out, t_, FLD_D); \
    } while (0)

void ecp_nistz256_mul_mont(BN_ULONG res[P256_LIMBS],
    const BN_ULONG a[P256_LIMBS],
    const BN_ULONG b[P256_LIMBS])
{
    FE(x);
    FE(y);
    FE(r);

    FROM4(x, a);
    FROM4(y, b);
    FMUL(r, x, y);
    TO4(res, r, FLD_D);
}

void ecp_nistz256_sqr_mont(BN_ULONG res[P256_LIMBS],
    const BN_ULONG a[P256_LIMBS])
{
    FE(x);
    FE(r);

    FROM4(x, a);
    FSQR(r, x);
    TO4(res, r, FLD_D);
}

void ecp_nistz256_point_double(P256_POINT *r, const P256_POINT *a)
{
    FE(x);
    FE(y);
    FE(z);
    FE(Y2);
    FE(Zs);
    FE(ZY);
    FE(T);
    FE(A);
    FE(B);
    FE(M);
    FE(S4);
    FE(Sx);
    FE(T2);
    FE(M2);
    FE(rx);
    FE(RX);
    FE(D);
    FE(MD);
    FE(ry);
    FE(rz);

    FROM4(x, a->X);
    FROM4(y, a->Y);
    FROM4(z, a->Z);
    FSQR(Y2, y);
    FSQR(Zs, z);
    FMUL(ZY, z, y);
    FADD(T, Y2, Y2); /* 2y^2 */
    FADD(A, x, Zs);
    FSUB(B, x, Zs);
    FMUL(M, A, B);
    FMULK(M, M, 3); /* M = 3(x + z^2)(x - z^2) */
    FADD(S4, T, T); /* 4y^2 */
    FMUL(Sx, S4, x); /* S = 4xy^2 */
    FSQR(T2, T); /* 4y^4 */
    FSQR(M2, M);
    FSUB2(rx, M2, Sx); /* x3 = M^2 - 2S */
    FTIGHT(RX, rx);
    FSUB(D, Sx, RX);
    FMUL(MD, M, D);
    FSUB2(ry, MD, T2); /* y3 = M(S - x3) - 8y^4 */
    FADD(rz, ZY, ZY); /* z3 = 2yz */
    TO4(r->X, RX, FLD_D);
    FOUT(r->Y, ry);
    FOUT(r->Z, rz);
}

/* 1 if the loose value a is 0 mod p */
#define FISZERO(res, a)                                     \
    do {                                                    \
        u64 z4_[4];                                         \
        FOUT(z4_, a);                                       \
        res = is_zero_w(z4_[0] | z4_[1] | z4_[2] | z4_[3]); \
    } while (0)

void ecp_nistz256_point_add(P256_POINT *r, const P256_POINT *a,
    const P256_POINT *b)
{
    FE(x1);
    FE(y1);
    FE(z1);
    FE(x2);
    FE(y2);
    FE(z2);
    FE(Z1s);
    FE(Z2s);
    FE(S1);
    FE(S2);
    FE(U1);
    FE(U2);
    FE(H);
    FE(R);
    FE(Rs);
    FE(Hs);
    FE(Hc);
    FE(HZ);
    FE(V);
    FE(rx);
    FE(RX);
    FE(D);
    FE(RD);
    FE(SH);
    FE(ry);
    FE(rz);
    u64 res_x[4], res_y[4], res_z[4];
    u64 in1infty, in2infty, hz, rzero;
    const u64 *in1_x = a->X, *in1_y = a->Y, *in1_z = a->Z;
    const u64 *in2_x = b->X, *in2_y = b->Y, *in2_z = b->Z;

    in1infty = is_zero_w(in1_z[0] | in1_z[1] | in1_z[2] | in1_z[3]);
    in2infty = is_zero_w(in2_z[0] | in2_z[1] | in2_z[2] | in2_z[3]);

    FROM4(x1, in1_x);
    FROM4(y1, in1_y);
    FROM4(z1, in1_z);
    FROM4(x2, in2_x);
    FROM4(y2, in2_y);
    FROM4(z2, in2_z);
    FSQR(Z2s, z2);
    FSQR(Z1s, z1);
    FMUL(S1, Z2s, z2);
    FMUL(S2, Z1s, z1);
    FMUL(S1, S1, y1);
    FMUL(S2, S2, y2);
    FSUB(R, S2, S1);
    FMUL(U1, x1, Z2s);
    FMUL(U2, x2, Z1s);
    FSUB(H, U2, U1);

    /*
     * Equal inputs need doubling; as in the reference code this branch is
     * never taken during a single scalar multiplication, so it leaks
     * nothing for ECDH or ECDSA signing.
     */
    FISZERO(hz, H);
    FISZERO(rzero, R);
    if (hz & ~in1infty & ~in2infty & rzero) {
        ecp_nistz256_point_double(r, a);
        return;
    }

    FSQR(Rs, R);
    FMUL(HZ, H, z1);
    FSQR(Hs, H);
    FMUL(rz, HZ, z2);
    FMUL(Hc, Hs, H);
    FMUL(V, U1, Hs);
    FSUB2(rx, Rs, V);
    FSUB(rx, rx, Hc); /* x3 = R^2 - 2 U1 H^2 - H^3 */
    FTIGHT(RX, rx);
    FSUB(D, V, RX);
    FMUL(RD, R, D);
    FMUL(SH, S1, Hc);
    FSUB(ry, RD, SH); /* y3 = R(U1 H^2 - x3) - S1 H^3 */
    TO4(res_x, RX, FLD_D);
    FOUT(res_y, ry);
    TO4(res_z, rz, FLD_D);

    copy_cond(res_x, in2_x, in1infty);
    copy_cond(res_y, in2_y, in1infty);
    copy_cond(res_z, in2_z, in1infty);
    copy_cond(res_x, in1_x, in2infty);
    copy_cond(res_y, in1_y, in2infty);
    copy_cond(res_z, in1_z, in2infty);

    memcpy(r->X, res_x, sizeof(res_x));
    memcpy(r->Y, res_y, sizeof(res_y));
    memcpy(r->Z, res_z, sizeof(res_z));
}

void ecp_nistz256_point_add_affine(P256_POINT *r, const P256_POINT *a,
    const P256_POINT_AFFINE *b)
{
    FE(x1);
    FE(y1);
    FE(z1);
    FE(x2);
    FE(y2);
    FE(Z1s);
    FE(S2);
    FE(U2);
    FE(H);
    FE(R);
    FE(Rs);
    FE(Hs);
    FE(Hc);
    FE(V);
    FE(rx);
    FE(RX);
    FE(D);
    FE(RD);
    FE(SH);
    FE(ry);
    FE(rz);
    u64 res_x[4], res_y[4], res_z[4];
    u64 in1infty, in2infty;
    const u64 *in1_x = a->X, *in1_y = a->Y, *in1_z = a->Z;
    const u64 *in2_x = b->X, *in2_y = b->Y;

    in1infty = is_zero_w(in1_z[0] | in1_z[1] | in1_z[2] | in1_z[3]);
    in2infty = is_zero_w(in2_x[0] | in2_x[1] | in2_x[2] | in2_x[3]
        | in2_y[0] | in2_y[1] | in2_y[2] | in2_y[3]);

    FROM4(x1, in1_x);
    FROM4(y1, in1_y);
    FROM4(z1, in1_z);
    FROM4(x2, in2_x);
    FROM4(y2, in2_y);
    FSQR(Z1s, z1);
    FMUL(U2, x2, Z1s);
    FSUB(H, U2, x1);
    FMUL(S2, Z1s, z1);
    FMUL(rz, H, z1);
    FMUL(S2, S2, y2);
    FSUB(R, S2, y1);
    FSQR(Hs, H);
    FSQR(Rs, R);
    FMUL(Hc, Hs, H);
    FMUL(V, x1, Hs);
    FSUB2(rx, Rs, V);
    FSUB(rx, rx, Hc);
    FTIGHT(RX, rx);
    FSUB(D, V, RX);
    FMUL(SH, y1, Hc);
    FMUL(RD, D, R);
    FSUB(ry, RD, SH);
    TO4(res_x, RX, FLD_D);
    FOUT(res_y, ry);
    TO4(res_z, rz, FLD_D);

    copy_cond(res_x, in2_x, in1infty);
    copy_cond(res_x, in1_x, in2infty);
    copy_cond(res_y, in2_y, in1infty);
    copy_cond(res_y, in1_y, in2infty);
    copy_cond(res_z, ONE_MONT, in1infty);
    copy_cond(res_z, in1_z, in2infty);

    memcpy(r->X, res_x, sizeof(res_x));
    memcpy(r->Y, res_y, sizeof(res_y));
    memcpy(r->Z, res_z, sizeof(res_z));
}

/* P-256 group order: ecp_nistz256_ord_mul_mont / ord_sqr_mont in carry-free 5 x 52 limbs.
 * Montgomery reduction is done full width (no word-serial chain):
 *   m = (T mod 2^260) * (-n^-1) mod 2^260,  result = (T + m * n) / 2^260,
 * where only the columns of m * n that reach the result are computed. */
#define ORD_N_0 0x9cac2fc632551ULL
#define ORD_N_1 0xada7179e84f3bULL
#define ORD_N_2 0xfffffffbce6faULL
#define ORD_N_3 0x0000fffffffffULL
#define ORD_N_4 0x0ffffffff0000ULL
#define ORD_NP_0 0x1c8aaee00bc4fULL
#define ORD_NP_1 0x087d74d2e4ccdULL
#define ORD_NP_2 0x588c6f648c944ULL
#define ORD_NP_3 0x281c50fe77eccULL
#define ORD_NP_4 0x760d06633a9d6ULL
#define ORD_D_0 0x6353d039cdaafULL
#define ORD_D_1 0x5258e8617b0c4ULL
#define ORD_D_2 0x0000000431905ULL
#define ORD_D_3 0xffff000000000ULL
#define ORD_D_4 0x000000000ffffULL

/* r (tight) = c / 2^260 mod n for ten loose columns c (each < 2^63) */
#define ORD_RED(r, c)                                                                                                                                             \
    do {                                                                                                                                                          \
        /* T mod 2^260 with limbs < 2^53 */                                                                                                                       \
        const u64 t0_ = c##0 & M52, t1_ = (c##1 & M52) + (c##0 >> 52), t2_ = (c##2 & M52) + (c##1 >> 52);                                                         \
        const u64 t3_ = (c##3 & M52) + (c##2 >> 52), t4_ = (c##4 & M52) + (c##3 >> 52);                                                                           \
        const u64 s0_ = t0_ << 11, s1_ = t1_ << 11, s2_ = t2_ << 11, s3_ = t3_ << 11;                                                                             \
        /* m = t * NP mod 2^260: low half only, split at bit 52 */                                                                                                \
        const u64 Z0_ = t0_ * ORD_NP_0;                                                                                                                           \
        const u64 Z1_ = t0_ * ORD_NP_1 + t1_ * ORD_NP_0;                                                                                                          \
        const u64 Z2_ = (t0_ * ORD_NP_2 + t1_ * ORD_NP_1) + t2_ * ORD_NP_0;                                                                                       \
        const u64 Z3_ = (t0_ * ORD_NP_3 + t1_ * ORD_NP_2) + (t2_ * ORD_NP_1 + t3_ * ORD_NP_0);                                                                    \
        const u64 Z4_ = (t0_ * ORD_NP_4 + t1_ * ORD_NP_3) + (t2_ * ORD_NP_2 + t3_ * ORD_NP_1) + t4_ * ORD_NP_0;                                                   \
        const u64 G0_ = mulhi(s0_, ORD_NP_0 << 1);                                                                                                                \
        const u64 G1_ = mulhi(s0_, ORD_NP_1 << 1) + mulhi(s1_, ORD_NP_0 << 1);                                                                                    \
        const u64 G2_ = (mulhi(s0_, ORD_NP_2 << 1) + mulhi(s1_, ORD_NP_1 << 1)) + mulhi(s2_, ORD_NP_0 << 1);                                                      \
        const u64 G3_ = (mulhi(s0_, ORD_NP_3 << 1) + mulhi(s1_, ORD_NP_2 << 1)) + (mulhi(s2_, ORD_NP_1 << 1) + mulhi(s3_, ORD_NP_0 << 1));                        \
        const u64 e0_ = Z0_ - (G0_ << 52), e1_ = Z1_ - (G1_ << 52) + G0_, e2_ = Z2_ - (G2_ << 52) + G1_;                                                          \
        const u64 e3_ = Z3_ - (G3_ << 52) + G2_, e4_ = Z4_ + G3_;                                                                                                 \
        const u64 m0_ = e0_ & M52, m1_ = (e1_ & M52) + (e0_ >> 52), m2_ = (e2_ & M52) + (e1_ >> 52);                                                              \
        const u64 m3_ = (e3_ & M52) + (e2_ >> 52), m4_ = (e4_ + (e3_ >> 52)) & M52;                                                                               \
        const u64 n0_ = m0_ << 11, n1_ = m1_ << 11, n2_ = m2_ << 11, n3_ = m3_ << 11, n4_ = m4_ << 11;                                                            \
        /* columns 4..9 of m * n (column 3 only for its high parts) */                                                                                            \
        const u64 F3_ = (mulhi(n0_, ORD_N_3 << 1) + mulhi(n1_, ORD_N_2 << 1)) + (mulhi(n2_, ORD_N_1 << 1) + mulhi(n3_, ORD_N_0 << 1));                            \
        const u64 W4_ = (m0_ * ORD_N_4 + m1_ * ORD_N_3) + (m2_ * ORD_N_2 + m3_ * ORD_N_1) + m4_ * ORD_N_0;                                                        \
        const u64 F4_ = (mulhi(n0_, ORD_N_4 << 1) + mulhi(n1_, ORD_N_3 << 1)) + (mulhi(n2_, ORD_N_2 << 1) + mulhi(n3_, ORD_N_1 << 1)) + mulhi(n4_, ORD_N_0 << 1); \
        const u64 W5_ = (m1_ * ORD_N_4 + m2_ * ORD_N_3) + (m3_ * ORD_N_2 + m4_ * ORD_N_1);                                                                        \
        const u64 F5_ = (mulhi(n1_, ORD_N_4 << 1) + mulhi(n2_, ORD_N_3 << 1)) + (mulhi(n3_, ORD_N_2 << 1) + mulhi(n4_, ORD_N_1 << 1));                            \
        const u64 W6_ = (m2_ * ORD_N_4 + m3_ * ORD_N_3) + m4_ * ORD_N_2;                                                                                          \
        const u64 F6_ = (mulhi(n2_, ORD_N_4 << 1) + mulhi(n3_, ORD_N_3 << 1)) + mulhi(n4_, ORD_N_2 << 1);                                                         \
        const u64 W7_ = m3_ * ORD_N_4 + m4_ * ORD_N_3;                                                                                                            \
        const u64 F7_ = mulhi(n3_, ORD_N_4 << 1) + mulhi(n4_, ORD_N_3 << 1);                                                                                      \
        const u64 W8_ = m4_ * ORD_N_4;                                                                                                                            \
        const u64 F8_ = mulhi(n4_, ORD_N_4 << 1);                                                                                                                 \
        /* the low 260 bits of T + m*n are zero; the carry out of them is read off column 4 */                                                                    \
        const u64 V4_ = c##4 + (W4_ - (F4_ << 52) + F3_);                                                                                                         \
        const u64 k_ = (V4_ + ((u64)1 << 13)) >> 52;                                                                                                              \
        const u64 R0_ = c##5 + (W5_ - (F5_ << 52) + F4_) + k_;                                                                                                    \
        const u64 R1_ = c##6 + (W6_ - (F6_ << 52) + F5_);                                                                                                         \
        const u64 R2_ = c##7 + (W7_ - (F7_ << 52) + F6_);                                                                                                         \
        const u64 R3_ = c##8 + (W8_ - (F8_ << 52) + F7_);                                                                                                         \
        const u64 R4_ = c##9 + F8_;                                                                                                                               \
        FOLD_CARRY(r, R0_, R1_, R2_, R3_, R4_, ORD_D);                                                                                                            \
    } while (0)

void ecp_nistz256_ord_mul_mont(BN_ULONG res[4], const BN_ULONG a[4], const BN_ULONG b[4])
{
    FE(x);
    FE(y);
    FE(r);
    FE10(c);

    FROM4(x, a);
    FROM4(y, b);
    PROD16(c, x, y);
    ORD_RED(r, c);
    TO4(res, r, ORD_D);
}

void ecp_nistz256_ord_sqr_mont(BN_ULONG res[4], const BN_ULONG a[4], BN_ULONG rep)
{
    FE(x);

    FROM4(x, a);
    do {
        FE(r);
        FE10(c);

        SQR16(c, x);
        ORD_RED(r, c);
        x0 = r0;
        x1 = r1;
        x2 = r2;
        x3 = r3;
        x4 = r4;
    } while (--rep);
    TO4(res, x, ORD_D);
}
