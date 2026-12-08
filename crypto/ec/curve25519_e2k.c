/*
 * Copyright 2026 The OpenSSL Project Authors. All Rights Reserved.
 *
 * Licensed under the Apache License 2.0 (the "License").  You may not use
 * this file except in compliance with the License.  You can obtain a copy
 * in the file LICENSE in the source distribution or at
 * https://www.openssl.org/source/license.html
 */

/*
 * X25519 for Elbrus (e2k), used by x25519_scalar_mult() in curve25519.c.
 *
 * 5 x 51-bit limbs as in the fe51 code there, but the limb products are
 * summed without 128-bit additions, which lcc turns into compare-and-select
 * carry chains:
 *     S = sum of the low words of f * g          (wraps mod 2^64)
 *     H = sum of umulh(f << 8, g << 5)           = sum of floor(f * g / 2^51)
 *     sum of (f * g mod 2^51) = S - (H << 51)    (exact, it is < 5 * 2^51)
 * The whole ladder step is one straight-line body with the field elements
 * in named variables, so the independent multiplications of a step share
 * the wide instructions.
 *
 * Limb bounds: "tight" (multiplier output) < 2^51 + 2^16; multiplier inputs
 * < 2^53.  Constant-time: no secret-dependent branches or memory indices.
 */

#include <stdint.h>
#include <string.h>
#include <openssl/crypto.h>

void ossl_x25519_scalar_mult_e2k(uint8_t out[32], const uint8_t scalar[32],
    const uint8_t point[32]);

typedef uint64_t u64;
typedef unsigned __int128 u128;
/* lcc expands an 8-byte memcpy into byte loads; use plain loads instead */
typedef u64 u64_unaligned __attribute__((aligned(1), may_alias));

#define M51 0x7ffffffffffffULL

#define FE(a) u64 a##0, a##1, a##2, a##3, a##4

static inline u64 mulhi(u64 a, u64 b)
{
    return (u64)(((u128)a * b) >> 64);
}

/* five loose columns c0..c4 and the top word c5 (weight 2^255) -> tight limbs */
#define CARRY(r, c0, c1, c2, c3, c4, c5)                                    \
    do {                                                                    \
        const u64 t_ = (c5) + ((c4) >> 51);                                 \
        const u64 u0_ = ((c0) & M51) + (t_ & M51) * 19;                     \
        r##2 = ((c2) & M51) + ((c1) >> 51);                                 \
        r##3 = ((c3) & M51) + ((c2) >> 51);                                 \
        r##4 = ((c4) & M51) + ((c3) >> 51);                                 \
        r##1 = ((c1) & M51) + ((c0) >> 51) + (t_ >> 51) * 19 + (u0_ >> 51); \
        r##0 = u0_ & M51;                                                   \
    } while (0)

#define MUL(r, f, g)                                                          \
    do {                                                                      \
        const u64 f0_ = f##0, f1_ = f##1, f2_ = f##2, f3_ = f##3, f4_ = f##4; \
        const u64 g0_ = g##0, g1_ = g##1, g2_ = g##2, g3_ = g##3, g4_ = g##4; \
        const u64 k1_ = g1_ * 19, k2_ = g2_ * 19, k3_ = g3_ * 19;             \
        const u64 k4_ = g4_ * 19;                                             \
        const u64 p0_ = f0_ << 8, p1_ = f1_ << 8, p2_ = f2_ << 8;             \
        const u64 p3_ = f3_ << 8, p4_ = f4_ << 8;                             \
        const u64 q0_ = g0_ << 5, q1_ = g1_ << 5, q2_ = g2_ << 5;             \
        const u64 q3_ = g3_ << 5, q4_ = g4_ << 5;                             \
        const u64 w1_ = k1_ << 5, w2_ = k2_ << 5, w3_ = k3_ << 5;             \
        const u64 w4_ = k4_ << 5;                                             \
        const u64 S0_ = (f0_ * g0_ + f1_ * k4_) + (f2_ * k3_ + f3_ * k2_)     \
            + f4_ * k1_;                                                      \
        const u64 S1_ = (f0_ * g1_ + f1_ * g0_) + (f2_ * k4_ + f3_ * k3_)     \
            + f4_ * k2_;                                                      \
        const u64 S2_ = (f0_ * g2_ + f1_ * g1_) + (f2_ * g0_ + f3_ * k4_)     \
            + f4_ * k3_;                                                      \
        const u64 S3_ = (f0_ * g3_ + f1_ * g2_) + (f2_ * g1_ + f3_ * g0_)     \
            + f4_ * k4_;                                                      \
        const u64 S4_ = (f0_ * g4_ + f1_ * g3_) + (f2_ * g2_ + f3_ * g1_)     \
            + f4_ * g0_;                                                      \
        const u64 H0_ = (mulhi(p0_, q0_) + mulhi(p1_, w4_))                   \
            + (mulhi(p2_, w3_) + mulhi(p3_, w2_)) + mulhi(p4_, w1_);          \
        const u64 H1_ = (mulhi(p0_, q1_) + mulhi(p1_, q0_))                   \
            + (mulhi(p2_, w4_) + mulhi(p3_, w3_)) + mulhi(p4_, w2_);          \
        const u64 H2_ = (mulhi(p0_, q2_) + mulhi(p1_, q1_))                   \
            + (mulhi(p2_, q0_) + mulhi(p3_, w4_)) + mulhi(p4_, w3_);          \
        const u64 H3_ = (mulhi(p0_, q3_) + mulhi(p1_, q2_))                   \
            + (mulhi(p2_, q1_) + mulhi(p3_, q0_)) + mulhi(p4_, w4_);          \
        const u64 H4_ = (mulhi(p0_, q4_) + mulhi(p1_, q3_))                   \
            + (mulhi(p2_, q2_) + mulhi(p3_, q1_)) + mulhi(p4_, q0_);          \
        const u64 c0_ = S0_ - (H0_ << 51), c1_ = S1_ - (H1_ << 51) + H0_;     \
        const u64 c2_ = S2_ - (H2_ << 51) + H1_;                              \
        const u64 c3_ = S3_ - (H3_ << 51) + H2_;                              \
        const u64 c4_ = S4_ - (H4_ << 51) + H3_;                              \
        CARRY(r, c0_, c1_, c2_, c3_, c4_, H4_);                               \
    } while (0)

#define SQR(r, f)                                                             \
    do {                                                                      \
        const u64 f0_ = f##0, f1_ = f##1, f2_ = f##2, f3_ = f##3, f4_ = f##4; \
        const u64 k3_ = f3_ * 19, k4_ = f4_ * 19;                             \
        const u64 p0_ = f0_ << 8, p1_ = f1_ << 8, p2_ = f2_ << 8;             \
        const u64 p3_ = f3_ << 8, p4_ = f4_ << 8;                             \
        const u64 q0_ = f0_ << 5, q1_ = f1_ << 5, q2_ = f2_ << 5;             \
        const u64 q3_ = f3_ << 5, q4_ = f4_ << 5;                             \
        const u64 w3_ = k3_ << 5, w4_ = k4_ << 5;                             \
        const u64 S0_ = f0_ * f0_ + ((f1_ * k4_ + f2_ * k3_) << 1);           \
        const u64 S1_ = f3_ * k3_ + ((f0_ * f1_ + f2_ * k4_) << 1);           \
        const u64 S2_ = f1_ * f1_ + ((f0_ * f2_ + f3_ * k4_) << 1);           \
        const u64 S3_ = f4_ * k4_ + ((f0_ * f3_ + f1_ * f2_) << 1);           \
        const u64 S4_ = f2_ * f2_ + ((f0_ * f4_ + f1_ * f3_) << 1);           \
        const u64 H0_ = mulhi(p0_, q0_)                                       \
            + ((mulhi(p1_, w4_) + mulhi(p2_, w3_)) << 1);                     \
        const u64 H1_ = mulhi(p3_, w3_)                                       \
            + ((mulhi(p0_, q1_) + mulhi(p2_, w4_)) << 1);                     \
        const u64 H2_ = mulhi(p1_, q1_)                                       \
            + ((mulhi(p0_, q2_) + mulhi(p3_, w4_)) << 1);                     \
        const u64 H3_ = mulhi(p4_, w4_)                                       \
            + ((mulhi(p0_, q3_) + mulhi(p1_, q2_)) << 1);                     \
        const u64 H4_ = mulhi(p2_, q2_)                                       \
            + ((mulhi(p0_, q4_) + mulhi(p1_, q3_)) << 1);                     \
        const u64 c0_ = S0_ - (H0_ << 51), c1_ = S1_ - (H1_ << 51) + H0_;     \
        const u64 c2_ = S2_ - (H2_ << 51) + H1_;                              \
        const u64 c3_ = S3_ - (H3_ << 51) + H2_;                              \
        const u64 c4_ = S4_ - (H4_ << 51) + H3_;                              \
        CARRY(r, c0_, c1_, c2_, c3_, c4_, H4_);                               \
    } while (0)

/* r = 121666 * f, f < 2^53; result limbs < 2^51 + 2^25 */
#define MUL121666(r, f)                                 \
    do {                                                \
        const u64 h0_ = mulhi(f##0 << 11, 121666 << 2); \
        const u64 h1_ = mulhi(f##1 << 11, 121666 << 2); \
        const u64 h2_ = mulhi(f##2 << 11, 121666 << 2); \
        const u64 h3_ = mulhi(f##3 << 11, 121666 << 2); \
        const u64 h4_ = mulhi(f##4 << 11, 121666 << 2); \
        r##0 = f##0 * 121666 - (h0_ << 51) + h4_ * 19;  \
        r##1 = f##1 * 121666 - (h1_ << 51) + h0_;       \
        r##2 = f##2 * 121666 - (h2_ << 51) + h1_;       \
        r##3 = f##3 * 121666 - (h3_ << 51) + h2_;       \
        r##4 = f##4 * 121666 - (h4_ << 51) + h3_;       \
    } while (0)

#define ADD(r, f, g)        \
    do {                    \
        r##0 = f##0 + g##0; \
        r##1 = f##1 + g##1; \
        r##2 = f##2 + g##2; \
        r##3 = f##3 + g##3; \
        r##4 = f##4 + g##4; \
    } while (0)

/* r = f - g + 2p, g tight */
#define SUB(r, f, g)                               \
    do {                                           \
        r##0 = (f##0 + 0xfffffffffffdaULL) - g##0; \
        r##1 = (f##1 + 0xffffffffffffeULL) - g##1; \
        r##2 = (f##2 + 0xffffffffffffeULL) - g##2; \
        r##3 = (f##3 + 0xffffffffffffeULL) - g##3; \
        r##4 = (f##4 + 0xffffffffffffeULL) - g##4; \
    } while (0)

#define SWAP1(f, g, m, x)  \
    do {                   \
        x = (f ^ g) & (m); \
        f ^= x;            \
        g ^= x;            \
    } while (0)

#define SWAP(f, g, m)             \
    do {                          \
        u64 x_;                   \
                                  \
        SWAP1(f##0, g##0, m, x_); \
        SWAP1(f##1, g##1, m, x_); \
        SWAP1(f##2, g##2, m, x_); \
        SWAP1(f##3, g##3, m, x_); \
        SWAP1(f##4, g##4, m, x_); \
    } while (0)

#define COPY(r, f)   \
    do {             \
        r##0 = f##0; \
        r##1 = f##1; \
        r##2 = f##2; \
        r##3 = f##3; \
        r##4 = f##4; \
    } while (0)

#define LOAD(r, a)     \
    do {               \
        r##0 = (a)[0]; \
        r##1 = (a)[1]; \
        r##2 = (a)[2]; \
        r##3 = (a)[3]; \
        r##4 = (a)[4]; \
    } while (0)

#define STORE(a, r)    \
    do {               \
        (a)[0] = r##0; \
        (a)[1] = r##1; \
        (a)[2] = r##2; \
        (a)[3] = r##3; \
        (a)[4] = r##4; \
    } while (0)

/* out = in^(2^n), n >= 1 */
static void fe_sqn(u64 out[5], const u64 in[5], int n)
{
    FE(a);

    LOAD(a, in);
    do {
        FE(r);

        SQR(r, a);
        COPY(a, r);
    } while (--n);
    STORE(out, a);
}

static void fe_mul(u64 out[5], const u64 f[5], const u64 g[5])
{
    FE(a);
    FE(b);
    FE(r);

    LOAD(a, f);
    LOAD(b, g);
    MUL(r, a, b);
    STORE(out, r);
}

/* z^(p-2), the usual 254 squarings and 11 multiplications */
static void fe_invert(u64 out[5], const u64 z[5])
{
    u64 t0[5], t1[5], t2[5], t3[5];

    fe_sqn(t0, z, 1);
    fe_sqn(t1, t0, 2);
    fe_mul(t1, z, t1);
    fe_mul(t0, t0, t1);
    fe_sqn(t2, t0, 1);
    fe_mul(t1, t1, t2);
    fe_sqn(t2, t1, 5);
    fe_mul(t1, t2, t1);
    fe_sqn(t2, t1, 10);
    fe_mul(t2, t2, t1);
    fe_sqn(t3, t2, 20);
    fe_mul(t2, t3, t2);
    fe_sqn(t2, t2, 10);
    fe_mul(t1, t2, t1);
    fe_sqn(t2, t1, 50);
    fe_mul(t2, t2, t1);
    fe_sqn(t3, t2, 100);
    fe_mul(t2, t3, t2);
    fe_sqn(t2, t2, 50);
    fe_mul(t1, t2, t1);
    fe_sqn(t1, t1, 5);
    fe_mul(out, t1, t0);
}

/* the 5-limb value of a, fully reduced mod p, as 32 little-endian bytes */
static void fe_tobytes(uint8_t out[32], u64 a[5])
{
    u64 c, q, o0, o1, o2, o3;
    int i;

    for (i = 0; i < 4; i++) {
        c = a[i] >> 51;
        a[i] &= M51;
        a[i + 1] += c;
    }
    c = a[4] >> 51;
    a[4] &= M51;
    a[0] += c * 19;
    c = a[0] >> 51;
    a[0] &= M51;
    a[1] += c;
    /* q = 1 if a >= p; then a + 19 * q - 2^255 * q */
    q = (a[0] + 19) >> 51;
    for (i = 1; i < 5; i++)
        q = (a[i] + q) >> 51;
    a[0] += 19 * q;
    for (i = 0; i < 4; i++) {
        c = a[i] >> 51;
        a[i] &= M51;
        a[i + 1] += c;
    }
    a[4] &= M51;
    o0 = a[0] | (a[1] << 51);
    o1 = (a[1] >> 13) | (a[2] << 38);
    o2 = (a[2] >> 26) | (a[3] << 25);
    o3 = (a[3] >> 39) | (a[4] << 12);
    memcpy(out, &o0, 8);
    memcpy(out + 8, &o1, 8);
    memcpy(out + 16, &o2, 8);
    memcpy(out + 24, &o3, 8);
}

void ossl_x25519_scalar_mult_e2k(uint8_t out[32], const uint8_t scalar[32],
    const uint8_t point[32])
{
    FE(x1);
    FE(x2);
    FE(z2);
    FE(x3);
    FE(z3);
    u64 e[4], zi[5], xa[5], sw = 0;
    int pos;

    memcpy(e, scalar, 32);
    e[0] &= ~(u64)7;
    e[3] &= 0x7fffffffffffffffULL;
    e[3] |= 0x4000000000000000ULL;
    x10 = *(const u64_unaligned *)point & M51;
    x11 = (*(const u64_unaligned *)(point + 6) >> 3) & M51;
    x12 = (*(const u64_unaligned *)(point + 12) >> 6) & M51;
    x13 = (*(const u64_unaligned *)(point + 19) >> 1) & M51;
    x14 = (*(const u64_unaligned *)(point + 24) >> 12) & M51;
    x20 = 1;
    x21 = x22 = x23 = x24 = 0;
    z20 = z21 = z22 = z23 = z24 = 0;
    COPY(x3, x1);
    z30 = 1;
    z31 = z32 = z33 = z34 = 0;

    for (pos = 254; pos >= 0; --pos) {
        const u64 b = 1 & (e[pos / 64] >> (pos & 63));
        const u64 m = 0 - (sw ^ b);
        FE(A);
        FE(B);
        FE(C);
        FE(D);
        FE(DA);
        FE(CB);
        FE(AA);
        FE(BB);
        FE(E);
        FE(F);
        FE(G);
        FE(K);

        sw = b;
        SWAP(x2, x3, m);
        SWAP(z2, z3, m);
        SUB(D, x3, z3);
        SUB(B, x2, z2);
        ADD(A, x2, z2);
        ADD(C, x3, z3);
        MUL(DA, D, A);
        MUL(CB, C, B);
        SQR(BB, B);
        SQR(AA, A);
        ADD(F, DA, CB);
        SUB(G, DA, CB);
        MUL(x2, AA, BB);
        SUB(E, AA, BB);
        SQR(G, G);
        MUL121666(K, E);
        SQR(x3, F);
        ADD(K, BB, K);
        MUL(z3, x1, G);
        MUL(z2, E, K);
    }
    SWAP(x2, x3, 0 - sw);
    SWAP(z2, z3, 0 - sw);
    STORE(zi, z2);
    STORE(xa, x2);
    fe_invert(zi, zi);
    fe_mul(xa, xa, zi);
    fe_tobytes(out, xa);
    OPENSSL_cleanse(e, sizeof(e));
}
