/*
 * Copyright 2026 The OpenSSL Project Authors. All Rights Reserved.
 *
 * Licensed under the Apache License 2.0 (the "License").  You may not use
 * this file except in compliance with the License.  You can obtain a copy
 * in the file LICENSE in the source distribution or at
 * https://www.openssl.org/source/license.html
 */

/*
 * Poly1305 for Elbrus (e2k): radix 2^44 limbs and four-way Horner with
 * r^4, r^3, r^2, r, so that four blocks are multiplied independently and
 * reduced once.  The radix 2^64 code in poly1305.c is a single multiply
 * chain per block, which an in-order VLIW machine cannot overlap.
 *
 * The 36 limb products of a 64-byte step are summed without 128-bit
 * additions, which lcc turns into compare-and-select carry chains.  For
 * limbs x < 2^46 and y <= 20 * 2^44:
 *     S = sum of the low words of x * y        (wraps mod 2^64)
 *     H = sum of umulh(x << 18, y << 2)        = sum of floor(x * y / 2^44)
 *     sum of (x * y mod 2^44) = S - (H << 44)  (exact, it is < 12 * 2^44)
 * so a step is 72 multiplications and plain 64-bit additions, and the
 * three carries of the reduction are independent.
 * No secret-dependent branches or memory indices.
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef uint64_t u64;
typedef unsigned __int128 u128;
/* lcc expands an 8-byte memcpy into byte loads; use plain loads instead */
typedef u64 u64_unaligned __attribute__((aligned(1), may_alias));

#define M44 0xfffffffffffULL
#define M42 0x3ffffffffffULL

/* a power of r, fully carried: limbs < 2^44, 2^44, 2^42 */
typedef struct {
    u64 r0, r1, r2;
} RP;

/* fits in POLY1305's opaque[24] */
typedef struct {
    u64 h0, h1, h2;
    RP r[4]; /* r^1 .. r^4 */
} P1305;

/* a power of r with its multiples: s = 20 * r (2^132 = 20 mod p), q = 4 * r, t = 4 * s */
typedef struct {
    u64 r0, r1, r2, s1, s2, q0, q1, q2, t1, t2;
} RQ;

int poly1305_init(void *ctx, const unsigned char key[16], void *func[2]);
void poly1305_blocks(void *ctx, const unsigned char *inp, size_t len,
    unsigned int padbit);
void poly1305_emit(void *ctx, unsigned char mac[16],
    const unsigned int nonce[4]);

static inline u64 ld64(const unsigned char *p)
{
    return *(const u64_unaligned *)p;
}

static inline u64 mulhi(u64 a, u64 b)
{
    return (u64)(((u128)a * b) >> 64);
}

static inline RQ mkrq(const RP *p)
{
    RQ x;

    x.r0 = p->r0;
    x.r1 = p->r1;
    x.r2 = p->r2;
    x.s1 = p->r1 * 20;
    x.s2 = p->r2 * 20;
    x.q0 = x.r0 << 2;
    x.q1 = x.r1 << 2;
    x.q2 = x.r2 << 2;
    x.t1 = x.s1 << 2;
    x.t2 = x.s2 << 2;
    return x;
}

/* (S, H) += (a0, a1, a2) * R, low words and high parts kept apart */
#define ACC(S0, S1, S2, H0, H1, H2, a0, a1, a2, R)                          \
    do {                                                                    \
        const u64 x0_ = (a0), x1_ = (a1), x2_ = (a2);                       \
        const u64 y0_ = x0_ << 18, y1_ = x1_ << 18, y2_ = x2_ << 18;        \
        S0 += x0_ * (R).r0 + x1_ * (R).s2 + x2_ * (R).s1;                   \
        S1 += x0_ * (R).r1 + x1_ * (R).r0 + x2_ * (R).s2;                   \
        S2 += x0_ * (R).r2 + x1_ * (R).r1 + x2_ * (R).r0;                   \
        H0 += mulhi(y0_, (R).q0) + mulhi(y1_, (R).t2) + mulhi(y2_, (R).t1); \
        H1 += mulhi(y0_, (R).q1) + mulhi(y1_, (R).q0) + mulhi(y2_, (R).t2); \
        H2 += mulhi(y0_, (R).q2) + mulhi(y1_, (R).q1) + mulhi(y2_, (R).q0); \
    } while (0)

/*
 * d0 = lo0 + 20 * H2, d1 = lo1 + H0, d2 = lo2 + H1, then one parallel
 * carry.  Result: h0 < 2^44 + 2^20, h1 < 2^44 + 2^15, h2 < 2^42 + 2^11.
 */
#define FOLD(S0, S1, S2, H0, H1, H2, h0, h1, h2)      \
    do {                                              \
        const u64 s0_ = (S0), s1_ = (S1), s2_ = (S2); \
        const u64 g0_ = (H0), g1_ = (H1), g2_ = (H2); \
        const u64 d0_ = s0_ - (g0_ << 44) + g2_ * 20; \
        const u64 d1_ = s1_ - (g1_ << 44) + g0_;      \
        const u64 d2_ = s2_ - (g2_ << 44) + g1_;      \
        h0 = (d0_ & M44) + (d2_ >> 42) * 5;           \
        h1 = (d1_ & M44) + (d0_ >> 44);               \
        h2 = (d2_ & M42) + (d1_ >> 44);               \
    } while (0)

#define MSG(p, a0, a1, a2, hb)                  \
    do {                                        \
        u64 t0_ = ld64(p), t1_ = ld64((p) + 8); \
        a0 = t0_ & M44;                         \
        a1 = ((t0_ >> 44) | (t1_ << 20)) & M44; \
        a2 = (t1_ >> 24) | (hb);                \
    } while (0)

int poly1305_init(void *ctx, const unsigned char key[16], void *func[2])
{
    P1305 *st = ctx;
    u64 t0, t1, a, b, c, k;
    RQ r1;
    int i;

    (void)func;
    st->h0 = st->h1 = st->h2 = 0;
    if (key == NULL)
        return 0;
    t0 = ld64(key) & 0x0ffffffc0fffffffULL;
    t1 = ld64(key + 8) & 0x0ffffffc0ffffffcULL;
    a = t0 & M44;
    b = ((t0 >> 44) | (t1 << 20)) & M44;
    c = (t1 >> 24) & M42;
    st->r[0].r0 = a;
    st->r[0].r1 = b;
    st->r[0].r2 = c;
    r1 = mkrq(&st->r[0]);
    for (i = 1; i < 4; i++) {
        u64 S0 = 0, S1 = 0, S2 = 0, H0 = 0, H1 = 0, H2 = 0;

        ACC(S0, S1, S2, H0, H1, H2, a, b, c, r1);
        FOLD(S0, S1, S2, H0, H1, H2, a, b, c);
        k = a >> 44;
        a &= M44;
        b += k;
        k = b >> 44;
        b &= M44;
        c += k;
        k = c >> 42;
        c &= M42;
        a += k * 5;
        k = a >> 44;
        a &= M44;
        b += k;
        st->r[i].r0 = a;
        st->r[i].r1 = b;
        st->r[i].r2 = c;
    }
    return 0;
}

void poly1305_blocks(void *ctx, const unsigned char *inp, size_t len,
    unsigned int padbit)
{
    P1305 *st = ctx;
    const RQ r1 = mkrq(&st->r[0]);
    const u64 hb = (u64)(padbit != 0) << 40;
    u64 h0 = st->h0, h1 = st->h1, h2 = st->h2;
    u64 a0, a1, a2, b0, b1, b2, c0, c1, c2, e0, e1, e2;

    if (len >= 64) {
        const RQ r2 = mkrq(&st->r[1]), r3 = mkrq(&st->r[2]);
        const RQ r4 = mkrq(&st->r[3]);

        for (; len >= 64; inp += 64, len -= 64) {
            u64 S0 = 0, S1 = 0, S2 = 0, H0 = 0, H1 = 0, H2 = 0;
            u64 T0 = 0, T1 = 0, T2 = 0, G0 = 0, G1 = 0, G2 = 0;

            MSG(inp, a0, a1, a2, hb);
            MSG(inp + 16, b0, b1, b2, hb);
            MSG(inp + 32, c0, c1, c2, hb);
            MSG(inp + 48, e0, e1, e2, hb);
            /* the three message-only blocks do not wait for h */
            ACC(T0, T1, T2, G0, G1, G2, b0, b1, b2, r3);
            ACC(T0, T1, T2, G0, G1, G2, c0, c1, c2, r2);
            ACC(T0, T1, T2, G0, G1, G2, e0, e1, e2, r1);
            ACC(S0, S1, S2, H0, H1, H2, h0 + a0, h1 + a1, h2 + a2, r4);
            FOLD(S0 + T0, S1 + T1, S2 + T2, H0 + G0, H1 + G1, H2 + G2,
                h0, h1, h2);
        }
    }
    for (; len >= 16; inp += 16, len -= 16) {
        u64 S0 = 0, S1 = 0, S2 = 0, H0 = 0, H1 = 0, H2 = 0;

        MSG(inp, a0, a1, a2, hb);
        ACC(S0, S1, S2, H0, H1, H2, h0 + a0, h1 + a1, h2 + a2, r1);
        FOLD(S0, S1, S2, H0, H1, H2, h0, h1, h2);
    }
    st->h0 = h0;
    st->h1 = h1;
    st->h2 = h2;
}

void poly1305_emit(void *ctx, unsigned char mac[16],
    const unsigned int nonce[4])
{
    P1305 *st = ctx;
    u64 h0 = st->h0, h1 = st->h1, h2 = st->h2, g0, g1, g2, mask, lo, hi;
    u128 t;
    int i;

    /* full carry propagation; h1 may still be exactly 2^44 */
    h1 += h0 >> 44;
    h0 &= M44;
    for (i = 0; i < 2; i++) {
        h2 += h1 >> 44;
        h1 &= M44;
        h0 += (h2 >> 42) * 5;
        h2 &= M42;
        h1 += h0 >> 44;
        h0 &= M44;
    }
    /* h - p = h + 5 - 2^130; select it if it is not negative */
    g0 = h0 + 5;
    g1 = h1 + (g0 >> 44);
    g0 &= M44;
    g2 = h2 + (g1 >> 44) - ((u64)1 << 42);
    g1 &= M44;
    mask = (g2 >> 63) - 1;
    h0 = (h0 & ~mask) | (g0 & mask);
    h1 = (h1 & ~mask) | (g1 & mask);
    h2 = (h2 & ~mask) | (g2 & mask);
    lo = h0 | (h1 << 44);
    hi = (h1 >> 20) + (h2 << 24);
    t = (u128)lo + nonce[0] + ((u64)nonce[1] << 32);
    lo = (u64)t;
    hi = hi + nonce[2] + ((u64)nonce[3] << 32) + (u64)(t >> 64);
    memcpy(mac, &lo, 8);
    memcpy(mac + 8, &hi, 8);
}
