/*
 * Copyright 2026 The OpenSSL Project Authors. All Rights Reserved.
 *
 * Licensed under the Apache License 2.0 (the "License").  You may not use
 * this file except in compliance with the License.  You can obtain a copy
 * in the file LICENSE in the source distribution or at
 * https://www.openssl.org/source/license.html
 */

/*
 * Constant-time AES for Elbrus e2k-v5 and later, which have no AES
 * instructions: Mike Hamburg's vector-permute AES ("vpaes"), a C port of
 * crypto/aes/asm/vpaes-x86_64.pl, with the byte shuffles on the 128-bit qp
 * unit.  Several independent blocks go through the rounds together so that
 * the wide instructions are filled: CBC decryption and CTR run 8 blocks at
 * a time, and AES-128 CTR 16 blocks at a time in a byte-sliced form.
 */

#include "internal/deprecated.h"

#include <string.h>
#include <openssl/aes.h>
#include <openssl/modes.h>
#include "crypto/aes_platform.h"

#if __iset__ >= 5 /* 128-bit qp registers */
#include <tmmintrin.h>
#include <e2kintrin.h>

typedef __m128i V;
#define Q(lo, hi) { (long long)(lo), (long long)(hi) }
static const long long K_inv[2][2] __attribute__((aligned(16))) = { Q(0x0E05060F0D080180, 0x040703090A0B0C02), Q(0x01040A060F0B0780, 0x030D0E0C02050809) };
static const long long K_s0F[2] __attribute__((aligned(16))) = Q(0x0F0F0F0F0F0F0F0F, 0x0F0F0F0F0F0F0F0F);
static const long long K_ipt[2][2] __attribute__((aligned(16))) = { Q(0xC2B2E8985A2A7000, 0xCABAE09052227808), Q(0x4C01307D317C4D00, 0xCD80B1FCB0FDCC81) };
static const long long K_sb1[2][2] __attribute__((aligned(16))) = { Q(0xB19BE18FCB503E00, 0xA5DF7A6E142AF544), Q(0x3618D415FAE22300, 0x3BF7CCC10D2ED9EF) };
static const long long K_sb2[2][2] __attribute__((aligned(16))) = { Q(0xE27A93C60B712400, 0x5EB7E955BC982FCD), Q(0x69EB88400AE12900, 0xC2A163C8AB82234A) };
static const long long K_sbo[2][2] __attribute__((aligned(16))) = { Q(0xD0D26D176FBDC700, 0x15AABF7AC502A878), Q(0xCFE474A55FBB6A00, 0x8E1E90D1412B35FA) };
static const long long K_mcf[4][2] __attribute__((aligned(16))) = { Q(0x0407060500030201, 0x0C0F0E0D080B0A09), Q(0x080B0A0904070605, 0x000302010C0F0E0D),
    Q(0x0C0F0E0D080B0A09, 0x0407060500030201), Q(0x000302010C0F0E0D, 0x080B0A0904070605) };
static const long long K_mcb[4][2] __attribute__((aligned(16))) = { Q(0x0605040702010003, 0x0E0D0C0F0A09080B), Q(0x020100030E0D0C0F, 0x0A09080B06050407),
    Q(0x0E0D0C0F0A09080B, 0x0605040702010003), Q(0x0A09080B06050407, 0x020100030E0D0C0F) };
static const long long K_sr[4][2] __attribute__((aligned(16))) = { Q(0x0706050403020100, 0x0F0E0D0C0B0A0908), Q(0x030E09040F0A0500, 0x0B06010C07020D08),
    Q(0x0F060D040B020900, 0x070E050C030A0108), Q(0x0B0E0104070A0D00, 0x0306090C0F020508) };
static const long long K_rcon[2] __attribute__((aligned(16))) = Q(0x1F8391B9AF9DEEB6, 0x702A98084D7C7D81);
static const long long K_s63[2] __attribute__((aligned(16))) = Q(0x5B5B5B5B5B5B5B5B, 0x5B5B5B5B5B5B5B5B);
static const long long K_opt[2][2] __attribute__((aligned(16))) = { Q(0xFF9F4929D6B66000, 0xF7974121DEBE6808), Q(0x01EDBD5150BCEC00, 0xE10D5DB1B05C0CE0) };

#define LV(p) _mm_load_si128((const V *)(p))
/*
 * Native qpshufb: indices 0..15 select from the table and 0x80..0x9f give
 * zero, which covers every index vpaes produces (the 0x80 marks of the
 * inversion tables); this avoids the masking that _mm_shuffle_epi8 adds to
 * emulate the x86 rule for all 256 index values.
 */
#define SH(t, i) __builtin_e2k_qpshufb((t), (t), (i))
#define X(a, b) _mm_xor_si128((a), (b))

#define VPKEY AES_KEY
#define RKL(ks, n) _mm_loadu_si128((const V *)((const unsigned char *)(ks)->rd_key + 16 * (n)))
#define RKS(ks, n, v) _mm_storeu_si128((V *)((unsigned char *)(ks)->rd_key + 16 * (n)), (v))

static inline V transform(V x, const long long (*t)[2])
{
    V s0F = LV(K_s0F);
    V i = _mm_srli_epi32(_mm_andnot_si128(s0F, x), 4);
    V k = _mm_and_si128(x, s0F);
    return X(SH(LV(t[0]), k), SH(LV(t[1]), i));
}

static inline V sbox_core(V x, V *jo_out)
{
    V s0F = LV(K_s0F), inv = LV(K_inv[0]), inva = LV(K_inv[1]);
    V i = _mm_srli_epi32(_mm_andnot_si128(s0F, x), 4);
    V k = _mm_and_si128(x, s0F);
    V ak = SH(inva, k);
    V j = X(k, i);
    V iak = X(SH(inv, i), ak);
    V jak = X(SH(inv, j), ak);
    *jo_out = X(SH(inv, jak), i);
    return X(SH(inv, iak), j); /* io */
}

static V sched_round(V x0, V *x7, V *rcon, int low)
{
    if (!low) {
        V x1 = _mm_alignr_epi8(_mm_setzero_si128(), *rcon, 15);
        *rcon = _mm_alignr_epi8(*rcon, *rcon, 15);
        *x7 = X(*x7, x1);
        x0 = _mm_shuffle_epi32(x0, 0xFF);
        x0 = _mm_alignr_epi8(x0, x0, 1);
    }
    V t = *x7;
    *x7 = X(_mm_slli_si128(*x7, 4), t);
    t = *x7;
    *x7 = X(_mm_slli_si128(*x7, 8), t);
    *x7 = X(*x7, LV(K_s63));
    V jo, io = sbox_core(x0, &jo);
    x0 = X(SH(LV(K_sb1[0]), io), SH(LV(K_sb1[1]), jo));
    x0 = X(x0, *x7);
    *x7 = x0;
    return x0;
}

static V mangle(V x0, int *r8)
{
    V mcf = LV(K_mcf[0]);
    V x4 = X(x0, LV(K_s63)), x3;
    x4 = SH(x4, mcf);
    x3 = x4;
    x4 = SH(x4, mcf);
    x3 = X(x3, x4);
    x4 = SH(x4, mcf);
    x3 = X(x3, x4);
    x3 = SH(x3, LV(K_sr[*r8 >> 4]));
    *r8 = (*r8 - 16) & 0x30;
    return x3;
}

static inline void smear192(V *x6, V x7, V *x0)
{
    V zero = _mm_setzero_si128();
    V x1 = _mm_shuffle_epi32(*x6, 0x80);
    *x0 = _mm_shuffle_epi32(x7, 0xFE);
    *x6 = X(X(*x6, x1), *x0);
    *x0 = *x6;
    *x6 = _mm_castps_si128(_mm_movehl_ps(_mm_castsi128_ps(*x6), _mm_castsi128_ps(zero)));
}

static void vp_set_encrypt_key(const unsigned char *key, int bits, VPKEY *ks)
{
    V rcon = LV(K_rcon), x0, x7, x6;
    int r8 = 0x30, n, o = 0;
    ks->rounds = bits / 32 + 5;
    x0 = _mm_loadu_si128((const V *)key);
    x0 = transform(x0, K_ipt);
    x7 = x0;
    RKS(ks, o, x0);
    o++;
    if (bits == 128) {
        for (n = 10;;) {
            x0 = sched_round(x0, &x7, &rcon, 0);
            if (--n == 0)
                break;
            RKS(ks, o, mangle(x0, &r8));
            o++;
        }
    } else if (bits == 192) {
        x0 = _mm_loadu_si128((const V *)(key + 8));
        x0 = transform(x0, K_ipt);
        x6 = _mm_castps_si128(_mm_movehl_ps(_mm_castsi128_ps(x0), _mm_castsi128_ps(_mm_setzero_si128())));
        for (n = 4;;) {
            x0 = sched_round(x0, &x7, &rcon, 0);
            x0 = _mm_alignr_epi8(x0, x6, 8);
            RKS(ks, o, mangle(x0, &r8));
            o++;
            smear192(&x6, x7, &x0);
            RKS(ks, o, mangle(x0, &r8));
            o++;
            x0 = sched_round(x0, &x7, &rcon, 0);
            if (--n == 0)
                break;
            RKS(ks, o, mangle(x0, &r8));
            o++;
            smear192(&x6, x7, &x0);
        }
    } else { /* 256 */
        x0 = _mm_loadu_si128((const V *)(key + 16));
        x0 = transform(x0, K_ipt);
        for (n = 7;;) {
            RKS(ks, o, mangle(x0, &r8));
            o++;
            x6 = x0;
            x0 = sched_round(x0, &x7, &rcon, 0);
            if (--n == 0)
                break;
            RKS(ks, o, mangle(x0, &r8));
            o++;
            x0 = _mm_shuffle_epi32(x0, 0xFF);
            V x5 = x7;
            x7 = x6;
            x0 = sched_round(x0, &x7, &rcon, 1);
            x7 = x5;
        }
    }
    /* mangle_last */
    x0 = SH(x0, LV(K_sr[r8 >> 4]));
    x0 = X(x0, LV(K_s63));
    RKS(ks, o, transform(x0, K_opt));
    o++;
}

/* N independent blocks through the rounds together */
#define DEFENC(NB)                                                                                  \
    static inline __attribute__((always_inline)) void vp_enc##NB(V *b, const VPKEY *ks)             \
    {                                                                                               \
        V s0F = LV(K_s0F), inv = LV(K_inv[0]), inva = LV(K_inv[1]);                                 \
        V sb1u = LV(K_sb1[0]), sb1t = LV(K_sb1[1]), sb2u = LV(K_sb2[0]), sb2t = LV(K_sb2[1]);       \
        V io[NB], jo[NB], x[NB];                                                                    \
        int n, r = 1, q;                                                                            \
        for (q = 0; q < NB; q++) {                                                                  \
            V i = _mm_srli_epi32(_mm_andnot_si128(s0F, b[q]), 4), k = _mm_and_si128(b[q], s0F);     \
            x[q] = X(X(SH(LV(K_ipt[0]), k), RKL(ks, 0)), SH(LV(K_ipt[1]), i));                      \
        }                                                                                           \
        for (n = 1;; n++) {                                                                         \
            V key = RKL(ks, n);                                                                     \
            for (q = 0; q < NB; q++) {                                                              \
                V i = _mm_srli_epi32(_mm_andnot_si128(s0F, x[q]), 4), k = _mm_and_si128(x[q], s0F); \
                V ak = SH(inva, k), j = X(k, i);                                                    \
                V iak = X(SH(inv, i), ak), jak = X(SH(inv, j), ak);                                 \
                io[q] = X(SH(inv, iak), j);                                                         \
                jo[q] = X(SH(inv, jak), i);                                                         \
            }                                                                                       \
            if (n == ks->rounds + 1)                                                                \
                break;                                                                              \
            V mcf = LV(K_mcf[r]), mcb = LV(K_mcb[r]);                                               \
            for (q = 0; q < NB; q++) {                                                              \
                V A = X(X(SH(sb1u, io[q]), key), SH(sb1t, jo[q]));                                  \
                V A2 = X(SH(sb2u, io[q]), SH(sb2t, jo[q]));                                         \
                V t0 = X(A2, SH(A, mcf));                                                           \
                V t3 = X(t0, SH(A, mcb));                                                           \
                x[q] = X(SH(t0, mcf), t3);                                                          \
            }                                                                                       \
            r = (r + 1) & 3;                                                                        \
        }                                                                                           \
        {                                                                                           \
            V sbou = LV(K_sbo[0]), sbot = LV(K_sbo[1]), key = RKL(ks, n), sr = LV(K_sr[r]);         \
            for (q = 0; q < NB; q++)                                                                \
                b[q] = SH(X(X(SH(sbou, io[q]), key), SH(sbot, jo[q])), sr);                         \
        }                                                                                           \
    }
DEFENC(1)
DEFENC(2)
DEFENC(8)

/* Decryption: vpaes inverse cipher and its key schedule (same port) */

static const long long K_deskew[2][2] __attribute__((aligned(16))) = { Q(0x07E4A34047A4E300, 0x1DFEB95A5DBEF91A), Q(0x5F36B5DC83EA6900, 0x2841C2ABF49D1E77) };
static const long long K_dks[8][2] __attribute__((aligned(16))) = {
    Q(0xFEB91A5DA3E44700, 0x0740E3A45A1DBEF9), Q(0x41C277F4B5368300, 0x5FDC69EAAB289D1E), /* dksd */
    Q(0x9A4FCA1F8550D500, 0x03D653861CC94C99), Q(0x115BEDA7B6FC4A00, 0xD993256F7E3482C8), /* dksb */
    Q(0xD5031CCA1FC9D600, 0x53859A4C994F5086), Q(0xA23196054FDC7BE8, 0xCD5EF96A20B31487), /* dkse */
    Q(0xB6116FC87ED9A700, 0x4AED933482255BFC), Q(0x4576516227143300, 0x8BB89FACE9DAFDCE)
}; /* dks9 */
static const long long K_dipt[2][2] __attribute__((aligned(16))) = { Q(0x0F505B040B545F00, 0x154A411E114E451A), Q(0x86E383E660056500, 0x12771772F491F194) };
static const long long K_dsb[10][2] __attribute__((aligned(16))) = {
    Q(0x851C03539A86D600, 0xCAD51F504F994CC9), Q(0xC03B1789ECD74900, 0x725E2C9EB2FBA565), /* dsb9 u, t */
    Q(0x7D57CCDFE6B1A200, 0xF56E9B13882A4439), Q(0x3CE2FAF724C6CB00, 0x2931180D15DEEFD3), /* dsbd */
    Q(0xD022649296B44200, 0x602646F6B0F2D404), Q(0xC19498A6CD596700, 0xF3FF0C3E3255AA6B), /* dsbb */
    Q(0x46F2929626D4D000, 0x2242600464B4F6B0), Q(0x0C55A6CDFFAAC100, 0x9467F36B98593E32), /* dsbe */
    Q(0x1387EA537EF94000, 0xC7AA6DB9D4943E2D), Q(0x12D7560F93441D00, 0xCA4B8159D8C58E9C)
}; /* dsbo */

static V mangle_dec(V x0, int *r8)
{
    V s0F = LV(K_s0F), mcf = LV(K_mcf[0]);
    V hi = _mm_srli_epi32(_mm_andnot_si128(s0F, x0), 4), lo = _mm_and_si128(x0, s0F);
    V x3 = X(SH(LV(K_dks[0]), lo), SH(LV(K_dks[1]), hi));
    x3 = SH(x3, mcf);
    x3 = X(X(SH(LV(K_dks[2]), lo), x3), SH(LV(K_dks[3]), hi));
    x3 = SH(x3, mcf);
    x3 = X(X(SH(LV(K_dks[4]), lo), x3), SH(LV(K_dks[5]), hi));
    x3 = SH(x3, mcf);
    x3 = X(X(SH(LV(K_dks[6]), lo), x3), SH(LV(K_dks[7]), hi));
    x3 = SH(x3, LV(K_sr[*r8 >> 4]));
    *r8 = (*r8 - 16) & 0x30;
    return x3;
}

static void vp_set_decrypt_key(const unsigned char *key, int bits, VPKEY *ks)
{
    V rcon = LV(K_rcon), x0, x3, x6, x7;
    int r8 = ((bits >> 1) & 32) ^ 32, n, o;
    ks->rounds = bits / 32 + 5;
    o = ks->rounds + 1;
    x0 = _mm_loadu_si128((const V *)key);
    x3 = x0;
    x0 = transform(x0, K_ipt);
    x7 = x0;
    RKS(ks, o, SH(x3, LV(K_sr[r8 >> 4])));
    r8 ^= 0x30;
    if (bits == 128) {
        for (n = 10;;) {
            x0 = sched_round(x0, &x7, &rcon, 0);
            if (--n == 0)
                break;
            --o;
            RKS(ks, o, mangle_dec(x0, &r8));
        }
    } else if (bits == 192) {
        x0 = transform(_mm_loadu_si128((const V *)(key + 8)), K_ipt);
        x6 = _mm_castps_si128(_mm_movehl_ps(_mm_castsi128_ps(x0), _mm_castsi128_ps(_mm_setzero_si128())));
        for (n = 4;;) {
            x0 = sched_round(x0, &x7, &rcon, 0);
            x0 = _mm_alignr_epi8(x0, x6, 8);
            --o;
            RKS(ks, o, mangle_dec(x0, &r8));
            smear192(&x6, x7, &x0);
            --o;
            RKS(ks, o, mangle_dec(x0, &r8));
            x0 = sched_round(x0, &x7, &rcon, 0);
            if (--n == 0)
                break;
            --o;
            RKS(ks, o, mangle_dec(x0, &r8));
            smear192(&x6, x7, &x0);
        }
    } else {
        x0 = transform(_mm_loadu_si128((const V *)(key + 16)), K_ipt);
        for (n = 7;;) {
            --o;
            RKS(ks, o, mangle_dec(x0, &r8));
            x6 = x0;
            x0 = sched_round(x0, &x7, &rcon, 0);
            if (--n == 0)
                break;
            --o;
            RKS(ks, o, mangle_dec(x0, &r8));
            x0 = _mm_shuffle_epi32(x0, 0xFF);
            V x5 = x7;
            x7 = x6;
            x0 = sched_round(x0, &x7, &rcon, 1);
            x7 = x5;
        }
    }
    --o;
    RKS(ks, o, transform(X(x0, LV(K_s63)), K_deskew));
}

#define DEFDEC(NB)                                                                                     \
    static inline __attribute__((always_inline)) void vp_dec##NB(V *b, const VPKEY *ks, const int NRV) \
    {                                                                                                  \
        V s0F = LV(K_s0F), inv = LV(K_inv[0]), inva = LV(K_inv[1]);                                    \
        V io[NB], jo[NB], x[NB], x5 = LV(K_mcf[3]);                                                    \
        int n, q;                                                                                      \
        for (q = 0; q < NB; q++) {                                                                     \
            V i = _mm_srli_epi32(_mm_andnot_si128(s0F, b[q]), 4), k = _mm_and_si128(b[q], s0F);        \
            x[q] = X(X(SH(LV(K_dipt[0]), k), RKL(ks, 0)), SH(LV(K_dipt[1]), i));                       \
        }                                                                                              \
        _Pragma("unroll(14)") for (n = 1; n <= 14; n++)                                                \
        {                                                                                              \
            V key = RKL(ks, n);                                                                        \
            for (q = 0; q < NB; q++) {                                                                 \
                V i = _mm_srli_epi32(_mm_andnot_si128(s0F, x[q]), 4), k = _mm_and_si128(x[q], s0F);    \
                V ak = SH(inva, k), j = X(k, i);                                                       \
                V iak = X(SH(inv, i), ak), jak = X(SH(inv, j), ak);                                    \
                io[q] = X(SH(inv, iak), j);                                                            \
                jo[q] = X(SH(inv, jak), i);                                                            \
            }                                                                                          \
            if (n == NRV + 1)                                                                          \
                break;                                                                                 \
            for (q = 0; q < NB; q++) {                                                                 \
                V c = X(X(key, SH(LV(K_dsb[0]), io[q])), SH(LV(K_dsb[1]), jo[q]));                     \
                c = X(X(SH(c, x5), SH(LV(K_dsb[2]), io[q])), SH(LV(K_dsb[3]), jo[q]));                 \
                c = X(X(SH(c, x5), SH(LV(K_dsb[4]), io[q])), SH(LV(K_dsb[5]), jo[q]));                 \
                x[q] = X(X(SH(c, x5), SH(LV(K_dsb[6]), io[q])), SH(LV(K_dsb[7]), jo[q]));              \
            }                                                                                          \
            x5 = _mm_alignr_epi8(x5, x5, 12);                                                          \
        }                                                                                              \
        {                                                                                              \
            V key = RKL(ks, n), sr = LV(K_sr[(((NRV << 4) ^ 0x30) & 0x30) >> 4]);                      \
            for (q = 0; q < NB; q++)                                                                   \
                b[q] = SH(X(X(SH(LV(K_dsb[8]), io[q]), key), SH(LV(K_dsb[9]), jo[q])), sr);            \
        }                                                                                              \
    }
DEFDEC(1)
DEFDEC(8)

int vpaes_set_encrypt_key(const unsigned char *userKey, int bits, AES_KEY *key)
{
    if (userKey == NULL || key == NULL)
        return -1;
    if (bits != 128 && bits != 192 && bits != 256)
        return -2;
    vp_set_encrypt_key(userKey, bits, key);
    return 0;
}

int vpaes_set_decrypt_key(const unsigned char *userKey, int bits, AES_KEY *key)
{
    if (userKey == NULL || key == NULL)
        return -1;
    if (bits != 128 && bits != 192 && bits != 256)
        return -2;
    vp_set_decrypt_key(userKey, bits, key);
    return 0;
}

void vpaes_encrypt(const unsigned char *in, unsigned char *out,
    const AES_KEY *key)
{
    V b = _mm_loadu_si128((const V *)in);

    vp_enc1(&b, key);
    _mm_storeu_si128((V *)out, b);
}

void vpaes_decrypt(const unsigned char *in, unsigned char *out,
    const AES_KEY *key)
{
    V b = _mm_loadu_si128((const V *)in);

    vp_dec1(&b, key, key->rounds);
    _mm_storeu_si128((V *)out, b);
}

void vpaes_cbc_encrypt(const unsigned char *in, unsigned char *out,
    size_t length, const AES_KEY *key,
    unsigned char *ivec, int enc)
{
    if (enc)
        CRYPTO_cbc128_encrypt(in, out, length, key, ivec,
            (block128_f)vpaes_encrypt);
    else {
        /* 8 independent blocks per step; CBC decryption is parallel */
        V iv = _mm_loadu_si128((const V *)ivec), c[8], b[8];
        int q;

        while (length >= 128) {
            for (q = 0; q < 8; q++)
                c[q] = b[q] = _mm_loadu_si128((const V *)(in + 16 * q));
            if (key->rounds == 9) /* AES-128: rounds known at compile time */
                vp_dec8(b, key, 9);
            else
                vp_dec8(b, key, key->rounds);
            _mm_storeu_si128((V *)out, X(b[0], iv));
            for (q = 1; q < 8; q++)
                _mm_storeu_si128((V *)(out + 16 * q), X(b[q], c[q - 1]));
            iv = c[7];
            in += 128;
            out += 128;
            length -= 128;
        }
        _mm_storeu_si128((V *)ivec, iv);
        if (length > 0)
            CRYPTO_cbc128_decrypt(in, out, length, key, ivec,
                (block128_f)vpaes_decrypt);
    }
}

/*
 * Byte-sliced vpaes for AES-128 CTR: 16 blocks, register j holds byte j of
 * every block, so the ShiftRows/MixColumns byte permutations of vpaes
 * become register renaming (generated by asm/vpaes-e2k-bs.pl).  The round
 * keys are broadcast per byte once per call.
 */
#include "vpaes-e2k-bs.h"

static void vpbs_keys(const AES_KEY *ks, V *rkb)
{
    int n, j;

    for (n = 0; n <= ks->rounds + 1; n++)
        for (j = 0; j < 16; j++)
            rkb[16 * n + j] = SH(RKL(ks, n), _mm_set1_epi8((char)j));
}

/* ctr128_f: 32-bit big-endian counter in ivec[12..15] */
void vpaes_ctr32_encrypt_blocks(const unsigned char *in, unsigned char *out,
    size_t blocks, const void *key,
    const unsigned char ivec[16])
{
    const AES_KEY *ks = key;
    unsigned int w[3];
    unsigned int ctr = ((unsigned int)ivec[12] << 24) | ((unsigned int)ivec[13] << 16)
        | ((unsigned int)ivec[14] << 8) | ivec[15];
    V b[8];
    int q;

    memcpy(w, ivec, 12);
    if (ks->rounds == 9 && blocks >= 16) {
        V rkb[16 * 11], bb[16];

        vpbs_keys(ks, rkb);
        while (blocks >= 16) {
            for (q = 0; q < 16; q++)
                bb[q] = _mm_set_epi32((int)__builtin_bswap32(ctr + q), (int)w[2], (int)w[1], (int)w[0]);
            vpbs_enc16_9(bb, rkb);
            for (q = 0; q < 16; q++)
                _mm_storeu_si128((V *)(out + 16 * q),
                    X(bb[q], _mm_loadu_si128((const V *)(in + 16 * q))));
            ctr += 16;
            in += 256;
            out += 256;
            blocks -= 16;
        }
    }

    while (blocks >= 8) {
        for (q = 0; q < 8; q++)
            b[q] = _mm_set_epi32((int)__builtin_bswap32(ctr + q), (int)w[2], (int)w[1], (int)w[0]);
        vp_enc8(b, ks);
        for (q = 0; q < 8; q++)
            _mm_storeu_si128((V *)(out + 16 * q),
                X(b[q], _mm_loadu_si128((const V *)(in + 16 * q))));
        ctr += 8;
        in += 128;
        out += 128;
        blocks -= 8;
    }
    while (blocks > 0) {
        size_t n = blocks >= 2 ? 2 : 1;

        for (q = 0; q < 2; q++)
            b[q] = _mm_set_epi32((int)__builtin_bswap32(ctr + q), (int)w[2], (int)w[1], (int)w[0]);
        vp_enc2(b, ks);
        for (q = 0; q < (int)n; q++)
            _mm_storeu_si128((V *)(out + 16 * q),
                X(b[q], _mm_loadu_si128((const V *)(in + 16 * q))));
        ctr += (unsigned int)n;
        in += 16 * n;
        out += 16 * n;
        blocks -= n;
    }
}

#else
NON_EMPTY_TRANSLATION_UNIT
#endif /* __iset__ >= 5 */
