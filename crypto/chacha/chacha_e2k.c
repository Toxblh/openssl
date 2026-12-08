/*
 * Copyright 2026 The OpenSSL Project Authors. All Rights Reserved.
 *
 * Licensed under the Apache License 2.0 (the "License").  You may not use
 * this file except in compliance with the License.  You can obtain a copy
 * in the file LICENSE in the source distribution or at
 * https://www.openssl.org/source/license.html
 */

#include <string.h>

#include "internal/endian.h"
#include "crypto/chacha.h"
#include "crypto/ctype.h"

typedef uint32_t u32;
typedef uint8_t u8;

#include <stdint.h>
#include <e2kintrin.h>

#if __iset__ >= 5 /* 128-bit SIMD */

/*
 * Four blocks per 128-bit register set ("column" layout: register i holds
 * state word i of four consecutive blocks), two such sets in flight.
 *
 * The state is kept in named variables rather than an array: lcc keeps an
 * indexed __v2di array in memory, and every quarter round then pays a
 * store->load round trip (11 cycles on e2k-v5), which made the qp code
 * slower than scalar C.  With 32 named registers the whole 20-round body
 * is straight-line code and two independent 4-block groups fill the
 * qp channels (qpaddw issues only on ALU 0 and 3).
 */
#define QADD __builtin_e2k_qpaddw
#define QXOR __builtin_e2k_qpxor
#define QROL(v, n) __builtin_e2k_qpsrcw((v), 32 - (n))

#define QR4(a, b, c, d)           \
    do {                          \
        a = QADD(a, b);           \
        d = QROL(QXOR(d, a), 16); \
        c = QADD(c, d);           \
        b = QROL(QXOR(b, c), 12); \
        a = QADD(a, b);           \
        d = QROL(QXOR(d, a), 8);  \
        c = QADD(c, d);           \
        b = QROL(QXOR(b, c), 7);  \
    } while (0)

#define DROUND(p)                      \
    do {                               \
        QR4(p##0, p##4, p##8, p##12);  \
        QR4(p##1, p##5, p##9, p##13);  \
        QR4(p##2, p##6, p##10, p##14); \
        QR4(p##3, p##7, p##11, p##15); \
        QR4(p##0, p##5, p##10, p##15); \
        QR4(p##1, p##6, p##11, p##12); \
        QR4(p##2, p##7, p##8, p##13);  \
        QR4(p##3, p##4, p##9, p##14);  \
    } while (0)

#define LOADX(p, s)                                                \
    __v2di p##0 = s[0], p##1 = s[1], p##2 = s[2], p##3 = s[3],     \
           p##4 = s[4], p##5 = s[5], p##6 = s[6], p##7 = s[7],     \
           p##8 = s[8], p##9 = s[9], p##10 = s[10], p##11 = s[11], \
           p##12 = s[12], p##13 = s[13], p##14 = s[14], p##15 = s[15]

/*
 * Add the input words j..j+3 (s) to the state words of four blocks (w0..w3),
 * transpose them into four 16-byte rows and XOR those into the output at
 * block offsets 0, 64, 128 and 192.
 */
static inline __attribute__((__always_inline__)) void
xor_out4(unsigned char *out, const unsigned char *inp, int j,
    __v2di w0, __v2di w1, __v2di w2, __v2di w3, const __v2di *s)
{
    const __v2di f0 = __builtin_e2k_qppackdl(0x1b1a19180b0a0908LL, 0x1312111003020100LL);
    const __v2di f1 = __builtin_e2k_qppackdl(0x1f1e1d1c0f0e0d0cLL, 0x1716151407060504LL);
    const __v2di f2 = __builtin_e2k_qppackdl(0x1716151413121110LL, 0x0706050403020100LL);
    const __v2di f3 = __builtin_e2k_qppackdl(0x1f1e1d1c1b1a1918LL, 0x0f0e0d0c0b0a0908LL);
    __v2di t0, t1, t2, t3;
    __v2di *o = (__v2di *)out;
    const __v2di *i = (const __v2di *)inp;

    w0 = QADD(w0, s[j]);
    w1 = QADD(w1, s[j + 1]);
    w2 = QADD(w2, s[j + 2]);
    w3 = QADD(w3, s[j + 3]);
    t0 = __builtin_e2k_qppermb(w1, w0, f0);
    t1 = __builtin_e2k_qppermb(w1, w0, f1);
    t2 = __builtin_e2k_qppermb(w3, w2, f0);
    t3 = __builtin_e2k_qppermb(w3, w2, f1);
    o[j / 4 + 0] = QXOR(i[j / 4 + 0], __builtin_e2k_qppermb(t2, t0, f2));
    o[j / 4 + 4] = QXOR(i[j / 4 + 4], __builtin_e2k_qppermb(t3, t1, f2));
    o[j / 4 + 8] = QXOR(i[j / 4 + 8], __builtin_e2k_qppermb(t2, t0, f3));
    o[j / 4 + 12] = QXOR(i[j / 4 + 12], __builtin_e2k_qppermb(t3, t1, f3));
}

#define XOROUT(p, s, out, inp)                                 \
    do {                                                       \
        xor_out4(out, inp, 0, p##0, p##1, p##2, p##3, s);      \
        xor_out4(out, inp, 4, p##4, p##5, p##6, p##7, s);      \
        xor_out4(out, inp, 8, p##8, p##9, p##10, p##11, s);    \
        xor_out4(out, inp, 12, p##12, p##13, p##14, p##15, s); \
    } while (0)

/* 4 blocks (256 bytes) */
static inline __attribute__((__always_inline__)) void
chacha20_x4(unsigned char *out, const unsigned char *inp, const __v2di s[16])
{
    int r;
    LOADX(x, s);

#pragma unroll(10)
    for (r = 0; r < 10; r++)
        DROUND(x);
    XOROUT(x, s, out, inp);
}

/* 8 blocks (512 bytes): two independent 4-block groups interleaved */
static inline __attribute__((__always_inline__)) void
chacha20_x8(unsigned char *out, const unsigned char *inp,
    const __v2di s[16], const __v2di s2[16])
{
    int r;
    LOADX(x, s);
    LOADX(y, s2);

#pragma unroll(10)
    for (r = 0; r < 10; r++) {
        DROUND(x);
        DROUND(y);
    }
    XOROUT(x, s, out, inp);
    XOROUT(y, s2, out + 256, inp + 256);
}

void ChaCha20_ctr32(unsigned char *out, const unsigned char *inp, size_t len,
    const unsigned int key[8], const unsigned int counter[4])
{
    u32 input[16];
    __v2di s[16], s2[16];
    size_t i;

    /* sigma constant "expand 32-byte k" in little-endian encoding */
    input[0] = ((u32)('e')) | ((u32)('x') << 8) | ((u32)('p') << 16) | ((u32)('a') << 24);
    input[1] = ((u32)('n')) | ((u32)('d') << 8) | ((u32)(' ') << 16) | ((u32)('3') << 24);
    input[2] = ((u32)('2')) | ((u32)('-') << 8) | ((u32)('b') << 16) | ((u32)('y') << 24);
    input[3] = ((u32)('t')) | ((u32)('e') << 8) | ((u32)(' ') << 16) | ((u32)('k') << 24);

    for (i = 0; i < 8; i++)
        input[4 + i] = key[i];
    for (i = 0; i < 4; i++)
        input[12 + i] = counter[i];

    for (i = 0; i < 16; i++) {
        unsigned long long w = input[i] * 0x100000001ULL;
        s[i] = __builtin_e2k_qppackdl(w, w);
    }
    s[12] = QADD(s[12], (__v2di) { 0x100000000LL, 0x300000002LL });

    while (len >= 512) {
        for (i = 0; i < 16; i++)
            s2[i] = s[i];
        s2[12] = QADD(s[12], (__v2di) { 0x400000004LL, 0x400000004LL });
        chacha20_x8(out, inp, s, s2);
        /*
         * Advance 32-bit counters. Note that as subroutine is so to
         * say nonce-agnostic, this limited counter width doesn't
         * prevent caller from implementing wider counter. It would
         * simply take two calls split on counter overflow...
         */
        s[12] = QADD(s[12], (__v2di) { 0x800000008LL, 0x800000008LL });
        out += 512;
        inp += 512;
        len -= 512;
    }
    while (len >= 256) {
        chacha20_x4(out, inp, s);
        s[12] = QADD(s[12], (__v2di) { 0x400000004LL, 0x400000004LL });
        out += 256;
        inp += 256;
        len -= 256;
    }
    if (len > 0) {
        __v2di buf[16];

        memset(buf, 0, sizeof(buf));
        chacha20_x4((unsigned char *)buf, (const unsigned char *)buf, s);
        for (i = 0; i < len; i++)
            out[i] = inp[i] ^ ((u8 *)buf)[i];
    }
}

#else /* 64-bit SIMD */

/* QUARTERROUND updates a, b, c, d with a ChaCha "quarter" round. */
#define QUARTERROUND(a, b, c, d) (                                                                                                                                          \
    x[a] = __builtin_e2k_paddw(x[a], x[b]), tt = __builtin_e2k_pxord(x[d], x[a]), x[d] = __builtin_e2k_pshufb(tt, tt, 0x0504070601000302ull),                               \
    x[c] = __builtin_e2k_paddw(x[c], x[d]), tt = __builtin_e2k_pxord(x[b], x[c]), x[b] = __builtin_e2k_pord(__builtin_e2k_psllw(tt, 12), __builtin_e2k_psrlw(tt, 32 - 12)), \
    x[a] = __builtin_e2k_paddw(x[a], x[b]), tt = __builtin_e2k_pxord(x[d], x[a]), x[d] = __builtin_e2k_pshufb(tt, tt, 0x0605040702010003ull),                               \
    x[c] = __builtin_e2k_paddw(x[c], x[d]), tt = __builtin_e2k_pxord(x[b], x[c]), x[b] = __builtin_e2k_pord(__builtin_e2k_psllw(tt, 7), __builtin_e2k_psrlw(tt, 32 - 7)))

/* chacha_core performs 20 rounds of ChaCha on the input words in *inp
 * and writes the 64 output bytes to *out .
 */
void ChaCha20_ctr32(unsigned char *out, const unsigned char *inp,
    size_t len, const unsigned int key[8],
    const unsigned int counter[4])
{
    u32 input[16];
    uint64_t input_x2[16];
    uint64_t buf[16];
    size_t todo, i;

    /* sigma constant "expand 32-byte k" in little-endian encoding */
    input[0] = ((u32)('e')) | ((u32)('x') << 8) | ((u32)('p') << 16) | ((u32)('a') << 24);
    input[1] = ((u32)('n')) | ((u32)('d') << 8) | ((u32)(' ') << 16) | ((u32)('3') << 24);
    input[2] = ((u32)('2')) | ((u32)('-') << 8) | ((u32)('b') << 16) | ((u32)('y') << 24);
    input[3] = ((u32)('t')) | ((u32)('e') << 8) | ((u32)(' ') << 16) | ((u32)('k') << 24);

    input[4] = key[0];
    input[5] = key[1];
    input[6] = key[2];
    input[7] = key[3];
    input[8] = key[4];
    input[9] = key[5];
    input[10] = key[6];
    input[11] = key[7];

    input[12] = counter[0];
    input[13] = counter[1];
    input[14] = counter[2];
    input[15] = counter[3];

#pragma unroll(16)
    for (i = 0; i < 16; i++) {
        input_x2[i] = input[i] * 0x100000001ull;
    }

    input_x2[12] = __builtin_e2k_paddw(input_x2[12], 0x100000000ull);

    while (len > 0) {
        uint64_t buf_tran[16];
        uint64_t x[16], tt;
        uint64_t *__restrict__ outw = (uint64_t *)out;

        for (i = 0; i < 16; ++i)
            x[i] = input_x2[i];

        for (i = 20; i > 0; i -= 2) {
            QUARTERROUND(0, 4, 8, 12);
            QUARTERROUND(1, 5, 9, 13);
            QUARTERROUND(2, 6, 10, 14);
            QUARTERROUND(3, 7, 11, 15);
            QUARTERROUND(0, 5, 10, 15);
            QUARTERROUND(1, 6, 11, 12);
            QUARTERROUND(2, 7, 8, 13);
            QUARTERROUND(3, 4, 9, 14);
        }

        for (i = 0; i < 16; ++i)
            buf[i] = __builtin_e2k_paddw(x[i], input_x2[i]);

#pragma unroll(8)
        for (i = 0; i < 16; i += 2) {
            const uint64_t fmtl = 0x0b0a090803020100ull;
            const uint64_t fmtr = 0x0f0e0d0c07060504ull;

            buf_tran[i / 2 + 0] = __builtin_e2k_pshufb(buf[i + 1], buf[i + 0], fmtl);
            buf_tran[i / 2 + 8] = __builtin_e2k_pshufb(buf[i + 1], buf[i + 0], fmtr);
        }

        todo = sizeof(buf);
        if (__builtin_expect(len < todo, 0)) {
            todo = len & ~(size_t)7;

#pragma loop count(16)
            for (i = 0; i < todo; i += 8) {
                *(uint64_t *)&out[i] = __builtin_e2k_pxord(*(uint64_t *)&inp[i], buf_tran[i / 8]);
            }
#pragma loop count(7)
            for (; i < len; i++) {
                out[i] = inp[i] ^ ((u8 *)buf_tran)[i];
            }
            return;
        }

#pragma unroll(16)
        for (i = 0; i < todo; i += 8) {
            *outw++ = __builtin_e2k_pxord(*(uint64_t *)&inp[i], buf_tran[i / 8]);
        }

        /*
         * Advance 32-bit counters. Note that as subroutine is so to
         * say nonce-agnostic, this limited counter width doesn't
         * prevent caller from implementing wider counter. It would
         * simply take two calls split on counter overflow...
         */
        input_x2[12] = __builtin_e2k_paddw(input_x2[12], 0x200000002ull);

        out += todo;
        inp += todo;
        len -= todo;
    }
}
#endif
