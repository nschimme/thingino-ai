/* OGX's int8 dot-product kernels for the T31 (MXU2): acc[px][o] = sum_c x[px][c] * w[o][c], exact int32.
 * DOTPS.h pair sums (|pair| <= 2 * 127 * 128 fits int16 for any data) widened and accumulated by DADDS.w.
 * Copied from tools/ojzdl/ojzdl_mxu2.c (head, head4, head4x4; the rest of that file is not used) so that OGX
 * does not depend on the frozen ojzdl tree. Functions are renamed mx2_dot*.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <stddef.h>
#include <stdint.h>

#if defined(__mips__) && defined(OGX_MXU2)
#include "mxu2.h"

/* ---------------------------------------------------------------- head dot products
 * acc[px][o] = sum_c x[px][c] * w[o][c], exact int32: DOTPS.h gives pair sums
 * (caller proves they fit int16), DADDS.w with ones widens and accumulates.
 * ci % 16 == 0. v0 acc (4 words), v1 x, v2 w, v3 pair sums, v4 ones. */
void mx2_dot1(const int8_t *x, size_t npx, int ci, const int8_t *w, int co, int32_t *acc)
{
	size_t px;
	int o, c0;
	int32_t part[4] __attribute__((aligned(16)));
	__asm__ volatile(LI(4, 1, DF_H) ::: "memory");
	for (px = 0; px < npx; px++)
		for (o = 0; o < co; o++) {
			__asm__ volatile(LI(0, 0, DF_W) ::: "memory");
			for (c0 = 0; c0 < ci; c0 += 32) {
				register const int8_t *xp __asm__("$8") = x + px * ci + c0;
				register const int8_t *wp __asm__("$9") = w + (size_t)o * ci + c0;
				if (c0 + 32 <= ci)
					__asm__ volatile(LU1Q(1, 0, GP0) LU1Q(2, 0, GP1) DOTPS(3, 1, 2, DF_H) DADDS(0, 3, 4, DF_W)
					                 LU1Q(1, 16, GP0) LU1Q(2, 16, GP1) DOTPS(3, 1, 2, DF_H) DADDS(0, 3, 4, DF_W)
					                 : : "r"(xp), "r"(wp) : "memory");
				else
					__asm__ volatile(LU1Q(1, 0, GP0) LU1Q(2, 0, GP1) DOTPS(3, 1, 2, DF_H) DADDS(0, 3, 4, DF_W)
					                 : : "r"(xp), "r"(wp) : "memory");
			}
			{
				register int32_t *pp __asm__("$8") = part;
				__asm__ volatile(SU1Q(0, 0, GP0) : : "r"(pp) : "memory");
			}
			acc[px * co + o] = part[0] + part[1] + part[2] + part[3];
		}
}
/* uint8 rgb - 128 as int8 is rgb ^ 0x80 [fmt: Arithmetic, input]; n % 16 == 0 part */
/* ---------------------------------------------------------------- head, 4 outputs per pass
 * As mx2_dot1, for ci % 16 == 0 and ci <= 256: one pixel's input stays in
 * v8..v23 (16 bytes each) while every output reads it; four outputs accumulate at
 * once in v0..v3 (DOTPS.h pair sums, DADDS.w with ones in v31). Exact int32. */
#define HW(j, k, gp, a) LU1Q(4 + (j), (k) * 16, gp) DOTPS(24 + (j), 8 + (k), 4 + (j), DF_H) DADDS(a, 24 + (j), 31, DF_W)
/* four independent chains, interleaved so the in-order core doesn't wait on each result */
#define HEAD4(k)                                                                         \
	LU1Q(4, (k) * 16, GP0) LU1Q(5, (k) * 16, GP1) LU1Q(6, (k) * 16, GP2) LU1Q(7, (k) * 16, GP3) \
	DOTPS(24, 8 + (k), 4, DF_H) DOTPS(25, 8 + (k), 5, DF_H)                          \
	DOTPS(26, 8 + (k), 6, DF_H) DOTPS(27, 8 + (k), 7, DF_H)                          \
	DADDS(0, 24, 31, DF_W) DADDS(1, 25, 31, DF_W) DADDS(2, 26, 31, DF_W) DADDS(3, 27, 31, DF_W)
#define HEAD1(k) HW(0, k, GP0, 0)
#define HX(k) LU1Q(8 + (k), (k) * 16, GP0)

static void head_load_x(const int8_t *xp_, int nc)
{
	register const int8_t *xp __asm__("$8") = xp_;
	switch (nc) { /* fall through: chunks nc-1 .. 0 */
	case 16: __asm__ volatile(HX(15) : : "r"(xp) : "memory"); /* fall through */
	case 15: __asm__ volatile(HX(14) : : "r"(xp) : "memory"); /* fall through */
	case 14: __asm__ volatile(HX(13) : : "r"(xp) : "memory"); /* fall through */
	case 13: __asm__ volatile(HX(12) : : "r"(xp) : "memory"); /* fall through */
	case 12: __asm__ volatile(HX(11) : : "r"(xp) : "memory"); /* fall through */
	case 11: __asm__ volatile(HX(10) : : "r"(xp) : "memory"); /* fall through */
	case 10: __asm__ volatile(HX(9) : : "r"(xp) : "memory"); /* fall through */
	case 9: __asm__ volatile(HX(8) : : "r"(xp) : "memory"); /* fall through */
	case 8: __asm__ volatile(HX(7) : : "r"(xp) : "memory"); /* fall through */
	case 7: __asm__ volatile(HX(6) : : "r"(xp) : "memory"); /* fall through */
	case 6: __asm__ volatile(HX(5) : : "r"(xp) : "memory"); /* fall through */
	case 5: __asm__ volatile(HX(4) : : "r"(xp) : "memory"); /* fall through */
	case 4: __asm__ volatile(HX(3) : : "r"(xp) : "memory"); /* fall through */
	case 3: __asm__ volatile(HX(2) : : "r"(xp) : "memory"); /* fall through */
	case 2: __asm__ volatile(HX(1) : : "r"(xp) : "memory"); /* fall through */
	case 1: __asm__ volatile(HX(0) : : "r"(xp) : "memory"); /* fall through */
	default: break;
	}
}

#define HCASE(k, M)                                                                    \
	case k:                                                                        \
		__asm__ volatile(M(k) : : "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory"); \
		break;
#define HSWITCH(k, M)                                                                  \
	switch (k) {                                                                   \
		HCASE(0, M) HCASE(1, M) HCASE(2, M) HCASE(3, M) HCASE(4, M) HCASE(5, M)   \
		HCASE(6, M) HCASE(7, M) HCASE(8, M) HCASE(9, M) HCASE(10, M) HCASE(11, M) \
		HCASE(12, M) HCASE(13, M) HCASE(14, M) HCASE(15, M) default: break;       \
	}

void mx2_dot4(const int8_t *x, size_t npx, int ci, const int8_t *w, int co, int32_t *acc)
{
	size_t px;
	int o, k, j, nc = ci / 16;
	int32_t part[16] __attribute__((aligned(16)));
	__asm__ volatile(LI(31, 1, DF_H) ::: "memory");
	for (px = 0; px < npx; px++) {
		head_load_x(x + px * ci, nc);
		for (o = 0; o + 4 <= co; o += 4) {
			register const int8_t *w0 __asm__("$8") = w + (size_t)o * ci;
			register const int8_t *w1 __asm__("$9") = w0 + ci;
			register const int8_t *w2 __asm__("$10") = w1 + ci;
			register const int8_t *w3 __asm__("$11") = w2 + ci;
			__asm__ volatile(LI(0, 0, DF_W) LI(1, 0, DF_W) LI(2, 0, DF_W) LI(3, 0, DF_W) ::: "memory");
			for (k = 0; k < nc; k++)
				HSWITCH(k, HEAD4)
			{
				register int32_t *pp __asm__("$12") = part;
				__asm__ volatile(SU1Q(0, 0, GP4) SU1Q(1, 16, GP4) SU1Q(2, 32, GP4) SU1Q(3, 48, GP4)
				                 : : "r"(pp) : "memory");
			}
			for (j = 0; j < 4; j++)
				acc[px * co + o + j] = part[4 * j] + part[4 * j + 1] + part[4 * j + 2] + part[4 * j + 3];
		}
		for (; o < co; o++) {
			register const int8_t *w0 __asm__("$8") = w + (size_t)o * ci;
			register const int8_t *w1 __asm__("$9") = w0;
			register const int8_t *w2 __asm__("$10") = w0;
			register const int8_t *w3 __asm__("$11") = w0;
			__asm__ volatile(LI(0, 0, DF_W) ::: "memory");
			for (k = 0; k < nc; k++)
				HSWITCH(k, HEAD1)
			{
				register int32_t *pp __asm__("$12") = part;
				__asm__ volatile(SU1Q(0, 0, GP4) : : "r"(pp) : "memory");
			}
			acc[px * co + o] = part[0] + part[1] + part[2] + part[3];
		}
	}
}

/* ---------------------------------------------------------------- head, 4 pixels x 4 outputs
 * Same sums as mx2_dot4 (exact int32, every DOTPS.h pair sum within int16), but
 * each 16-channel chunk's 4 input and 4 weight loads feed 16 dot products: v0..v3 the
 * chunk of pixels p0..p3, v4..v7 of outputs o0..o3, v8..v11 DOTPS.h results, v12 + 4p + o
 * the int32 lane sums of (p, o), v31 ones. Lanes are summed in registers afterwards
 * (SHUFV + ADD.w) and stored as 4 outputs of one pixel at a time. */
#define HB_DOT(p)                                                                       \
	DOTPS(8, p, 4, DF_H) DOTPS(9, p, 5, DF_H) DOTPS(10, p, 6, DF_H) DOTPS(11, p, 7, DF_H) \
	DADDS(12 + 4 * (p), 8, 31, DF_W) DADDS(13 + 4 * (p), 9, 31, DF_W)                 \
	DADDS(14 + 4 * (p), 10, 31, DF_W) DADDS(15 + 4 * (p), 11, 31, DF_W)
/* the first chunk of a block writes the accumulators (DOTPS.w with ones = the widened pair sums) instead of adding to 16 zeroed ones */
#define HB_DOT0(p)                                                                      \
	DOTPS(8, p, 4, DF_H) DOTPS(9, p, 5, DF_H) DOTPS(10, p, 6, DF_H) DOTPS(11, p, 7, DF_H) \
	DOTPS(12 + 4 * (p), 8, 31, DF_W) DOTPS(13 + 4 * (p), 9, 31, DF_W)                 \
	DOTPS(14 + 4 * (p), 10, 31, DF_W) DOTPS(15 + 4 * (p), 11, 31, DF_W)
#define HB_CHUNK0(k)                                                                    \
	LU1Q(0, (k) * 16, GP0) LU1Q(1, (k) * 16, GP1) LU1Q(2, (k) * 16, GP2) LU1Q(3, (k) * 16, GP3) \
	LU1Q(4, (k) * 16, GP4) LU1Q(5, (k) * 16, GP5) LU1Q(6, (k) * 16, GP6) LU1Q(7, (k) * 16, GP7) \
	HB_DOT0(0) HB_DOT0(1) HB_DOT0(2) HB_DOT0(3)
#define HB_CHUNK(k)                                                                     \
	LU1Q(0, (k) * 16, GP0) LU1Q(1, (k) * 16, GP1) LU1Q(2, (k) * 16, GP2) LU1Q(3, (k) * 16, GP3) \
	LU1Q(4, (k) * 16, GP4) LU1Q(5, (k) * 16, GP5) LU1Q(6, (k) * 16, GP6) LU1Q(7, (k) * 16, GP7) \
	HB_DOT(0) HB_DOT(1) HB_DOT(2) HB_DOT(3)
#define HB_IN "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(w0), "r"(w1), "r"(w2), "r"(w3)

/* SHUFV controls for the lane sums: cat[2i] = t[i], cat[2i + 1] = s[i], so word k of t
 * is cat bytes 8k + 2j and word k of s is 8k + 2j + 1 (j = 0..3).
 * E/F of (t = A, s = B): [A0 B0 A2 B2] / [A1 B1 A3 B3]; G/H of (t = T1, s = T2):
 * [T1_0 T1_1 T2_0 T2_1] / [T1_2 T1_3 T2_2 T2_3] */
static const uint8_t hsum_ctl[4][16] __attribute__((aligned(16))) = {
	{ 0, 2, 4, 6, 1, 3, 5, 7, 16, 18, 20, 22, 17, 19, 21, 23 },
	{ 8, 10, 12, 14, 9, 11, 13, 15, 24, 26, 28, 30, 25, 27, 29, 31 },
	{ 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15 },
	{ 16, 18, 20, 22, 24, 26, 28, 30, 17, 19, 21, 23, 25, 27, 29, 31 },
};
/* pixel p: [sum(p,o0) .. sum(p,o3)] into v10 (controls in v4..v7, scratch v8..v11) */
#define HB_SUM(p)                                                                       \
	SHUFV(8, 13 + 4 * (p), 12 + 4 * (p), 4) SHUFV(9, 13 + 4 * (p), 12 + 4 * (p), 5)   \
	ADD(8, 8, 9, DF_W)                                                              \
	SHUFV(9, 15 + 4 * (p), 14 + 4 * (p), 4) SHUFV(10, 15 + 4 * (p), 14 + 4 * (p), 5) \
	ADD(9, 9, 10, DF_W)                                                             \
	SHUFV(10, 9, 8, 6) SHUFV(11, 9, 8, 7) ADD(10, 10, 11, DF_W)

void mx2_dot4x4(const int8_t *x, size_t npx, int ci, const int8_t *w, int co, int32_t *acc)
{
	size_t px, n4 = npx & ~(size_t)3;
	int o, c, k, o4 = co & ~3, nc = ci / 16;
	__asm__ volatile(LI(31, 1, DF_H) ::: "memory");
	/* o-group outer, pixel quad inner: one group's weights (4 x ci bytes) stay in the L1 data cache across the strip's quads */
	for (o = 0; o < o4; o += 4)
		for (px = 0; px < n4; px += 4) {
			const int8_t *xb = x + px * ci;
			register const int8_t *x0 __asm__("$8") = xb;
			register const int8_t *x1 __asm__("$9") = xb + ci;
			register const int8_t *x2 __asm__("$10") = xb + 2 * ci;
			register const int8_t *x3 __asm__("$11") = xb + 3 * ci;
			register const int8_t *w0 __asm__("$12") = w + (size_t)o * ci;
			register const int8_t *w1 __asm__("$13") = w0 + ci;
			register const int8_t *w2 __asm__("$14") = w1 + ci;
			register const int8_t *w3 __asm__("$15") = w2 + ci;
			__asm__ volatile(HB_CHUNK0(0) : : HB_IN : "memory");
			x0 += 16, x1 += 16, x2 += 16, x3 += 16, w0 += 16, w1 += 16, w2 += 16, w3 += 16;
			for (k = 1; k + 4 <= nc; k += 4) {
				__asm__ volatile(HB_CHUNK(0) HB_CHUNK(1) HB_CHUNK(2) HB_CHUNK(3) : : HB_IN : "memory");
				x0 += 64, x1 += 64, x2 += 64, x3 += 64, w0 += 64, w1 += 64, w2 += 64, w3 += 64;
			}
			for (; k < nc; k++) {
				__asm__ volatile(HB_CHUNK(0) : : HB_IN : "memory");
				x0 += 16, x1 += 16, x2 += 16, x3 += 16, w0 += 16, w1 += 16, w2 += 16, w3 += 16;
			}
			{
				register const void *ctl __asm__("$8") = hsum_ctl;
				register int32_t *a0 __asm__("$9") = acc + px * co + o;
				register int32_t *a1 __asm__("$10") = a0 + co;
				register int32_t *a2 __asm__("$11") = a1 + co;
				register int32_t *a3 __asm__("$12") = a2 + co;
				__asm__ volatile(LU1Q(4, 0, GP0) LU1Q(5, 16, GP0) LU1Q(6, 32, GP0) LU1Q(7, 48, GP0)
				                 HB_SUM(0) SU1Q(10, 0, GP1) HB_SUM(1) SU1Q(10, 0, GP2)
				                 HB_SUM(2) SU1Q(10, 0, GP3) HB_SUM(3) SU1Q(10, 0, GP4)
				                 : : "r"(ctl), "r"(a0), "r"(a1), "r"(a2), "r"(a3), "m"(hsum_ctl) : "memory");
			}
		}
	for (px = 0; px < n4; px += 4) {
		const int8_t *xb = x + px * ci;

		for (o = o4; o < co; o++) /* outputs past the last group of 4 */
			for (k = 0; k < 4; k++) {
				int32_t s = 0;
				for (c = 0; c < ci; c++)
					s += (int32_t)xb[k * ci + c] * w[(size_t)o * ci + c];
				acc[(px + k) * co + o] = s;
			}
	}
	if (n4 < npx) {
		if (ci <= 256)
			mx2_dot4(x + n4 * ci, npx - n4, ci, w, co, acc + n4 * co);
		else
			mx2_dot1(x + n4 * ci, npx - n4, ci, w, co, acc + n4 * co);
	}
}


#endif /* __mips__ && OGX_MXU2 */
