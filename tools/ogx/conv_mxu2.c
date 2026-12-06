/*
 * conv_mxu2: see conv_mxu2.h.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "conv_mxu2.h"
#if CONV_HAVE_MXU2
#include "mxu2.h"
/* dot_mxu2.c */
void mx2_dot4x4(const int8_t *x, size_t npx, int ci, const int8_t *w, int co, int32_t *acc);
#endif

#define STRIP 32	/* output pixels per im2col strip (a multiple of 4) */

/* d = s ^ 0x80 per byte (x - 128 as int8), 4 bytes at a time */
static inline void xor80(uint8_t *d, const uint8_t *s, int n)
{
	int q = 0;

	for (; q + 4 <= n; q += 4) {
		uint32_t v;

		memcpy(&v, s + q, 4);
		v ^= 0x80808080u;
		memcpy(d + q, &v, 4);
	}
	for (; q < n; q++)
		d[q] = s[q] ^ 0x80;
}

#if CONV_HAVE_MXU2
/* the same on 16 bytes per step (LU1Q, XORIB, SU1Q: any alignment); n % 16 == 0 */
static inline void xor80_v(uint8_t *d, const uint8_t *s, int n)
{
	register const uint8_t *ps __asm__("$8") = s;
	register uint8_t *pd __asm__("$9") = d;

	for (int q = 0; q + 64 <= n; q += 64, ps += 64, pd += 64)
		__asm__ volatile(LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
				 XORIB(0, 0, 0x80) XORIB(1, 1, 0x80) XORIB(2, 2, 0x80) XORIB(3, 3, 0x80)
				 SU1Q(0, 0, GP1) SU1Q(1, 16, GP1) SU1Q(2, 32, GP1) SU1Q(3, 48, GP1)
				 : : "r"(ps), "r"(pd) : "memory");
	for (int q = n & ~63; q < n; q += 16, ps += 16, pd += 16)
		__asm__ volatile(LU1Q(0, 0, GP0) XORIB(0, 0, 0x80) SU1Q(0, 0, GP1) : : "r"(ps), "r"(pd) : "memory");
}
#endif

static int rup(int v, int n) { return (v + n - 1) / n * n; }

int mx2_prepare(struct mx2conv *c, const int8_t *w, int kh, int kw, int oc, int ic)
{
	int taps = kh * kw, k = taps * ic;

	c->kp = rup(k, 16), c->ocp = rup(oc, 4);
	c->w = calloc((size_t)c->ocp * (size_t)c->kp, 1);
	c->fold = calloc((size_t)oc, sizeof(int32_t));
	if (!c->w || !c->fold)
		return mx2_free(c), -1;
	for (int t = 0; t < taps; t++)
		for (int o = 0; o < oc; o++)
			for (int i = 0; i < ic; i++) {
				int8_t v = w[((long)t * oc + o) * ic + i];

				if (v == -128)
					return mx2_free(c), -1;
				c->w[(long)o * c->kp + t * ic + i] = v;
				c->fold[o] += 128 * v;
			}
	return 0;
}

void mx2_free(struct mx2conv *c)
{
	free(c->w), free(c->fold);
	c->w = NULL, c->fold = NULL;
}

size_t mx2_scratch_bytes(const struct mx2conv *c, int oc)
{
	(void)oc;
	return (size_t)STRIP * (size_t)c->kp + (size_t)STRIP * (size_t)c->ocp * 4 + (size_t)c->ocp * 8 + 16;
}

/* acc[p][o] = sum_k x[p][k] * w[o][k], npx % 4 == 0, kp % 16 == 0, co % 4 == 0 */
static void dot(const int8_t *x, int npx, int kp, const int8_t *w, int co, int32_t *acc)
{
#if CONV_HAVE_MXU2
	mx2_dot4x4(x, (size_t)npx, kp, w, co, acc);
#else
	for (int p = 0; p < npx; p++)
		for (int o = 0; o < co; o++) {
			int32_t s = 0;

			for (int k = 0; k < kp; k++)
				s += (int32_t)x[(long)p * kp + k] * w[(long)o * kp + k];
			acc[(long)p * co + o] = s;
		}
#endif
}

/* one pixel's requant through the LUT: q[c] = lut[clamp(rint(f32(s[c] + B[c]) * Fl[c])) + 1]; s may carry the conv fold */
static inline void rq_begin(void);
static inline void rq_begin_fit(float amul);
static inline int rq_fit_ok(const struct mx2rq *rq, const uint8_t *q, int noc);
static inline void rq_rowv(const int32_t *s, const int32_t *bf, const float *Fl, uint8_t *o, int noc, int anc);
static inline void rq_row(const int32_t *s, const int32_t *bf, const float *Fl, const uint8_t *lut, uint8_t *o, int noc);
static inline void qs_begin(void);
static inline void qs_row(const int32_t *s, const int32_t *bf4, const float *rcp, const int32_t *T, const uint8_t *post, uint8_t *o, int noc);

static void conv_impl(const struct mx2conv *c, int kh, int kw, int stride, int pad, int pad_x, int padval, int oc, int ic,
		      const uint8_t *x, int H, int W, int ps, int32_t *S, void *scratch, const struct mx2rq *rq, uint8_t *q)
{
	int OH = (H + 2 * pad + pad_x - kh) / stride + 1;
	int OW = (W + 2 * pad + pad_x - kw) / stride + 1;
	long npx = (long)OH * OW;
	int kp = c->kp, co = c->ocp, k = kh * kw * ic;
	int8_t *xs = (int8_t *)(((uintptr_t)scratch + 15) & ~(uintptr_t)15);
	int32_t *acc = (int32_t *)(void *)(xs + (size_t)STRIP * (size_t)kp);
	uint8_t padb = (uint8_t)((uint8_t)padval ^ 0x80);
	int direct = kh == 1 && kw == 1 && stride == 1 && pad == 0 && pad_x == 0 && ps == ic && ic == kp;
	int32_t *bf = acc + (size_t)STRIP * (size_t)co;		/* B + fold per channel (the fused requant adds them in one go) */

	float *rcp = (float *)(void *)(bf + co);		/* act 6: 1 / T per channel */

	if (rq && rq->qsum) {		/* r = 4 (acc + fold) + B = 4 acc + (B + 4 fold) */
		for (int o = 0; o < oc; o++)
			bf[o] = (int32_t)((uint32_t)rq->B[o] + 4u * (uint32_t)c->fold[o]), rcp[o] = 1.0f / (float)rq->T[o];
	} else if (rq) {
		for (int o = 0; o < oc; o++)
			bf[o] = (int32_t)((uint32_t)rq->B[o] + (uint32_t)c->fold[o]);
	}

	for (long p0 = 0; p0 < npx; p0 += STRIP) {
		int n = npx - p0 < STRIP ? (int)(npx - p0) : STRIP;
		int n4 = rup(n, 4);

#if CONV_HAVE_MXU2
		if (direct && n == n4)		/* contiguous pixels of a 1x1 / stride 1 conv: one vector xor for the whole strip */
			xor80_v((uint8_t *)xs, x + (size_t)p0 * (size_t)ic, n4 * kp);
#endif
		for (int j = 0; j < ((direct && n == n4 && CONV_HAVE_MXU2) ? 0 : n4); j++) {
			uint8_t *d = (uint8_t *)xs + (size_t)j * kp;

			if (j >= n) {		/* strip padding: any data, the outputs are dropped */
				memset(d, 0, (size_t)kp);
				continue;
			}
			long p = p0 + j;
			int oy = (int)(p / OW), ox = (int)(p % OW);
			int y0 = oy * stride - pad, x0 = ox * stride - pad;

			for (int ky = 0; ky < kh; ky++, d += (size_t)kw * ic) {
				int iy = y0 + ky;

				if (iy < 0 || iy >= H) {
					memset(d, padb, (size_t)kw * ic);
				} else if (x0 >= 0 && x0 + kw <= W) {
					const uint8_t *sp = x + ((long)iy * W + x0) * ps;

					if (ps == ic) {
#if CONV_HAVE_MXU2
						if (!((kw * ic) & 15))
							xor80_v(d, sp, kw * ic);
						else
#endif
						xor80(d, sp, kw * ic);
					} else {
						for (int kx = 0; kx < kw; kx++)
							for (int i = 0; i < ic; i++)
								d[kx * ic + i] = sp[(long)kx * ps + i] ^ 0x80;
					}
				} else {
					for (int kx = 0; kx < kw; kx++) {
						int ix = x0 + kx;

						if (ix < 0 || ix >= W)
							memset(d + kx * ic, padb, (size_t)ic);
						else
							for (int i = 0; i < ic; i++)
								d[kx * ic + i] = x[((long)iy * W + ix) * ps + i] ^ 0x80;
					}
				}
			}
			memset(d, 0, (size_t)(kp - k));
		}
		dot(xs, n4, kp, c->w, co, acc);
		if (rq) {		/* fused: the strip's sums are still in cache, S never goes through memory */
			if (rq->qsum) {
				qs_begin();
				for (int j = 0; j < n; j++)
					qs_row(acc + (long)j * co, bf, rcp, rq->T, rq->post, q + (p0 + j) * oc, oc);
				continue;
			}
			rq_begin();
			if (rq_fit_ok(rq, q, oc)) {		/* the fitted stage 2: no t through the stack, no gather, one 16-byte store */
				rq_begin_fit(rq->amul);
				for (int j = 0; j < n; j++)
					rq_rowv(acc + (long)j * co, bf, rq->Fl, q + (p0 + j) * oc, oc, rq->anc);
				continue;
			}
			for (int j = 0; j < n; j++)
				rq_row(acc + (long)j * co, bf, rq->Fl, rq->lut, q + (p0 + j) * oc, oc);
			continue;
		}
		for (int j = 0; j < n; j++)
			for (int o = 0; o < oc; o++)
				S[(p0 + j) * oc + o] = acc[(long)j * co + o] + c->fold[o];
	}
}

void mx2_conv(const struct mx2conv *c, int kh, int kw, int stride, int pad, int pad_x, int padval, int oc, int ic,
	      const uint8_t *x, int H, int W, int ps, int32_t *S, void *scratch)
{
	conv_impl(c, kh, kw, stride, pad, pad_x, padval, oc, ic, x, H, W, ps, S, scratch, NULL, NULL);
}

void mx2_conv_lut(const struct mx2conv *c, int kh, int kw, int stride, int pad, int pad_x, int padval, int oc, int ic,
		  const uint8_t *x, int H, int W, int ps, const struct mx2rq *rq, uint8_t *q, void *scratch)
{
	conv_impl(c, kh, kw, stride, pad, pad_x, padval, oc, ic, x, H, W, ps, NULL, scratch, rq, q);
}

void mx2_dw(const int8_t *w, int kh, int kw, int stride, int pad, int pad_x, int padval, int oc, const uint8_t *x, int H, int W, int ps,
	    int32_t *S)
{
	int OH = (H + 2 * pad + pad_x - kh) / stride + 1;
	int OW = (W + 2 * pad + pad_x - kw) / stride + 1;

	for (int oy = 0; oy < OH; oy++)
		for (int ox = 0; ox < OW; ox++) {
			int32_t *acc = S + ((long)oy * OW + ox) * oc;

			memset(acc, 0, sizeof(int32_t) * (size_t)oc);
			for (int ky = 0; ky < kh; ky++)
				for (int kx = 0; kx < kw; kx++) {
					int iy = oy * stride + ky - pad, ix = ox * stride + kx - pad;
					const int8_t *wr = w + ((long)ky * kw + kx) * oc;

					if (iy < 0 || iy >= H || ix < 0 || ix >= W) {
						for (int c = 0; c < oc; c++)
							acc[c] += wr[c] * padval;
					} else {
						const uint8_t *xp = x + ((long)iy * W + ix) * ps;

						for (int c = 0; c < oc; c++)
							acc[c] += wr[c] * (int)xp[c];
					}
				}
		}
}

static inline int rint_nearest(float f)
{
#if defined(__mips__)
	int r;

	__asm__("cvt.w.s %0, %1" : "=f"(r) : "f"(f));	/* FCSR rounding mode: nearest even (never changed) */
	return r;
#else
	return (int)lrintf(f);
#endif
}

static inline float clampf(float v)
{
	return v < -1.0f ? -1.0f : v > 32768.0f ? 32768.0f : v;
}

static inline int clampt(int t)
{
	return t < 0 ? -1 : t > 32767 ? 32767 : t;
}

static int fit_ok(const uint8_t *lut, float a)
{
	for (int t = 32767; t >= -1; t--) {	/* from the top: a wrong slope shows there first */
		int u = rint_nearest((float)t * a);

		u = u < 0 ? 0 : u > 255 ? 255 : u;
		if (u != lut[t + 1])
			return 0;
	}
	return 1;
}

/* with `noclamp`: the unclamped map rint(f32(t) * a) also equals the table (in 0 .. 255 by itself) for t = -1 .. 32767 and its value at t = 32768 (what an
 * unclamped stage 1 can produce for a sum >= 32767.5) equals lut[32768], so the vector stages can drop all four of their integer clamps */
static int fit_noclamp(const uint8_t *lut, float a)
{
	for (int t = 32768; t >= -1; t--) {
		int u = rint_nearest((float)t * a);

		if (u < 0 || u > 255 || u != lut[t > 32767 ? 32768 : t + 1])
			return 0;
	}
	return 1;
}

float mx2_fit_requant(const uint8_t *lut, int dy, int *noclamp)
{
	float a0 = (float)dy / 131072.0f, a = a0;

	*noclamp = 0;
	if (dy <= 0)
		return 0.0f;
	for (int dir = 0; dir <= 2; dir++) {
		for (int k = dir ? 1 : 0; k < 49; k++) {
			if (dir) {
				a = a0;
				for (int i = 0; i < k; i++)
					a = nextafterf(a, dir == 1 ? 0.0f : 1.0f);
			}
			if (fit_ok(lut, a)) {
				*noclamp = fit_noclamp(lut, a);
				return a;
			}
		}
	}
	return 0.0f;
}

#if CONV_HAVE_MXU2
/* MXU2 vector float (QEMU mxu2.decode, 3RFP / 2RFP): FMUL / FMAX / FMIN .w and VCVTS (int -> f32) / VCVTFS (f32 -> int, MCSR
 * rounding = nearest even); the same operations, in the same order, as the scalar path, so the bytes are the same */
#define MXF3(minor, vd, vs, vt) \
	".word (0x12<<26)|(0x18<<21)|((" MX_S(vt) ")<<16)|((" MX_S(vs) ")<<11)|((" MX_S(vd) ")<<6)|((" MX_S(minor) ")<<1)|0\n\t"
#define MXF2(minor, vd, vs) \
	".word (0x12<<26)|(0x1e<<21)|(1<<16)|((" MX_S(vs) ")<<11)|((" MX_S(vd) ")<<6)|((" MX_S(minor) ")<<1)|0\n\t"
#define V_FMUL(vd, vs, vt) MXF3(2, vd, vs, vt)
#define V_FMAX(vd, vs, vt) MXF3(12, vd, vs, vt)
#define V_FMIN(vd, vs, vt) MXF3(14, vd, vs, vt)
#define V_CVTS(vd, vs) MXF2(4, vd, vs)
#define V_CVTFS(vd, vs) MXF2(6, vd, vs)

static const float rq_cf[8] __attribute__((aligned(16))) = { -1.0f, -1.0f, -1.0f, -1.0f, 32768.0f, 32768.0f, 32768.0f, 32768.0f };
static const int32_t rq_ci[8] __attribute__((aligned(16))) = { -1, -1, -1, -1, 32767, 32767, 32767, 32767 };

/* Assumes MCSR is at its reset value (round to nearest even, as the scalar FPU's `cvt.w.s` path); nothing in this tree writes it (grep CTCMXU).
 * Revisit if OGX ever shares a process with code that changes the MXU2 rounding mode.
 * v20 = -1.0f, v21 = 32768.0f, v22 = -1, v23 = 32767 (the dot kernels use the other registers' contents freely: call per strip) */
static inline void rq_begin(void)
{
	register const void *a __asm__("$8") = rq_cf;
	register const void *b __asm__("$9") = rq_ci;

	__asm__ volatile(LU1Q(20, 0, GP0) LU1Q(21, 16, GP0) LU1Q(22, 0, GP1) LU1Q(23, 16, GP1) : : "r"(a), "r"(b) : "memory");
}

/* t[0..15] = clamp(rint(clamp(f32(s + bf) * Fl))) for 16 channels (clamp to -1 .. 32767 on codes) */
static inline void rq_t16(const int32_t *s, const int32_t *bf, const float *Fl, int32_t *t)
{
	register const void *a __asm__("$8") = s;
	register const void *b __asm__("$9") = bf;
	register const void *f __asm__("$10") = Fl;
	register void *o __asm__("$11") = t;

	__asm__ volatile(
		LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
		LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
		LU1Q(8, 0, GP2) LU1Q(9, 16, GP2) LU1Q(10, 32, GP2) LU1Q(11, 48, GP2)
		ADD(0, 0, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(2, 2, 6, DF_W) ADD(3, 3, 7, DF_W)
		V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
		V_FMUL(0, 0, 8) V_FMUL(1, 1, 9) V_FMUL(2, 2, 10) V_FMUL(3, 3, 11)
		V_FMAX(0, 0, 20) V_FMAX(1, 1, 20) V_FMAX(2, 2, 20) V_FMAX(3, 3, 20)
		V_FMIN(0, 0, 21) V_FMIN(1, 1, 21) V_FMIN(2, 2, 21) V_FMIN(3, 3, 21)
		V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
		MAXS(0, 0, 22, DF_W) MAXS(1, 1, 22, DF_W) MAXS(2, 2, 22, DF_W) MAXS(3, 3, 22, DF_W)
		MINS(0, 0, 23, DF_W) MINS(1, 1, 23, DF_W) MINS(2, 2, 23, DF_W) MINS(3, 3, 23, DF_W)
		SU1Q(0, 0, GP3) SU1Q(1, 16, GP3) SU1Q(2, 32, GP3) SU1Q(3, 48, GP3)
		: : "r"(a), "r"(b), "r"(f), "r"(o) : "memory");
}

static inline void rq_t4(const int32_t *s, const int32_t *bf, const float *Fl, int32_t *t)
{
	register const void *a __asm__("$8") = s;
	register const void *b __asm__("$9") = bf;
	register const void *f __asm__("$10") = Fl;
	register void *o __asm__("$11") = t;

	__asm__ volatile(
		LU1Q(0, 0, GP0) LU1Q(4, 0, GP1) LU1Q(8, 0, GP2)
		ADD(0, 0, 4, DF_W) V_CVTS(0, 0) V_FMUL(0, 0, 8) V_FMAX(0, 0, 20) V_FMIN(0, 0, 21) V_CVTFS(0, 0)
		MAXS(0, 0, 22, DF_W) MINS(0, 0, 23, DF_W) SU1Q(0, 0, GP3)
		: : "r"(a), "r"(b), "r"(f), "r"(o) : "memory");
}

/* stage 2 on the vector path (fitted tables): v24 = amul, v25 = 0, v26 = 255 (int32), v27 / v28 = the SHUFV narrowing controls */
static const uint8_t rq_sel[2][16] __attribute__((aligned(16))) = {
	{ 0, 8, 16, 24, 1, 9, 17, 25, 0, 8, 16, 24, 1, 9, 17, 25 },	/* low bytes of the words of t (v0) then s (v1): bytes 0-7 */
	{ 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15 },	/* bytes 0-7 of t (v4) then of s (v5) */
};

static inline void rq_begin_fit(float amul)
{
	float av[4] __attribute__((aligned(16))) = { amul, amul, amul, amul };
	register const void *a __asm__("$8") = av;
	register const void *b __asm__("$9") = rq_sel;

	__asm__ volatile(LU1Q(24, 0, GP0) LU1Q(27, 0, GP1) LU1Q(28, 16, GP1) LI(25, 0, DF_W) LI(26, 255, DF_W) : : "r"(a), "r"(b), "m"(av) : "memory");
}

/* the pieces of the fitted requant (v20..v23 stage-1 constants, v24 = amul, v25 = 0, v26 = 255, v27 / v28 = narrowing controls) */
#define RQF_LOAD	LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0) \
			LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1) \
			LU1Q(8, 0, GP2) LU1Q(9, 16, GP2) LU1Q(10, 32, GP2) LU1Q(11, 48, GP2)
#define RQF_S1		ADD(0, 0, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(2, 2, 6, DF_W) ADD(3, 3, 7, DF_W) \
			V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3) \
			V_FMUL(0, 0, 8) V_FMUL(1, 1, 9) V_FMUL(2, 2, 10) V_FMUL(3, 3, 11) \
			V_FMAX(0, 0, 20) V_FMAX(1, 1, 20) V_FMAX(2, 2, 20) V_FMAX(3, 3, 20) \
			V_FMIN(0, 0, 21) V_FMIN(1, 1, 21) V_FMIN(2, 2, 21) V_FMIN(3, 3, 21) \
			V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
#define RQF_S1CLAMP	MAXS(0, 0, 22, DF_W) MAXS(1, 1, 22, DF_W) MAXS(2, 2, 22, DF_W) MAXS(3, 3, 22, DF_W) \
			MINS(0, 0, 23, DF_W) MINS(1, 1, 23, DF_W) MINS(2, 2, 23, DF_W) MINS(3, 3, 23, DF_W)
#define RQF_S2		V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3) \
			V_FMUL(0, 0, 24) V_FMUL(1, 1, 24) V_FMUL(2, 2, 24) V_FMUL(3, 3, 24) \
			V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
#define RQF_S2CLAMP	MAXS(0, 0, 25, DF_W) MAXS(1, 1, 25, DF_W) MAXS(2, 2, 25, DF_W) MAXS(3, 3, 25, DF_W) \
			MINS(0, 0, 26, DF_W) MINS(1, 1, 26, DF_W) MINS(2, 2, 26, DF_W) MINS(3, 3, 26, DF_W)
#define RQF_NARROW	SHUFV(4, 1, 0, 27) SHUFV(5, 3, 2, 27) SHUFV(6, 5, 4, 28) SU1Q(6, 0, GP3)

/* q[0..15] = clamp(rint(f32(t) * amul), 0, 255), t as in rq_t16 (the clamped integer codes stay in registers). anc: the fit proved every clamp redundant. */
static inline void rq_q16(const int32_t *s, const int32_t *bf, const float *Fl, uint8_t *o, int anc)
{
	register const void *a __asm__("$8") = s;
	register const void *b __asm__("$9") = bf;
	register const void *f __asm__("$10") = Fl;
	register void *p __asm__("$11") = o;

	if (anc)
		__asm__ volatile(RQF_LOAD RQF_S1 RQF_S2 RQF_NARROW : : "r"(a), "r"(b), "r"(f), "r"(p) : "memory");
	else
		__asm__ volatile(RQF_LOAD RQF_S1 RQF_S1CLAMP RQF_S2 RQF_S2CLAMP RQF_NARROW : : "r"(a), "r"(b), "r"(f), "r"(p) : "memory");
}

static inline int rq_fit_ok(const struct mx2rq *rq, const uint8_t *q, int noc)
{
	return rq->amul != 0.0f && noc % 16 == 0 && ((uintptr_t)q & 15) == 0;
}

static inline void rq_rowv(const int32_t *s, const int32_t *bf, const float *Fl, uint8_t *o, int noc, int anc)
{
	for (int c = 0; c < noc; c += 16)
		rq_q16(s + c, bf + c, Fl + c, o + c, anc);
}

static inline void rq_row(const int32_t *s, const int32_t *bf, const float *Fl, const uint8_t *lut, uint8_t *o, int noc)
{
	int32_t t[16] __attribute__((aligned(16)));
	int c = 0;

	for (; c + 16 <= noc; c += 16) {
		rq_t16(s + c, bf + c, Fl + c, t);
		for (int i = 0; i < 16; i++)
			o[c + i] = lut[t[i] + 1];
	}
	for (; c + 4 <= noc; c += 4) {
		rq_t4(s + c, bf + c, Fl + c, t);
		for (int i = 0; i < 4; i++)
			o[c + i] = lut[t[i] + 1];
	}
	for (; c < noc; c++)
		o[c] = lut[clampt(rint_nearest(clampf((float)(int32_t)((uint32_t)s[c] + (uint32_t)bf[c]) * Fl[c]))) + 1];
}
#else
static inline void rq_begin(void) {}
static inline void rq_begin_fit(float amul) { (void)amul; }
static inline int rq_fit_ok(const struct mx2rq *rq, const uint8_t *q, int noc) { (void)rq, (void)q, (void)noc; return 0; }
static inline void rq_rowv(const int32_t *s, const int32_t *bf, const float *Fl, uint8_t *o, int noc, int anc) { (void)s, (void)bf, (void)Fl, (void)o, (void)noc, (void)anc; }

static inline void rq_row(const int32_t *s, const int32_t *bf, const float *Fl, const uint8_t *lut, uint8_t *o, int noc)
{
	int c = 0;

#define SV(k) ((int32_t)((uint32_t)s[k] + (uint32_t)bf[k]))
	for (; c + 4 <= noc; c += 4) {
		float f0 = clampf((float)SV(c) * Fl[c]), f1 = clampf((float)SV(c + 1) * Fl[c + 1]);
		float f2 = clampf((float)SV(c + 2) * Fl[c + 2]), f3 = clampf((float)SV(c + 3) * Fl[c + 3]);
		int t0 = rint_nearest(f0), t1 = rint_nearest(f1), t2 = rint_nearest(f2), t3 = rint_nearest(f3);

		o[c] = lut[clampt(t0) + 1], o[c + 1] = lut[clampt(t1) + 1];
		o[c + 2] = lut[clampt(t2) + 1], o[c + 3] = lut[clampt(t3) + 1];
	}
	for (; c < noc; c++)
		o[c] = lut[clampt(rint_nearest(clampf((float)SV(c) * Fl[c]))) + 1];
#undef SV
}
#endif

/* act 6 for one element, the same arithmetic as nna_requant_qsum on a sum that fits 32 bits (r = 4 S + B, wrapping is exact: mx2_qsum_safe) */
static inline int qs_one(int32_t r32, float rcp, int32_t t)
{
	float f = (float)r32 * rcp;
	int32_t k;
	int64_t rem;

	if (f > 300.0f)
		return 255;
	if (f < -300.0f)
		return 0;
	k = (int32_t)f;
	rem = r32 - (int64_t)k * t;
	if (rem < 0)
		k--, rem += t;
	else if (rem >= t)
		k++, rem -= t;
	if (rem < 0)
		k--, rem += t;
	else if (rem >= t)
		k++;
	return k + 128 < 0 ? 0 : k + 128 > 255 ? 255 : k + 128;
}

int mx2_qsum_safe(const int8_t *w, int taps, int oc, int ic, const int32_t *B, const int32_t *T)
{
	for (int o = 0; o < oc; o++) {
		int64_t sw = 0;

		if (T[o] <= 0 || T[o] >= (1 << 26))
			return 0;
		for (int t = 0; t < taps; t++)
			for (int i = 0; i < ic; i++)
				sw += w[((long)t * oc + o) * ic + i] < 0 ? -(int64_t)w[((long)t * oc + o) * ic + i] : w[((long)t * oc + o) * ic + i];
		if (4 * 255 * sw + (B[o] < 0 ? -(int64_t)B[o] : (int64_t)B[o]) + 4 * 128 * sw >= (int64_t)1 << 30)
			return 0;
	}
	return 1;
}

#if CONV_HAVE_MXU2
#define V_TRUNC(vd, vs) MXF2(10, vd, vs)
#define V_MUL(vd, vs, vt) MX_3R(0x12, 0x1, vd, vs, vt, DF_W)
#define V_ANDV(vd, vs, vt) \
	".word (0x12<<26)|(0x16<<21)|((" MX_S(vt) ")<<16)|((" MX_S(vs) ")<<11)|((" MX_S(vd) ")<<6)|0x38\n\t"
#define V_NORV(vd, vs, vt) \
	".word (0x12<<26)|(0x16<<21)|((" MX_S(vt) ")<<16)|((" MX_S(vs) ")<<11)|((" MX_S(vd) ")<<6)|0x39\n\t"

static const float qs_cf[8] __attribute__((aligned(16))) = { -300.0f, -300.0f, -300.0f, -300.0f, 300.0f, 300.0f, 300.0f, 300.0f };

/* v20 = -300.0f, v21 = 300.0f, v22 = 128, v23 = 255, v28 = 0 */
static inline void qs_begin(void)
{
	register const void *a __asm__("$8") = qs_cf;

	__asm__ volatile(LU1Q(20, 0, GP0) LU1Q(21, 16, GP0) LI(22, 128, DF_W) LI(23, 255, DF_W) LI(28, 0, DF_W) : : "r"(a) : "memory");
}

/* the per-vector body: v(j) = acc -> r, v(16 + j) = u. v0..3 acc, v4..7 bf4, v8..11 rcp, v12..15 T */
#define QS_ONE(j)                                                                                  \
	ADD(j, j, j, DF_W) ADD(j, j, j, DF_W) ADD(j, j, 4 + (j), DF_W)                            \
	V_CVTS(16 + (j), j) V_FMUL(16 + (j), 16 + (j), 8 + (j)) V_FMAX(16 + (j), 16 + (j), 20)    \
	V_FMIN(16 + (j), 16 + (j), 21) V_TRUNC(16 + (j), 16 + (j))                                  \
	V_MUL(4 + (j), 16 + (j), 12 + (j)) SUB(4 + (j), j, 4 + (j), DF_W)                          \
	SRAI(8 + (j), 4 + (j), 31, DF_W) ADD(16 + (j), 16 + (j), 8 + (j), DF_W)                    \
	V_ANDV(8 + (j), 12 + (j), 8 + (j)) ADD(4 + (j), 4 + (j), 8 + (j), DF_W)                    \
	SUB(8 + (j), 4 + (j), 12 + (j), DF_W) SRAI(8 + (j), 8 + (j), 31, DF_W)                     \
	V_NORV(8 + (j), 8 + (j), 8 + (j)) SUB(16 + (j), 16 + (j), 8 + (j), DF_W)                   \
	ADD(16 + (j), 16 + (j), 22, DF_W) MAXS(16 + (j), 16 + (j), 28, DF_W) MINS(16 + (j), 16 + (j), 23, DF_W)

static inline void qs_u16(const int32_t *s, const int32_t *bf4, const float *rcp, const int32_t *T, int32_t *u)
{
	register const void *a __asm__("$8") = s;
	register const void *b __asm__("$9") = bf4;
	register const void *f __asm__("$10") = rcp;
	register const void *t __asm__("$11") = T;
	register void *o __asm__("$12") = u;

	__asm__ volatile(
		LU1Q(0, 0, GP0) LU1Q(1, 16, GP0) LU1Q(2, 32, GP0) LU1Q(3, 48, GP0)
		LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
		LU1Q(8, 0, GP2) LU1Q(9, 16, GP2) LU1Q(10, 32, GP2) LU1Q(11, 48, GP2)
		LU1Q(12, 0, GP3) LU1Q(13, 16, GP3) LU1Q(14, 32, GP3) LU1Q(15, 48, GP3)
		QS_ONE(0) QS_ONE(1) QS_ONE(2) QS_ONE(3)
		SU1Q(16, 0, GP4) SU1Q(17, 16, GP4) SU1Q(18, 32, GP4) SU1Q(19, 48, GP4)
		: : "r"(a), "r"(b), "r"(f), "r"(t), "r"(o) : "memory");
}

static inline void qs_u4(const int32_t *s, const int32_t *bf4, const float *rcp, const int32_t *T, int32_t *u)
{
	register const void *a __asm__("$8") = s;
	register const void *b __asm__("$9") = bf4;
	register const void *f __asm__("$10") = rcp;
	register const void *t __asm__("$11") = T;
	register void *o __asm__("$12") = u;

	__asm__ volatile(LU1Q(0, 0, GP0) LU1Q(4, 0, GP1) LU1Q(8, 0, GP2) LU1Q(12, 0, GP3) QS_ONE(0) SU1Q(16, 0, GP4)
			 : : "r"(a), "r"(b), "r"(f), "r"(t), "r"(o) : "memory");
}

static inline void qs_row(const int32_t *s, const int32_t *bf4, const float *rcp, const int32_t *T, const uint8_t *post, uint8_t *o, int noc)
{
	int32_t u[16] __attribute__((aligned(16)));
	int c = 0;

	for (; c + 16 <= noc; c += 16) {
		qs_u16(s + c, bf4 + c, rcp + c, T + c, u);
		if (post)
			for (int i = 0; i < 16; i++)
				o[c + i] = post[u[i]];
		else
			for (int i = 0; i < 16; i++)
				o[c + i] = (uint8_t)u[i];
	}
	for (; c + 4 <= noc; c += 4) {
		qs_u4(s + c, bf4 + c, rcp + c, T + c, u);
		for (int i = 0; i < 4; i++)
			o[c + i] = post ? post[u[i]] : (uint8_t)u[i];
	}
	for (; c < noc; c++) {
		int v = qs_one((int32_t)(4u * (uint32_t)s[c] + (uint32_t)bf4[c]), rcp[c], T[c]);

		o[c] = post ? post[v] : (uint8_t)v;
	}
}
#else
static inline void qs_begin(void) {}

static inline void qs_row(const int32_t *s, const int32_t *bf4, const float *rcp, const int32_t *T, const uint8_t *post, uint8_t *o, int noc)
{
	for (int c = 0; c < noc; c++) {
		int v = qs_one((int32_t)(4u * (uint32_t)s[c] + (uint32_t)bf4[c]), rcp[c], T[c]);

		o[c] = post ? post[v] : (uint8_t)v;
	}
}
#endif

void mx2_requant_lut(const int32_t *S, int npx, int noc, const int32_t *B, const float *Fl, const uint8_t *lut, uint8_t *q)
{
	rq_begin();
	for (int p = 0; p < npx; p++)
		rq_row(S + (long)p * noc, B, Fl, lut, q + (long)p * noc, noc);
}

void mx2_requant_fit(const int32_t *S, int npx, int noc, const int32_t *B, const float *Fl, const uint8_t *lut, float amul, int anc, uint8_t *q)
{
	struct mx2rq rq = { B, Fl, lut, 0, NULL, NULL, amul, anc };

	rq_begin();
	if (rq_fit_ok(&rq, q, noc)) {
		rq_begin_fit(amul);
		for (int p = 0; p < npx; p++)
			rq_rowv(S + (long)p * noc, B, Fl, q + (long)p * noc, noc, anc);
		return;
	}
	for (int p = 0; p < npx; p++)
		rq_row(S + (long)p * noc, B, Fl, lut, q + (long)p * noc, noc);
}

/* ------------------------------------------------------------------------------------------------
 * depthwise conv + table requant, fused. 16 channels at a time: two taps interleave per byte pair
 * (SHUFV), DOTPS.h sums each pair into an int16 (|pair| <= 2 * 127 * 128), DADDS.w widens and
 * accumulates into int32 (even / odd channels apart), so the sums are exact; then the same vector
 * requant as above. x is held as x ^ 0x80; the fold 128 * sum(w) goes into the bias.
 * ---------------------------------------------------------------------------------------------- */
static int dw_prepare(struct mx2dw *d, const int8_t *w, int kh, int kw, int oc, const int32_t *B, const float *Fl, const int32_t *T)
{
	static const int perm[16] = { 0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15 };
	int taps = kh * kw, np = (taps + 1) / 2, ng = oc / 16;

	memset(d, 0, sizeof(*d));
	if (oc % 16 || oc < 16 || taps < 1 || taps > 64 || oc > 2048)
		return -1;
	d->w = malloc((size_t)taps * (size_t)oc);
	d->wi = malloc((size_t)ng * (size_t)np * 32 + 16);
	d->bfp = malloc(sizeof(int32_t) * (size_t)oc);
	d->flp = malloc(sizeof(float) * (size_t)oc);
	d->bf = malloc(sizeof(int32_t) * (size_t)oc);
	d->b0 = malloc(sizeof(int32_t) * (size_t)oc);
	d->fl0 = malloc(sizeof(float) * (size_t)oc);
	d->tp = malloc(sizeof(int32_t) * (size_t)oc);
	d->t0 = malloc(sizeof(int32_t) * (size_t)oc);
	if (!d->w || !d->wi || !d->bfp || !d->flp || !d->bf || !d->b0 || !d->fl0 || !d->tp || !d->t0)
		return mx2_dw_free(d), -1;
	memcpy(d->w, w, (size_t)taps * (size_t)oc);
	for (long i = 0; i < (long)taps * oc; i++)
		if (w[i] == -128)
			return mx2_dw_free(d), -1;
	for (int o = 0; o < oc; o++) {
		int32_t fold = 0;

		for (int t = 0; t < taps; t++)
			fold += 128 * w[(long)t * oc + o];
		d->bf[o] = T ? (int32_t)((uint32_t)B[o] + 4u * (uint32_t)fold) : (int32_t)((uint32_t)B[o] + (uint32_t)fold);
	}
	for (int g = 0; g < ng; g++) {
		for (int p = 0; p < np; p++)
			for (int h = 0; h < 2; h++)
				for (int i = 0; i < 8; i++) {
					int c = g * 16 + h * 8 + i, ta = 2 * p, tb = 2 * p + 1;
					int8_t *dst = d->wi + ((long)g * np + p) * 32 + h * 16 + i * 2;

					dst[0] = w[(long)ta * oc + c];
					dst[1] = tb < taps ? w[(long)tb * oc + c] : 0;
				}
		for (int k = 0; k < 16; k++)
			d->bfp[g * 16 + k] = d->bf[g * 16 + perm[k]], d->flp[g * 16 + k] = T ? 1.0f / (float)T[g * 16 + perm[k]] : Fl[g * 16 + perm[k]],
			d->tp[g * 16 + k] = T ? T[g * 16 + perm[k]] : 1;
	}
	memcpy(d->b0, B, sizeof(int32_t) * (size_t)oc);
	if (Fl)
		memcpy(d->fl0, Fl, sizeof(float) * (size_t)oc);
	if (T)
		memcpy(d->t0, T, sizeof(int32_t) * (size_t)oc);
	d->qsum = T != NULL;
	d->kh = kh, d->kw = kw, d->oc = oc, d->ng = ng, d->np = np;
	return 0;
}

int mx2_dw_prepare(struct mx2dw *d, const int8_t *w, int kh, int kw, int oc, const int32_t *B, const float *Fl)
{
	return dw_prepare(d, w, kh, kw, oc, B, Fl, NULL);
}

int mx2_dw_prepare_qsum(struct mx2dw *d, const int8_t *w, int kh, int kw, int oc, const int32_t *B, const int32_t *T)
{
	return dw_prepare(d, w, kh, kw, oc, B, NULL, T);
}

void mx2_dw_free(struct mx2dw *d)
{
	free(d->w), free(d->wi), free(d->bfp), free(d->flp), free(d->bf), free(d->b0), free(d->fl0), free(d->tp), free(d->t0);
	memset(d, 0, sizeof(*d));
}

#if CONV_HAVE_MXU2
static const uint8_t dw_rlo[16] __attribute__((aligned(16))) = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
static const uint8_t dw_rhi[16] __attribute__((aligned(16))) = { 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
static const uint32_t dw_mev[4] __attribute__((aligned(16))) = { 1, 1, 1, 1 };
static const uint32_t dw_mod[4] __attribute__((aligned(16))) = { 0x10000, 0x10000, 0x10000, 0x10000 };

/* v24 = interleave-low selector, v25 = high, v26 = even-halfword mask, v27 = odd; v0..v3 = the accumulators */
static inline void dw_begin(void)
{
	register const void *a __asm__("$8") = dw_rlo;
	register const void *b __asm__("$9") = dw_rhi;
	register const void *c __asm__("$10") = dw_mev;
	register const void *e __asm__("$11") = dw_mod;

	__asm__ volatile(LU1Q(24, 0, GP0) LU1Q(25, 0, GP1) LU1Q(26, 0, GP2) LU1Q(27, 0, GP3) : : "r"(a), "r"(b), "r"(c), "r"(e) : "memory");
}

static inline void dw_zero(void)
{
	__asm__ volatile(LI(0, 0, DF_W) LI(1, 0, DF_W) LI(2, 0, DF_W) LI(3, 0, DF_W) : : : "memory");
}

/* one tap pair: a, b = 16 channel bytes (x codes, not yet xored), w = 32 bytes of interleaved weights */
static inline void dw_pair(const uint8_t *a, const uint8_t *b, const int8_t *w)
{
	register const void *pa __asm__("$8") = a;
	register const void *pb __asm__("$9") = b;
	register const void *pw __asm__("$10") = w;

	__asm__ volatile(
		LU1Q(4, 0, GP0) LU1Q(5, 0, GP1) XORIB(4, 4, 0x80) XORIB(5, 5, 0x80)
		SHUFV(6, 5, 4, 24) SHUFV(7, 5, 4, 25)
		LU1Q(8, 0, GP2) LU1Q(9, 16, GP2)
		DOTPS(10, 6, 8, DF_H) DOTPS(11, 7, 9, DF_H)
		DADDS(0, 10, 26, DF_W) DADDS(1, 10, 27, DF_W) DADDS(2, 11, 26, DF_W) DADDS(3, 11, 27, DF_W)
		: : "r"(pa), "r"(pb), "r"(pw) : "memory");
}

/* act 6 finish: v0..v3 = the sums (no fold), bf4 / rcp / T permuted like the lanes -> u[16] */
static inline void dw_finish_qs(const int32_t *bf4, const float *rcp, const int32_t *T, int32_t *u)
{
	register const void *b __asm__("$9") = bf4;
	register const void *f __asm__("$10") = rcp;
	register const void *t __asm__("$11") = T;
	register void *o __asm__("$12") = u;

	__asm__ volatile(
		LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
		LU1Q(8, 0, GP2) LU1Q(9, 16, GP2) LU1Q(10, 32, GP2) LU1Q(11, 48, GP2)
		LU1Q(12, 0, GP3) LU1Q(13, 16, GP3) LU1Q(14, 32, GP3) LU1Q(15, 48, GP3)
		QS_ONE(0) QS_ONE(1) QS_ONE(2) QS_ONE(3)
		SU1Q(16, 0, GP4) SU1Q(17, 16, GP4) SU1Q(18, 32, GP4) SU1Q(19, 48, GP4)
		: : "r"(b), "r"(f), "r"(t), "r"(o) : "memory");
}

/* acc v0..v3 + bf -> t[16] (permuted channel order), v20..v23 hold the requant constants */
static inline void dw_finish(const int32_t *bfp, const float *flp, int32_t *t)
{
	register const void *b __asm__("$9") = bfp;
	register const void *f __asm__("$10") = flp;
	register void *o __asm__("$11") = t;

	__asm__ volatile(
		LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1)
		LU1Q(8, 0, GP2) LU1Q(9, 16, GP2) LU1Q(10, 32, GP2) LU1Q(11, 48, GP2)
		ADD(0, 0, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(2, 2, 6, DF_W) ADD(3, 3, 7, DF_W)
		V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3)
		V_FMUL(0, 0, 8) V_FMUL(1, 1, 9) V_FMUL(2, 2, 10) V_FMUL(3, 3, 11)
		V_FMAX(0, 0, 20) V_FMAX(1, 1, 20) V_FMAX(2, 2, 20) V_FMAX(3, 3, 20)
		V_FMIN(0, 0, 21) V_FMIN(1, 1, 21) V_FMIN(2, 2, 21) V_FMIN(3, 3, 21)
		V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
		MAXS(0, 0, 22, DF_W) MAXS(1, 1, 22, DF_W) MAXS(2, 2, 22, DF_W) MAXS(3, 3, 22, DF_W)
		MINS(0, 0, 23, DF_W) MINS(1, 1, 23, DF_W) MINS(2, 2, 23, DF_W) MINS(3, 3, 23, DF_W)
		SU1Q(0, 0, GP3) SU1Q(1, 16, GP3) SU1Q(2, 32, GP3) SU1Q(3, 48, GP3)
		: : "r"(b), "r"(f), "r"(o) : "memory");
}

/* stage 2 constants for dw_finish_fit (v12 = amul, v13 = 0, v14 = 255, v15 = narrowing control 1, v16 = control 2 with the lane permutation folded in) */
static uint8_t dw_selp[16] __attribute__((aligned(16)));

static inline void dw_begin_fit(float amul)
{
	float av[4] __attribute__((aligned(16))) = { amul, amul, amul, amul };
	register const void *a __asm__("$8") = av;
	register const void *b __asm__("$9") = rq_sel;
	register const void *c __asm__("$10") = dw_selp;

	if (!dw_selp[1]) {		/* out[c] = lane inv[c] of the 16 narrowed bytes (lane j is byte 2j or 2(j-8)+1 of the concatenation) */
		static const int perm[16] = { 0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15 };
		uint8_t sel[16];

		for (int k = 0; k < 16; k++)
			sel[perm[k]] = (uint8_t)(k < 8 ? 2 * k : 2 * (k - 8) + 1);
		memcpy(dw_selp, sel, 16);
	}
	__asm__ volatile(LU1Q(12, 0, GP0) LU1Q(15, 0, GP1) LU1Q(16, 0, GP2) LI(13, 0, DF_W) LI(14, 255, DF_W) : : "r"(a), "r"(b), "r"(c), "m"(av), "m"(dw_selp) : "memory");
}

/* acc v0..v3 + bf -> 16 requantized bytes in channel order, one store to o (16-byte aligned). The stage-2 constants are v12 = amul, v13 = 0, v14 = 255, v15 / v16 = controls */
#define DWF_S1		LU1Q(4, 0, GP1) LU1Q(5, 16, GP1) LU1Q(6, 32, GP1) LU1Q(7, 48, GP1) \
			LU1Q(8, 0, GP2) LU1Q(9, 16, GP2) LU1Q(10, 32, GP2) LU1Q(11, 48, GP2) \
			ADD(0, 0, 4, DF_W) ADD(1, 1, 5, DF_W) ADD(2, 2, 6, DF_W) ADD(3, 3, 7, DF_W) \
			V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3) \
			V_FMUL(0, 0, 8) V_FMUL(1, 1, 9) V_FMUL(2, 2, 10) V_FMUL(3, 3, 11) \
			V_FMAX(0, 0, 20) V_FMAX(1, 1, 20) V_FMAX(2, 2, 20) V_FMAX(3, 3, 20) \
			V_FMIN(0, 0, 21) V_FMIN(1, 1, 21) V_FMIN(2, 2, 21) V_FMIN(3, 3, 21) \
			V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
#define DWF_S1CLAMP	MAXS(0, 0, 22, DF_W) MAXS(1, 1, 22, DF_W) MAXS(2, 2, 22, DF_W) MAXS(3, 3, 22, DF_W) \
			MINS(0, 0, 23, DF_W) MINS(1, 1, 23, DF_W) MINS(2, 2, 23, DF_W) MINS(3, 3, 23, DF_W)
#define DWF_S2		V_CVTS(0, 0) V_CVTS(1, 1) V_CVTS(2, 2) V_CVTS(3, 3) \
			V_FMUL(0, 0, 12) V_FMUL(1, 1, 12) V_FMUL(2, 2, 12) V_FMUL(3, 3, 12) \
			V_CVTFS(0, 0) V_CVTFS(1, 1) V_CVTFS(2, 2) V_CVTFS(3, 3)
#define DWF_S2CLAMP	MAXS(0, 0, 13, DF_W) MAXS(1, 1, 13, DF_W) MAXS(2, 2, 13, DF_W) MAXS(3, 3, 13, DF_W) \
			MINS(0, 0, 14, DF_W) MINS(1, 1, 14, DF_W) MINS(2, 2, 14, DF_W) MINS(3, 3, 14, DF_W)
#define DWF_NARROW	SHUFV(4, 1, 0, 15) SHUFV(5, 3, 2, 15) SHUFV(6, 5, 4, 16) SU1Q(6, 0, GP3)

static inline void dw_finish_fit(const int32_t *bfp, const float *flp, uint8_t *o, int anc)
{
	register const void *b __asm__("$9") = bfp;
	register const void *f __asm__("$10") = flp;
	register void *p __asm__("$11") = o;

	if (anc)
		__asm__ volatile(DWF_S1 DWF_S2 DWF_NARROW : : "r"(b), "r"(f), "r"(p) : "memory");
	else
		__asm__ volatile(DWF_S1 DWF_S1CLAMP DWF_S2 DWF_S2CLAMP DWF_NARROW : : "r"(b), "r"(f), "r"(p) : "memory");
}
#endif

void mx2_dw_lut(const struct mx2dw *d, int stride, int pad, int pad_x, int padval, const uint8_t *x, int H, int W, int ps, const uint8_t *lut,
		uint8_t *q)
{
	int kh = d->kh, kw = d->kw, oc = d->oc, taps = kh * kw, np = d->np, ng = d->ng;
	int OH = (H + 2 * pad + pad_x - kh) / stride + 1;
	int OW = (W + 2 * pad + pad_x - kw) / stride + 1;
	uint8_t padb[16] __attribute__((aligned(16)));
#if CONV_HAVE_MXU2
	static const int perm[16] = { 0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15 };
	int32_t t[16] __attribute__((aligned(16)));
	const uint8_t *tp[64];
#else
	int32_t acc[2048];
#endif

	(void)np, (void)ng, (void)taps;
	memset(padb, padval, sizeof(padb));
#if CONV_HAVE_MXU2
	int fit = !d->qsum && d->amul != 0.0f && oc % 16 == 0 && ((uintptr_t)q & 15) == 0;

	/* the vector constants live in registers the loops below never touch: loaded once */
	if (d->qsum)
		qs_begin();
	else
		rq_begin();
	dw_begin();
	if (fit)
		dw_begin_fit(d->amul);
#endif
	for (int oy = 0; oy < OH; oy++)
		for (int ox = 0; ox < OW; ox++) {
			uint8_t *o = q + ((long)oy * OW + ox) * oc;
#if CONV_HAVE_MXU2
			for (int ky = 0; ky < kh; ky++)
				for (int kx = 0; kx < kw; kx++) {
					int iy = oy * stride + ky - pad, ix = ox * stride + kx - pad;

					tp[ky * kw + kx] = iy < 0 || iy >= H || ix < 0 || ix >= W ? NULL : x + ((long)iy * W + ix) * ps;
				}
			for (int g = 0; g < ng; g++) {
				dw_zero();
				for (int p = 0; p < np; p++) {
					const uint8_t *a = tp[2 * p] ? tp[2 * p] + 16 * g : padb;
					const uint8_t *b = 2 * p + 1 < taps ? (tp[2 * p + 1] ? tp[2 * p + 1] + 16 * g : padb) : padb;

					dw_pair(a, b, d->wi + ((long)g * np + p) * 32);
				}
				if (d->qsum) {		/* lut is the post table here (or NULL) */
					dw_finish_qs(d->bfp + 16 * g, d->flp + 16 * g, d->tp + 16 * g, t);
					for (int k = 0; k < 16; k++)
						o[16 * g + perm[k]] = lut ? lut[t[k]] : (uint8_t)t[k];
				} else if (fit) {
					dw_finish_fit(d->bfp + 16 * g, d->flp + 16 * g, o + 16 * g, d->anc);
				} else {
					dw_finish(d->bfp + 16 * g, d->flp + 16 * g, t);
					for (int k = 0; k < 16; k++)
						o[16 * g + perm[k]] = lut[t[k] + 1];
				}
			}
#else
			memset(acc, 0, sizeof(int32_t) * (size_t)oc);
			for (int ky = 0; ky < kh; ky++)
				for (int kx = 0; kx < kw; kx++) {
					int iy = oy * stride + ky - pad, ix = ox * stride + kx - pad;
					const int8_t *wr = d->w + ((long)ky * kw + kx) * oc;

					for (int c = 0; c < oc; c++)
						acc[c] += wr[c] * (iy < 0 || iy >= H || ix < 0 || ix >= W ? padval : x[((long)iy * W + ix) * ps + c]);
				}
			if (d->qsum) {
				for (int c = 0; c < oc; c++) {
					int v = qs_one((int32_t)(4u * (uint32_t)acc[c] + (uint32_t)d->b0[c]), 1.0f / (float)d->t0[c], d->t0[c]);

					o[c] = lut ? lut[v] : (uint8_t)v;
				}
			} else {
				rq_row(acc, d->b0, d->fl0, lut, o, oc);
			}
#endif
		}
}

/* ------------------------------------------------------------------------------------------------
 * average pool: bytes zero-extended to halfwords (SHUFV against zero), summed, + n / 2, >> log2(n) (n <= 16: the sum is at most 4080),
 * narrowed back with SHUFV. v0 / v1 = the sums of channels 0..7 / 8..15, v2 = a tap, v3 / v4 = its halfwords, v5 = 0, v6 = n / 2,
 * v7 / v8 = the zero-extension controls, v9 = the narrowing control. */
#if CONV_HAVE_MXU2
static const uint8_t ap_sel[3][16] __attribute__((aligned(16))) = {
	{ 0, 1, 2, 1, 4, 1, 6, 1, 8, 1, 10, 1, 12, 1, 14, 1 },		/* halfwords of bytes 0..7 (cat[2i] = t[i]; byte 1 of cat is zero) */
	{ 16, 1, 18, 1, 20, 1, 22, 1, 24, 1, 26, 1, 28, 1, 30, 1 },	/* bytes 8..15 */
	{ 0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29 },	/* low bytes of the halfwords of t, then of s */
};
#endif

int mx2_avgpool(const uint8_t *x, int H, int W, int C, int kh, int kw, int stride, uint8_t *y)
{
#if CONV_HAVE_MXU2
	int n = kh * kw, sh = n == 1 ? 0 : n == 2 ? 1 : n == 4 ? 2 : n == 8 ? 3 : n == 16 ? 4 : -1;
	int OH = (H - kh) / stride + 1, OW = (W - kw) / stride + 1;
	register const void *c0 __asm__("$8") = ap_sel[0];
	register const void *c1 __asm__("$9") = ap_sel[1];
	register const void *c2 __asm__("$10") = ap_sel[2];

	if (sh < 0 || C % 16 || C > 4096 || H < kh || W < kw || stride < 1 || ((uintptr_t)x & 15) || ((uintptr_t)y & 15))
		return -1;
	__asm__ volatile(LU1Q(7, 0, GP0) LU1Q(8, 0, GP1) LU1Q(9, 0, GP2) LI(5, 0, DF_H) : : "r"(c0), "r"(c1), "r"(c2) : "memory");
	{
		int16_t half[8] __attribute__((aligned(16)));
		register const void *hp __asm__("$8") = half;

		for (int i = 0; i < 8; i++)
			half[i] = (int16_t)(n / 2);
		__asm__ volatile(LU1Q(6, 0, GP0) : : "r"(hp), "m"(half) : "memory");
	}
	for (int oy = 0; oy < OH; oy++)
		for (int ox = 0; ox < OW; ox++) {
			uint8_t *yo = y + ((long)oy * OW + ox) * C;

			for (int c = 0; c < C; c += 16) {
				register const uint8_t *p __asm__("$8");
				register uint8_t *q __asm__("$9") = yo + c;

				__asm__ volatile(ADD(0, 6, 5, DF_H) ADD(1, 6, 5, DF_H) ::: "memory");	/* the sums start at n / 2 */
				for (int ky = 0; ky < kh; ky++)
					for (int kx = 0; kx < kw; kx++) {
						p = x + (((long)oy * stride + ky) * W + (long)ox * stride + kx) * C + c;
						__asm__ volatile(LU1Q(2, 0, GP0) SHUFV(3, 5, 2, 7) SHUFV(4, 5, 2, 8) ADD(0, 0, 3, DF_H) ADD(1, 1, 4, DF_H) : : "r"(p) : "memory");
					}
				if (sh)
					__asm__ volatile(SRAI(0, 0, 1, DF_H) SRAI(1, 1, 1, DF_H) ::: "memory");
				if (sh > 1)
					__asm__ volatile(SRAI(0, 0, 1, DF_H) SRAI(1, 1, 1, DF_H) ::: "memory");
				if (sh > 2)
					__asm__ volatile(SRAI(0, 0, 1, DF_H) SRAI(1, 1, 1, DF_H) ::: "memory");
				if (sh > 3)
					__asm__ volatile(SRAI(0, 0, 1, DF_H) SRAI(1, 1, 1, DF_H) ::: "memory");
				__asm__ volatile(SHUFV(2, 1, 0, 9) SU1Q(2, 0, GP1) : : "r"(q) : "memory");
			}
		}
	return 0;
#else
	(void)x, (void)H, (void)W, (void)C, (void)kh, (void)kw, (void)stride, (void)y;
	return -1;
#endif
}
