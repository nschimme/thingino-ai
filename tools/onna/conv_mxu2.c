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
#include "../ojzdl/ojzdl_mxu2.h"
#include "../ojzdl/mxu2.h"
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
	return (size_t)STRIP * (size_t)c->kp + (size_t)STRIP * (size_t)c->ocp * 4 + (size_t)c->ocp * 4 + 16;
}

/* acc[p][o] = sum_k x[p][k] * w[o][k], npx % 4 == 0, kp % 16 == 0, co % 4 == 0 */
static void dot(const int8_t *x, int npx, int kp, const int8_t *w, int co, int32_t *acc)
{
#if CONV_HAVE_MXU2
	ojzdl_head4x4_mxu2(x, (size_t)npx, kp, w, co, acc);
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
static inline void rq_row(const int32_t *s, const int32_t *bf, const float *Fl, const uint8_t *lut, uint8_t *o, int noc);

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
	int32_t *bf = acc + (size_t)STRIP * (size_t)co;		/* B + fold per channel (the fused requant adds them in one go) */

	if (rq)
		for (int o = 0; o < oc; o++)
			bf[o] = (int32_t)((uint32_t)rq->B[o] + (uint32_t)c->fold[o]);

	for (long p0 = 0; p0 < npx; p0 += STRIP) {
		int n = npx - p0 < STRIP ? (int)(npx - p0) : STRIP;
		int n4 = rup(n, 4);

		for (int j = 0; j < n4; j++) {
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
			rq_begin();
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

/* v20 = -1.0f, v21 = 32768.0f, v22 = -1, v23 = 32767 (the dot kernels use the other registers' contents freely: call per strip) */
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

void mx2_requant_lut(const int32_t *S, int npx, int noc, const int32_t *B, const float *Fl, const uint8_t *lut, uint8_t *q)
{
	rq_begin();
	for (int p = 0; p < npx; p++)
		rq_row(S + (long)p * noc, B, Fl, lut, q + (long)p * noc, noc);
}
