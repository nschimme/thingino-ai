/*
 * mx2test: conv_mxu2 against a naive int32 conv (conv_cpu's arithmetic) on random and extreme data:
 * odd shapes (ic not a multiple of 16, oc not a multiple of 4, strides, pads incl. the asymmetric
 * pad_x, 1x1, 3x3, 5x5), weights +-127, codes 0/255, padval 0..255. Built with -DOGX_MXU2 on the
 * T31 it tests the SIMD kernel; on the host the portable one.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "conv_mxu2.h"
#include "nnacpu.h"

static unsigned rs = 12345;
static unsigned rnd(void) { rs = rs * 1664525u + 1013904223u; return rs >> 8; }


/* mx2_requant_lut (float clamp + cvt.w.s, unrolled) against nna_requant_silu on random sums, biases, scales (incl. values
 * far outside the table domain) and random tables */
static int rq_test(int cases)
{
	static uint8_t lut[NNA_SILU_LUT];
	int bad = 0;

	for (int n = 0; n < cases; n++) {
		int16_t raw[64];
		struct nna_silu tb;
		int npx = 1 + rnd() % 40, noc = 1 + rnd() % 70;
		int32_t *S = malloc(sizeof(int32_t) * (size_t)npx * noc), B[70];
		float Fl[70];
		uint8_t *a = malloc((size_t)npx * noc), *b = malloc((size_t)npx * noc);
		int mag = rnd() % 6;

		for (int i = 0; i < 32; i++)
			raw[32 + i] = (int16_t)(rnd() % 30000 - 2000), raw[i] = (int16_t)(rnd() % 8000 - 3000);
		nna_silu_load(&tb, raw);
		nna_silu_lut(&tb, lut);
		for (int c = 0; c < noc; c++) {
			B[c] = (int32_t)(rnd() % 200000) - 100000;
			Fl[c] = (float)(1 + rnd() % 100000) / 100000.0f * (mag == 0 ? 0.001f : mag == 1 ? 0.02f : mag == 2 ? 1.0f : mag == 3 ? 300.0f : mag == 4 ? 1e-12f : 1e9f);
		}
		for (long i = 0; i < (long)npx * noc; i++)
			S[i] = (int32_t)(rnd() % 4 ? (int)(rnd() % 400000) - 200000 : (int)(rnd() << 8) >> (rnd() % 8));
		for (long i = 0; i < (long)npx * noc; i += 5)	/* |S + B| beyond 2^24: int -> float rounds */
			S[i] = (int32_t)(((unsigned)rnd() << 8) ^ rnd());
		if (n & 1)	/* aim sums at x = k + 0.5 (rounding ties), +-2 codes, incl. huge V when Fl is tiny */
			for (long i = 0; i < (long)npx * noc; i++) {
				int c = (int)(i % noc);
				double h = (double)(rnd() % 33000) - 100.5 + (rnd() % 8 == 0 ? 0.0 : (double)(rnd() % 2) * 0.0), V = h / Fl[c] - B[c];

				if (V > -2.0e9 && V < 2.0e9)
					S[i] = (int32_t)V + (int32_t)(rnd() % 5) - 2;
			}
		nna_requant_silu(S, npx, noc, B, Fl, &tb, a);
		mx2_requant_lut(S, npx, noc, B, Fl, lut, b);
		if (memcmp(a, b, (size_t)npx * noc)) {
			printf("DIFF requant case %d (noc %d mag %d)\n", n, noc, mag);
			bad++;
		}
		free(S), free(a), free(b);
	}
	printf("mx2test: requant %d cases, %d differ\n", cases, bad);
	return bad;
}

/* nna_requant_qsum (float reciprocal + exact remainder) against the 64-bit definition: random sums, B and T, sums
 * aimed at the multiples of T (the floor edges) and at the clamp, 32-bit overflow included */
static int qsum_test(int cases)
{
	int bad = 0;

	for (int n = 0; n < cases * 40; n++) {
		enum { NC = 16, NP = 64 };
		int32_t S[NP * NC], B[NC], T[NC];
		uint8_t a[NP * NC], b[NP * NC], post[256];
		int wide = n % 7 == 0;

		for (int c = 0; c < NC; c++) {
			int sh = rnd() % 26;

			T[c] = 1 + (int32_t)(rnd() % (1u << sh));
			B[c] = (int32_t)((((unsigned)rnd() << 8) ^ rnd()) >> (wide ? 0 : 6 + rnd() % 8)) * (rnd() & 1 ? 1 : -1);
		}
		for (int p = 0; p < NP; p++)
			for (int c = 0; c < NC; c++) {
				int64_t k = (int64_t)(rnd() % 700) - 350, r = k * T[c] + (rnd() % 3) - 1;	/* r = 4 S + B near a multiple of T */

				S[p * NC + c] = p % 4 == 0 ? (int32_t)(((unsigned)rnd() << 8) ^ rnd()) >> (rnd() % 28) : (int32_t)((r - B[c]) / 4);
			}
		for (int i = 0; i < 256; i++)
			post[i] = (uint8_t)rnd();
		nna_requant_qsum_ref(S, NP, NC, B, T, n & 1 ? post : NULL, a);
		nna_requant_qsum(S, NP, NC, B, T, n & 1 ? post : NULL, b);
		if (memcmp(a, b, sizeof(a))) {
			printf("DIFF qsum case %d\n", n);
			bad++;
		}
	}
	printf("qsum requant: %d cases, %d differ\n", cases * 40, bad);
	return bad;
}

/* the fused depthwise conv + requant against mx2_dw + mx2_requant_lut: kernels 1..5, strides, pads (asymmetric too), extreme data */
static int dw_test(int cases)
{
	static uint8_t lut[NNA_SILU_LUT];
	int bad = 0, done = 0;

	for (int n = 0; n < cases; n++) {
		static const int ks[] = { 1, 3, 3, 3, 5, 7 }, ocs[] = { 16, 16, 32, 48, 64, 128 };
		int kh = ks[rnd() % 6], kw = rnd() % 4 ? kh : ks[rnd() % 6], oc = ocs[rnd() % 6], stride = 1 + rnd() % 2;
		int pad = kh > 1 ? (int)(rnd() % 3) : 0, px = kh > 1 && rnd() % 3 == 0 ? 1 : 0;
		int H = 1 + rnd() % 14, W = 1 + rnd() % 14, ps = oc + (rnd() % 4 == 0 ? 16 : 0), padval = rnd() % 4 ? (int)(rnd() % 256) : (rnd() & 1 ? 0 : 255);
		int mode = rnd() % 4;

		if (kw != kh && pad >= kw)
			pad = 0;
		if (H + 2 * pad + px < kh || W + 2 * pad + px < kw)
			continue;
		int OH = (H + 2 * pad + px - kh) / stride + 1, OW = (W + 2 * pad + px - kw) / stride + 1;
		int8_t *w = malloc((size_t)kh * kw * oc);
		uint8_t *x = malloc((size_t)H * W * ps), *qa = malloc((size_t)OH * OW * oc), *qb = malloc((size_t)OH * OW * oc);
		int32_t *S = malloc(sizeof(int32_t) * (size_t)OH * OW * oc), *B = malloc(sizeof(int32_t) * (size_t)oc);
		float *Fl = malloc(sizeof(float) * (size_t)oc), mag = rnd() % 3 == 0 ? 0.002f : rnd() % 2 ? 0.02f : 0.3f;

		for (long i = 0; i < (long)kh * kw * oc; i++)
			w[i] = mode == 0 ? (int8_t)((int)(rnd() % 255) - 127) : mode == 1 ? (rnd() & 1 ? 127 : -127) : mode == 2 ? 127 : -127;
		for (long i = 0; i < (long)H * W * ps; i++)
			x[i] = mode == 0 ? (uint8_t)rnd() : mode == 1 ? (rnd() & 1 ? 255 : 0) : mode == 2 ? 0 : 255;
		if (mode == 2)
			padval = 0;
		if (mode == 3)
			padval = 255;
		for (int i = 0; i < NNA_SILU_LUT; i++)
			lut[i] = (uint8_t)rnd();
		for (int o = 0; o < oc; o++)
			B[o] = (int32_t)(rnd() % 20000) - 10000, Fl[o] = (float)(1 + rnd() % 1000) / 1000.0f * mag;
		mx2_dw(w, kh, kw, stride, pad, px, padval, oc, x, H, W, ps, S);
		mx2_requant_lut(S, OH * OW, oc, B, Fl, lut, qa);
		struct mx2dw d;

		if (mx2_dw_prepare(&d, w, kh, kw, oc, B, Fl)) {
			printf("dw prepare failed\n");
			return 1;
		}
		mx2_dw_lut(&d, stride, pad, px, padval, x, H, W, ps, lut, qb);
		if (memcmp(qa, qb, (size_t)OH * OW * oc)) {
			printf("DIFF dw case %d: %dx%d/%d pad %d+%d oc %d on %dx%d ps %d padval %d mode %d\n", n, kh, kw, stride, pad, px, oc, H, W, ps, padval, mode);
			bad++;
		}
		{	/* the fitted stage 2 (vector path, the lane permutation folded into the narrowing): byte-equal to mx2_requant_lut on the same table */
			static uint8_t flut[NNA_SILU_LUT];
			struct nna_silu tb;
			uint8_t *qc0 = malloc((size_t)OH * OW * oc + 32), *qc = (uint8_t *)(((uintptr_t)qc0 + 15) & ~(uintptr_t)15);

			for (int i = 0; i < 32; i++)
				tb.dy[i] = 1020, tb.y[i] = (int16_t)(1020 * i);
			nna_silu_lut(&tb, flut);
			d.amul = mx2_fit_requant(flut, 1020, &d.anc);
			mx2_requant_lut(S, OH * OW, oc, B, Fl, flut, qa);
			mx2_dw_lut(&d, stride, pad, px, padval, x, H, W, ps, flut, qc);
			if (d.amul == 0.0f || memcmp(qa, qc, (size_t)OH * OW * oc)) {
				printf("DIFF dw fitted case %d: %dx%d/%d pad %d+%d oc %d on %dx%d ps %d padval %d mode %d (amul %g)\n", n, kh, kw, stride, pad, px, oc, H, W, ps, padval, mode, d.amul);
				bad++;
			}
			free(qc0);
		}
		{
			int32_t *Tq = malloc(sizeof(int32_t) * (size_t)oc);
			uint8_t post[256];

			for (int i = 0; i < 256; i++)
				post[i] = (uint8_t)rnd();
			for (int o = 0; o < oc; o++)
				Tq[o] = 1 + (int32_t)(rnd() % (1u << (rnd() % 22))), B[o] = (int32_t)(rnd() % 2000000) - 1000000;
			if (mx2_qsum_safe(w, kh * kw, oc, 1, B, Tq)) {
				struct mx2dw dq;

				if (mx2_dw_prepare_qsum(&dq, w, kh, kw, oc, B, Tq)) {
					printf("dw qsum prepare failed\n");
					return 1;
				}
				nna_requant_qsum_ref(S, OH * OW, oc, B, Tq, n & 1 ? post : NULL, qa);
				mx2_dw_lut(&dq, stride, pad, px, padval, x, H, W, ps, n & 1 ? post : NULL, qb);
				if (memcmp(qa, qb, (size_t)OH * OW * oc)) {
					printf("DIFF dw qsum case %d: %dx%d/%d pad %d+%d oc %d on %dx%d\n", n, kh, kw, stride, pad, px, oc, H, W);
					bad++;
				}
				mx2_dw_free(&dq);
			}
			free(Tq);
		}
		done++;
		mx2_dw_free(&d), free(w), free(x), free(qa), free(qb), free(S), free(B), free(Fl);
	}
	printf("mx2test: fused depthwise %d cases, %d differ\n", done, bad);
	return bad;
}

/* the fitted stage 2 of the table requant (vector path on the MXU2): the slopes of yoloxn's tables that fit (1020 is 99 of its 111 convs), every t in
 * -1 .. 32767 through mx2_requant_fit with Fl = 1, B = 0 so that t = S; and a table that cannot fit (y[5] off by one), which must stay on the LUT */
static int fit_test(void)
{
	static const int ds[] = { 1020, 809, 877, 154, 735, 1024, 500 };
	static uint8_t lut[NNA_SILU_LUT];
	int bad = 0, cases = 0;
	enum { NPX = 32769, OC = 32 };
	int32_t *S = malloc(sizeof(int32_t) * NPX * OC), B[OC] = { 0 };
	uint8_t *q0 = malloc(NPX * OC + 32), *q = (uint8_t *)(((uintptr_t)q0 + 15) & ~(uintptr_t)15);
	float Fl[OC];

	for (int c = 0; c < OC; c++)
		Fl[c] = 1.0f;
	for (int c = 0; c < NPX * OC; c++)
		S[c] = c / OC - 1;
	for (size_t k = 0; k < sizeof ds / sizeof *ds; k++)
		for (int pert = 0; pert < 2; pert++) {
			struct nna_silu tb;
			float a;
			int anc;

			for (int i = 0; i < 32; i++)
				tb.dy[i] = (int16_t)ds[k], tb.y[i] = (int16_t)(ds[k] * i);
			if (pert)
				tb.y[5]++;
			nna_silu_lut(&tb, lut);
			a = mx2_fit_requant(lut, ds[k], &anc);
			for (int noc = 16; noc <= OC; noc += 16)
				for (int off = 0; off < 2; off++) {	/* off 1: q unaligned, must fall back to the LUT */
					uint8_t *qq = q + off;
					long nd = 0;

					memset(q, 0xaa, NPX * OC + 16);
					for (int p = 0; p < NPX; p++)	/* rows of noc: S holds t = p - 1 in every channel */
						mx2_requant_fit(S + (long)p * OC, 1, noc, B, Fl, lut, a, anc, qq + (long)p * noc);
					for (int p = 0; p < NPX; p++)
						for (int c = 0; c < noc; c++)
							nd += qq[(long)p * noc + c] != lut[p];
					{	/* sums far outside the table domain, and around the clamp edges (t rounds to 32767 / 32768) */
						static const int32_t ex[] = { -2147483647 - 1, -1073741824, -100000, -1000, -2, -1, 0, 1, 32766, 32767, 32768, 32769, 40000, 100000, 1073741823, 2147483647 };

						for (size_t e = 0; e < sizeof ex / sizeof *ex; e++) {
							int32_t Sx[32];
							uint8_t qx[32 + 16] __attribute__((aligned(16)));
							int tt = (int)(ex[e] < -1 ? -1 : ex[e] > 32767 ? 32767 : ex[e]);

							for (int c = 0; c < 32; c++)
								Sx[c] = ex[e];
							memset(qx, 0xaa, sizeof qx);
							mx2_requant_fit(Sx, 1, noc, B, Fl, lut, a, anc, qx + off);
							for (int c = 0; c < noc; c++)
								if (qx[off + c] != lut[tt + 1]) {
									nd++;
									if (nd < 4)
										printf("  extra S %d: got %u want %u\n", (int)ex[e], qx[off + c], lut[tt + 1]);
									break;
								}
						}
					}
					if (nd) {
						printf("DIFF fit d %d pert %d noc %d off %d (amul %.9g): %ld bytes\n", ds[k], pert, noc, off, a, nd);
						bad++;
					}
					cases++;
				}
			if (pert && a != 0.0f) {
				printf("fit accepted a table it does not match (d %d)\n", ds[k]);
				bad++;
			}
			if (!pert && a == 0.0f && ds[k] != 735 && ds[k] != 500 && ds[k] != 1024)
				printf("note: d %d did not fit\n", ds[k]);
		}
	free(S), free(q0);
	printf("mx2test: fitted stage 2 %d cases, %d differ\n", cases, bad);
	return bad;
}

/* the average pool against the scalar definition (ogx.c): q = (sum + n / 2) / n */
static int ap_test(int cases)
{
	int bad = 0, done = 0;

	for (int n = 0; n < cases; n++) {
		static const int ks[] = { 1, 2, 2, 2, 4 }, cs[] = { 16, 32, 48, 64, 128 };
		int k = ks[rnd() % 5], kw = rnd() % 3 ? k : ks[rnd() % 5], C = cs[rnd() % 5], s = 1 + rnd() % 2, H = k + rnd() % 12, W = kw + rnd() % 12;
		int OH = (H - k) / s + 1, OW = (W - kw) / s + 1, nn = k * kw;
		uint8_t *x0 = malloc((size_t)H * W * C + 32), *y0 = malloc((size_t)OH * OW * C + 32), *r = malloc((size_t)OH * OW * C);
		uint8_t *x = (uint8_t *)(((uintptr_t)x0 + 15) & ~(uintptr_t)15), *y = (uint8_t *)(((uintptr_t)y0 + 15) & ~(uintptr_t)15);
		int mode = rnd() % 3;

		if (nn > 16 || (nn & (nn - 1)))
			goto next;
		for (long i = 0; i < (long)H * W * C; i++)
			x[i] = mode == 0 ? (uint8_t)rnd() : mode == 1 ? 255 : (rnd() & 1 ? 255 : 0);
		for (int oy = 0; oy < OH; oy++)
			for (int ox = 0; ox < OW; ox++)
				for (int c = 0; c < C; c++) {
					int a = nn / 2;

					for (int ky = 0; ky < k; ky++)
						for (int kx = 0; kx < kw; kx++)
							a += x[(((long)oy * s + ky) * W + ox * s + kx) * C + c];
					r[((long)oy * OW + ox) * C + c] = (uint8_t)(a / nn);
				}
		memset(y, 0x55, (size_t)OH * OW * C);
		if (mx2_avgpool(x, H, W, C, k, kw, s, y) == 0) {
			done++;
			if (memcmp(y, r, (size_t)OH * OW * C)) {
				printf("DIFF avgpool %dx%d/%d C %d on %dx%d mode %d\n", k, kw, s, C, H, W, mode);
				bad++;
			}
		}
next:
		free(x0), free(y0), free(r);
	}
	printf("mx2test: avgpool %d cases (%d on the vector path), %d differ\n", cases, done, bad);
	return bad;
}

int main(int argc, char **argv)
{
	int cases = argc > 1 ? atoi(argv[1]) : 300, bad = 0, done = 0;

	for (int n = 0; n < cases; n++) {
		static const int ks[] = { 1, 1, 3, 3, 3, 5 }, ics[] = { 1, 3, 8, 16, 17, 32, 48, 64, 130 }, ocs[] = { 1, 2, 4, 5, 16, 18, 24, 32, 33 };
		int kh = ks[rnd() % 6], kw = rnd() % 4 ? kh : ks[rnd() % 6], ic = ics[rnd() % 9], oc = ocs[rnd() % 9];
		int stride = 1 + rnd() % 2, pad = kh > 1 ? (int)(rnd() % 3) : 0, px = kh > 1 && rnd() % 3 == 0 ? 1 : 0;
		int H = 1 + rnd() % 20, W = 1 + rnd() % 20, ps = ic + (rnd() % 4 == 0 ? 3 : 0), padval = rnd() % 4 ? (int)(rnd() % 256) : (rnd() & 1 ? 0 : 255);
		int mode = rnd() % 4;	/* 0 random, 1 extreme +-127 with x 0/255, 2 all +127 x 0, 3 all -127 x 0 */
		int OH, OW;

		if (kw != kh && pad >= kw)
			pad = 0;
		if (H + 2 * pad + px < kh || W + 2 * pad + px < kw)
			continue;
		OH = (H + 2 * pad + px - kh) / stride + 1, OW = (W + 2 * pad + px - kw) / stride + 1;
		int8_t *w = malloc((size_t)kh * kw * oc * ic);
		uint8_t *x = malloc((size_t)H * W * ps);
		int32_t *S = malloc(sizeof(int32_t) * (size_t)OH * OW * oc), *R = malloc(sizeof(int32_t) * (size_t)OH * OW * oc);

		for (long i = 0; i < (long)kh * kw * oc * ic; i++)
			w[i] = mode == 0 ? (int8_t)((int)(rnd() % 255) - 127) : mode == 1 ? (rnd() & 1 ? 127 : -127) : mode == 2 ? 127 : -127;
		for (long i = 0; i < (long)H * W * ps; i++)
			x[i] = mode == 0 ? (uint8_t)rnd() : mode == 1 ? (rnd() & 1 ? 255 : 0) : mode == 2 ? 0 : 255;
		if (mode == 2)		/* worst case of the pair sum: w 127, x code 0 (xs -128) */
			padval = 0;
		if (mode == 3)
			padval = 255;
		for (int oy = 0; oy < OH; oy++)
			for (int ox = 0; ox < OW; ox++)
				for (int o = 0; o < oc; o++) {
					int32_t s = 0;

					for (int ky = 0; ky < kh; ky++)
						for (int kx = 0; kx < kw; kx++)
							for (int i = 0; i < ic; i++) {
								int iy = oy * stride + ky - pad, ix = ox * stride + kx - pad;
								int v = iy < 0 || iy >= H || ix < 0 || ix >= W ? padval : x[((long)iy * W + ix) * ps + i];

								s += w[(((long)ky * kw + kx) * oc + o) * ic + i] * v;
							}
					R[((long)oy * OW + ox) * oc + o] = s;
				}
		struct mx2conv c;

		if (mx2_prepare(&c, w, kh, kw, oc, ic)) {
			printf("prepare failed\n");
			return 1;
		}
		void *sc = malloc(mx2_scratch_bytes(&c, oc));

		mx2_conv(&c, kh, kw, stride, pad, px, padval, oc, ic, x, H, W, ps, S, sc);
		long nd = 0;

		for (long i = 0; i < (long)OH * OW * oc; i++)
			nd += S[i] != R[i];
		if (nd) {
			printf("DIFF case %d: %dx%d/%d pad %d+%d %d->%d on %dx%d ps %d padval %d mode %d: %ld of %ld\n", n, kh, kw, stride, pad, px, ic, oc, H, W, ps, padval, mode, nd, (long)OH * OW * oc);
			bad++;
		}
		{	/* the fused conv + table requant must equal mx2_conv followed by mx2_requant_lut, byte for byte */
			static uint8_t lut[NNA_SILU_LUT];
			int32_t *Bq = malloc(sizeof(int32_t) * (size_t)oc);
			float *Fq = malloc(sizeof(float) * (size_t)oc);
			uint8_t *qa = malloc((size_t)OH * OW * oc), *qb = malloc((size_t)OH * OW * oc);
			float mag = rnd() % 3 == 0 ? 0.0005f : rnd() % 2 ? 0.01f : 0.2f;

			for (int i = 0; i < NNA_SILU_LUT; i++)
				lut[i] = (uint8_t)rnd();
			for (int o = 0; o < oc; o++)
				Bq[o] = (int32_t)(rnd() % 20000) - 10000, Fq[o] = (float)(1 + rnd() % 1000) / 1000.0f * mag;
			struct mx2rq rq = { Bq, Fq, lut, 0, NULL, NULL, 0.0f, 0 };

			mx2_requant_lut(S, OH * OW, oc, Bq, Fq, lut, qa);
			mx2_conv_lut(&c, kh, kw, stride, pad, px, padval, oc, ic, x, H, W, ps, &rq, qb, sc);
			if (memcmp(qa, qb, (size_t)OH * OW * oc)) {
				printf("DIFF fused case %d: %dx%d/%d pad %d+%d %d->%d on %dx%d\n", n, kh, kw, stride, pad, px, ic, oc, H, W);
				bad++;
			}
			free(Bq), free(Fq), free(qa), free(qb);
		}
		{	/* act 6: the fused vector requant against the 64-bit definition */
			int32_t *Bq = malloc(sizeof(int32_t) * (size_t)oc), *Tq = malloc(sizeof(int32_t) * (size_t)oc);
			uint8_t post[256], *qa = malloc((size_t)OH * OW * oc), *qb = malloc((size_t)OH * OW * oc);

			for (int i = 0; i < 256; i++)
				post[i] = (uint8_t)rnd();
			for (int o = 0; o < oc; o++) {
				int sh = rnd() % 22;

				Tq[o] = 1 + (int32_t)(rnd() % (1u << sh)), Bq[o] = (int32_t)(rnd() % 2000000) - 1000000;
			}
			if (mx2_qsum_safe(w, kh * kw, oc, ic, Bq, Tq)) {
				struct mx2rq rq = { Bq, NULL, NULL, 1, Tq, n & 1 ? post : NULL, 0.0f, 0 };

				nna_requant_qsum_ref(S, OH * OW, oc, Bq, Tq, rq.post, qa);
				mx2_conv_lut(&c, kh, kw, stride, pad, px, padval, oc, ic, x, H, W, ps, &rq, qb, sc);
				if (memcmp(qa, qb, (size_t)OH * OW * oc)) {
					printf("DIFF fused qsum case %d: %dx%d/%d pad %d+%d %d->%d on %dx%d\n", n, kh, kw, stride, pad, px, ic, oc, H, W);
					bad++;
				}
			}
			free(Bq), free(Tq), free(qa), free(qb);
		}
		done++;
		mx2_free(&c), free(sc), free(w), free(x), free(S), free(R);
	}
	bad += dw_test(cases);
	bad += rq_test(cases);
	bad += qsum_test(cases);
	bad += fit_test();
	bad += ap_test(cases);
	printf("mx2test: %d cases, %d differ%s\n", done, bad, CONV_HAVE_MXU2 ? " (MXU2 kernel)" : " (portable)");
	return bad != 0;
}
