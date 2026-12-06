# OGX (onnx2ogx): state and next steps

OGX runs a general ONNX model on the Ingenic T41 NNA (and on the T31 MXU2 and a scalar C fallback)
without going through the closed `magik` toolchain: `convert.py` turns an ONNX model into an `.ogx`
blob, `tools/ogx/ogx.c` executes it. This file is the short status for whoever resumes the work (it is removed before merge: see the last step
below). The long lab notebook is `docs/ogx-notes.md` (read its last two sections; the earlier ones are history). Format, API and package
documents live in `docs/` (`ogx-format.md`, `ogx-nn-api.md`, `ogx-package.md`, `ogx-t31.md`).

## What exists

| Piece | Where |
|---|---|
| ONNX -> OGX converter (Conv+act fusion, clamp chains, depthwise, grouped, ConvTranspose x2, BatchNorm folding, refusal by op name) | `convert.py`, `quant.py`, `ogx.py` (NumPy golden) |
| Executor: `-e cpu`, `-e mxu2` (T31), `-e oracle` (QEMU NNA, local only), `-e nna` (device) | `tools/ogx/ogx.c`, `ogxmain.c`, `conv_mxu2.c`, `dot_mxu2.c` |
| Generic NN API (`nn_load / nn_inputs / nn_outputs / nn_run / nn_free`) | `tools/ogx/nn.h`, `nn.c`, `docs/ogx-nn-api.md` |
| Model package (build, verify, tamper check) | `mkpackage.py`, `docs/ogx-package.md` |
| Decoders (YOLOv9 DFL, YOLOX anchors) and the one-process pipeline | `tools/ogx/ogxdec*.c`, `tools/ogx/pipeline.c` |
| Regression gates | `yolov9_gate.sh` (`FULL=1`, and `YOLOX="model.onnx model.conf"` also runs `yolox_gate.sh`); `yolox_gate.sh` alone needs `make -C tools/ogx ORACLE=1 ogx` first |

Models: `yoloxn` v1 (Apache-2.0, the default detector) and `yolov9-t` (test model; its weights licence
is unverified). Opt-in `convert.py --qsum` (act 6) lets the NNA requantize.

Network time on a T41, rvd stopped, heads bit-exact against the host CPU run (`-c`: every requant 0 differ):

| Model | Board | OGX default requant | OGX `--qsum` | venus `.bin` (onnaq) |
|---|---|---|---|---|
| yoloxn v1 | T110 | 50.7 ms | 32.2 ms | 55.7 ms (avg, standalone network) |
| yoloxn v1 | Wyze Cam v4 | 50.1 ms | not measured | 55.4 ms (avg) |
| yoloxt v1 | Wyze Cam v4 | 90.6 ms | 60.8 ms | 91.7 ms (avg) |
| yolov9-t | T110 | ~52 ms | not measured | n/a |

`pipeline -e nna` for yoloxn on the T110 is 37.5 ms per frame with `--qsum`. On yoloxt, `--qsum` is about
33% faster than the venus path and as accurate as float (val AP50 person/pet/vehicle .662/.830/.622
against float .661/.840/.622 and onnaq .649/.824/.607), provided the calibration frames are in-domain.
Peak RSS of yoloxt `--qsum` on the v4 is 10.0 MB (14.3 MB before the per-conv weight release). Beside a
live, streaming `rvd` (its own detector off) a 60-minute run showed no NNA resets and both streams held
25 fps; `nn_run` is then about 95 ms because the CPU is shared.

Details, the dropped experiments and the T31 numbers are in `docs/ogx-t31.md`. The gate was last run
green (including the ASan fuzz and the two-run determinism check) on the PR #105 branch.

## Direction (gtxaspec/raptor-hal#30, themactep/thingino-firmware#2367; agreed 2026-12-05)

The NN service is a first-class Raptor daemon next to `rmd`, not a streamer-neutral `nnvd`. Raptor gets
`libraptor_hal_nn` (the tensor API from `docs/ogx-nn-api.md`, backends behind a vtable, post-processing,
host-tested, no IMP dependency). `rvd` adds a low-res raw frame ring on the existing SHM ring code and the
daemon reads it; events go out the way `rmd`'s do; an RSS budget applies and the daemon is off by default
on 64 MB boards. Order of PRs on the Raptor side: (1) `libraptor_hal_nn` with ojzdl wrapped and the
`gtxaspec/raptor-hal#26` decode, (2) onna (`gtxaspec/raptor-hal#25`) behind it, (3) the `rvd` frame ring, (4) the daemon, (5) **an OGX backend once PR
#105 settles**. The converter and package format stay here until it is decided where they live. OGX work in
this repo should therefore keep `nn.h` backend-neutral and not grow IMP or raptor dependencies.

## Next steps

- **T31: freeze `ojzdl`, OGX is the maintained path (decided with the owner, 2026-12-06).** "Replace" means freeze: no new work in `tools/ojzdl`
  (it stays in the tree; `raptor-hal#31` wraps it as the first backend and it remains the shipping T31 backend until an OGX backend, PR 5 of 5
  above, passes the gate). Target: **about 1.5x `ojzdl` (~150 ms/frame on yoloxn)**; today 285-293 ms against ~103 ms (2.8x), heads bit-exact to `-e cpu`.
  OGX has its own copy of the dot kernels (`tools/ogx/dot_mxu2.c`, `mxu2.h`): all kernel work goes there, never in `tools/ojzdl`.
  Baselines (Wyze v3, yoloxn, `-e mxu2 -T -n 6`): raptor stopped 285.2 ms (conv 273.2); with the `raptor-motion-w` wrapper running 286-294 ms. Always A/B
  back to back in the same state. Peak RSS (VmHWM, a second board): OGX default 9.6 MB, `--qsum` 6.0 MB, ojzdl 3.4 MB; the daemon has an RSS budget
  (themactep/thingino-firmware#2367 gives no number: agree one).
  How to measure: `/etc/init.d/S31raptor stop`, `ogx-t31.mips -e mxu2 -T -n 8 yoloxn.ogx yf400.rgb out` (`-TT` per op), `ojzdlrun.mips -n 20 [-t]
  yoloxn-v1_t31.bin yf400.rgb out`, `/etc/init.d/S31raptor start`. Gate for every step: `-c` 0 differ (yoloxn and yolov9 `full.ogx`), `mx2test` on the
  board and host, heads md5, `nntest-t31.mips -e mxu2 -G`, and `FULL=1 YOLOX=... yolov9_gate.sh` before every push (pull first; Small6oy also pushes here).
  Measured split of the 273 ms conv time (knockout builds, never committed): dot ~125, fused requant ~125, strip fill ~28. `OGX_NOFUSE=1` does not isolate
  them (writing int32 sums costs ~195 ms).
  **Done (2026-12-06):** B1a shared identical SiLU LUTs between convs (VmHWM 9.7 -> 6.6 MB on the v3); B1b vector stage 2 for tables that fit
  `clamp(rint(f32(t) * a), 0, 255)` (`mx2_fit_requant`, checked over all 32,770 `t` at load; 102 of yoloxn's 111 SiLU-act convs fit; ops 32, 61, 65, 81,
  86, 91, 96, 113, 124 do not and keep the LUT; the fused depthwise path is not vectorized yet): **287.8 -> 258.6 ms** (conv 270 -> 240), heads
  md5-identical, `-c` 114/114, `mx2test` on the board 0 differ. New baseline for the next steps: 258.6 ms, ~109 ms still to find for 150.
  B1c: the stem (op 0, 3x3/2 over 3 channels) was excluded from the fused path by the NNA's `im2col` flag, so it stored 532,480 int32 sums and requantized
  them through the gather; the mxu2 engine does not use the im2col view, so it now fuses and takes the vector stage 2: **254 -> 245 ms with raptor
  stopped** (`/etc/init.d/S31raptor stop`; with rvd/go2rtc running the same binaries read 330-350 ms, so always stop it and restore it), heads
  md5-identical, `-c` 114/114.
  **Budget at 244 ms (raptor stopped; `-T`, throwaway knockout that skips the strip-path requant, never committed): without it 206.5 ms, so the
  remaining strip requant costs ~37 ms (was ~125 before B1).** The other 206 ms is dot, strip fill (~28), depthwise (its requant is still the LUT), adds and
  concats (~21), and the per-op overhead. To reach 150 ms we need -94 ms: removing the whole remaining strip requant would give 37, so B2 (dot) plus the
  depthwise/fill work must deliver at least ~57 ms more, i.e. the dot kernel must get about 45% faster. That is a stretch (ojzdl does all its 1x1 convs,
  requant included, in ~62 ms). A realistic outcome is ~180-200 ms (1.8-2x ojzdl); say so to the owner before spending weeks on it.
  **Clean `-TT` (raptor stopped, 244.4 ms = `-T`), by class:** depthwise 62.4 ms (37 ops; ojzdl 16.5), 1x1 ic 33-64 50.0 (29), ic <= 32 38.6 (15), ic 65-128
  30.9 (18), ic > 128 21.9 (11), stem 23.0, add 7.0, float head convs 5.6, concat 4.7. ojzdl re-timed in the same state: 100.9 min / 102.1 avg. yolov9 `-c` 139/139
  convs 0 differ, heads md5-identical to the pre-stem-fusion binary.
  **B1d: depthwise stage 2 on the vector path** (the fitted map in the fused depthwise finish, the lane permutation folded into the last SHUFV control,
  the requant constants hoisted out of the pixel loop): **244 -> 226 ms** (raptor stopped; depthwise 63.8 -> 45.1 ms). Exact: `mx2test` fused depthwise
  1273 cases 0 differ on the v3, `-c` 114/114 and 139/139, heads md5-identical. (An earlier A/B here read "no gain": the T31 binary had not been rebuilt, because
  a compile error in `mx2test-t31.mips` stopped `make` before it. Check the file times of what you upload.)
  Depthwise knockouts after that (ms of the 45.1): skipping the finish + store 13.6, skipping `dw_pair` 12.6, fixed tap pointers 4.9, the rest ~14 (zero, loop,
  per-group bias loads). ojzdl does all 37 depthwise ops in 16.5 ms. Per pixel-group (16 channels x 9 taps) we still spend ~350 ns: the MXU2 latency
  chains (one pixel feeds one v0-v3 chain) are the suspect; next try 2-4 pixels per asm statement with independent accumulators.
  **Shape-restricted knockouts (raptor stopped, `-TT -n 8`, throwaway `KO=dot1,fill1,rq1,dots,fills,rqs` flags in `conv_impl`, never committed; 226-228 ms total):**
  1x1 convs 142.5 ms = dot **101.9** + requant (stage 1 + vector stage 2 + store) **40.0** + strip fill **6.6** (+0.7 left); stem 23.5 ms = fill ~11.4 + dot ~8 + requant ~4.5.
  So for 1x1 the fill is not worth chasing; the dot kernel is: 0.30 GMAC in 102 ms = 3.0 GMAC/s against ojzdl's whole 1x1 class (requant included) at 61.7 ms.
  head4x4 does 256 MACs per 40 instructions in its inner chunk (6.4 MAC/instr; ojzdl's PW_STEP ~9) but pays ~70 fixed instructions per 4x4 block
  (16 LI, 4 control loads, the HB_SUM SHUFV/ADD chain, 4 SU1Q), which is ~65% of the work at ic = 16 and ~30% at ic = 64.
  Projection for 150 ms (needs -76 from 226): depthwise rewrite ~-15, stem ~-10, add ~-3, which leaves ~48 for the 1x1 class (142 -> ~95: dot 102 -> ~50
  plus requant 40 -> ~35). Only a 2x faster dot achieves that; the int16-weights / output-channels-in-lanes candidate removes the fixed block cost but has
  the same ~6.4 MAC/instr core, so a realistic outcome is dot ~75 and a total of ~170-175 ms. Benchmark it on the board (standalone harness, end-to-end per op
  incl. requant) before building it into `conv_impl`; `tools/ogx/` deploy with a script that fails the build and checks the md5 on the camera.
  **int16 accumulation across pairs is ruled out (host, exact bound on yoloxn.ogx's weights):** a halfword accumulator over a span of 2K input channels needs
  128 * sum|w| <= 32767 per output channel and aligned span; the largest K that holds is 1 for 72 of the 73 1x1 convs (137.4 of 142.5 ms) and 2 for the other;
  widening only pays at K >= 8. Do not spend more time on it.
  **Paper count, 4 px x 16 oc tile, whole block (head4x4 = 4 o-groups x (40 per 16-ic chunk + ~60 fixed: 16 LI, hsum chain, SU1Q); candidate = outputs in lanes,
  raw x zero-extended with 2 SHUFV, REPI.w + 4 DADDS.w per pixel and input pair, accumulators initialised from B, ~204 per 16-ic chunk + ~16):**
  ic 16: ~400 vs ~220 (1.8x); ic 32: ~560 vs ~428 (1.3x); ic 64: ~880 vs ~836 (1.05x); ic 128: ~1520 vs ~1650 (0.92x: keep head4x4 there). Weighted by class time that
  saves ~9 ms of dot + the 6.6 ms fill + maybe ~10 ms of acc store/reload in the requant: ~25 ms, 1x1 class 142 -> ~117 ms, not ~95.
  **Projection with everything bounded done: 226 - 25 (small-ic 1x1) - 15 (depthwise like ojzdl: weights in registers, one asm per pixel) - 10 (stem) - 3 (add) = ~173 ms
  (1.7x ojzdl). 150 needs a faster dot for ic >= 64 and no known exact way exists on this ISA (see the K bound).** Tell the owner; depthwise / stem / add
  (~28 ms, low risk) come first, the small-ic 1x1 kernel (~25 ms) is a big build for the same.
  **Scoreboard (v3, raptor stopped, `-T`, same session):** reorg head 287.8 -> B1 (shared LUTs + vector stage 2) 258.6 -> stem fused ~245 -> depthwise stage 2 ~226 ->
  trimmed clamps ~221.4 -> head4x4 first chunk without the 16 LI **~219 ms** (`ogx-t31 -T`: yoloxn 218.1; ojzdl 101.6 min / 106.6 avg; yolov9-t 395-398).
  Remaining levers and their estimates: depthwise like ojzdl ~-15, stem ~-10, small-ic 1x1 kernel ~-25, add ~-3, the 9 LUT convs ~-6 => ~160-170 ms at best.
  **yolov9-t vs yoloxn on the T31 (could yolov9 be the path that makes ojzdl obsolete?):** not on this evidence. OGX yolov9-t is 395-398 ms (401 before this session's work;
  conv 365 of 396; 139 convs, 133 with act 3 = the 32-segment piecewise SiLU table, 6 float heads) against 218 ms for yoloxn and 102-107 ms for ojzdl's yoloxn. None of the yoloxn
  requant work applies: `mx2_fit_requant` needs a table of ONE slope (yoloxn's ReLU / linear tables), and yolov9's SiLU tables have 32 different slopes, so the fit refuses and they
  keep the scalar gather through the 32 KB LUT. 35 of its convs have oc not a multiple of 16 (their requant goes through `rq_row`'s 4-wide / scalar tails; 31.8 ms in the `-T` "other oc" split,
  which is a timing split, not proof that they are unfused). Whether ojzdl can run yolov9 on the T31 is UNVERIFIED (the "magik crashes on Resize/Gather" note is about the T41 toolchain;
  raptor-hal#30 lists an open PyTorch -> JZDL converter for the T31); check before claiming it. Accuracy: only agreement-with-float numbers exist for yolov9 here, no labelled AP50, and its
  weights licence is unverified (yoloxn: Apache-2.0, AP50 22.978 vs float 22.489 on 3 classes).
  If yolov9 matters on the T31 the lever is its requant: vectorize the 32-segment piecewise function (a SHUFV 32-entry segment lookup plus a float add; MXU2 float add not yet verified in `mxu2.h`).
  **yolov9-t measured split (v3, raptor stopped, `-TT -n 6` 399 ms; knockouts as for yoloxn, throwaway):** dense kxk convs 271 ms (68%): dot **196**, requant 38, fill 32;
  1x1 convs 66.5: dot 41.5, requant 26, fill ~4; stem 20.5 (fill ~8, dot ~6); **avgpool 14.4 (3 scalar 2x2 AvgPool ops, op 9 alone 8.9 ms)**; float heads 10.5; add 6.6; concat 6.2.
  The dense convs are many and small: 26 of 3x3 16->16 (61 ms), 24 of 24->24 (25.7), 16 of 32->32 (24.7), 10 of 64->64 (94.7). So for yolov9 the dot kernel is the whole story (49% of the
  frame), requant is 64 ms (16%), fill 36 ms (9%), avgpool 14 ms (3.6%); depthwise does not exist in it. yoloxn's gains came from levers yolov9 does not have (single-slope tables,
  depthwise, the NNA im2col flag on the stem) except the shared LUTs, stem fusion and the dot-kernel zeroing, which together took it 401 -> 396 ms.
  Levers for yolov9, in order of certainty: (1) vectorize the 2x2 AvgPool (~-12 ms, exact integer arithmetic, trivial); (2) exact vector SiLU: MXU2 HAS float add (FADD minor 0, FSUB minor 1 in the 3RFP group,
  `target/mips/tcg/mxu2.decode`), so `nna_silu_lut`'s own chain can be done in vector form (sc = min(t >> 10, 31); y = f32(y[sc]) + f32(dy[sc]) * f32(t - 1024 sc) * 2^-10; q = clip8(rint(y * 2^-7)),
  per-lane y[sc] / dy[sc] through SHUFV byte planes of the 32-entry table, exact by construction) but it is ~140 MXU instructions per 16 channels against ~80 scalar ones plus cache misses today,
  so expect ~-30 ms of the 64, not all of it; (3) a direct kxk path that XORs each input tensor once and reads taps from the rows instead of the im2col copy (~-20 of the 36 ms fill, needs one
  tensor-sized scratch: RSS); (4) the dense 3x3 dot itself (196 ms) has no cheap exact lever: the int16 span bound kills ojzdl's trick, and head4x4 is already within ~2x of PW_STEP's rate.
  Realistic: 396 -> ~320 ms for yolov9-t, still 3x ojzdl's yoloxn.
  **Loop interchange in `mx2_dot4x4` (o-group outer, pixel quad inner): yolov9 401 -> ~376 ms, yoloxn 219 -> ~215 ms** (raptor stopped, back to back, heads md5-identical, `mx2test` 1408 cases on the
  board 0 differ). The weight matrix (ocp x kp, up to 55 KB for 96->64 3x3) was being re-read from L2 for every quad of a strip; per group it now stays in L1 (the 32-pixel input strip is ~18 KB).
  After the interchange `STRIP=64` is WORSE (yolov9 ~400: the strip no longer fits L1 with the weights) and `STRIP=16` is the same as 32 within noise: keep 32. Throughput by weight size
  was flat (2.7-3.0 GMAC/s above 16 KB) before the change, so the host-side bin check alone would not have predicted this; measure.
  **Estimate discipline:** measured gains this session have been 35-50% of the estimates (clamps 10 -> 3.5 ms, zeroings 4 -> 2). The remaining estimates (depthwise 15, stem 10, small-ic 1x1 25, add 3,
  LUT convs 6 = ~59 ms) discounted the same way give ~190-200 ms, not 160-170; 150 is unlikely. Do the board harness before the small-ic 1x1 build.
  Next (cheap checks first): `nn_load` time (the fit runs at load), `-TT` for the 9 LUT convs and the depthwise ops; depthwise stage 2 = fold the
  fixed `perm` into the last SHUFV control, then B2.
  Savings needed (as planned before B1): ~135 ms. In order (each: implement, `mx2test`, gate, camera A/B, keep only if faster, own commit):
  1. **B1: vector requant stage 2 (no gather, no per-conv 32 KB LUT).** Stage 1 (`rq_t16`: add, cvt, mul, clamp, cvt, clamp) is already vector; stage 2 is a
     scalar `lut[t+1]` byte gather (+ the t stack store and byte stores) per element. The table is a 32-segment piecewise function (`nna_silu_lut`). Fit, per
     conv at prepare time, a vector-expressible map `t -> byte` (candidate: `clamp(cvtfs(cvts(t + k1) * a) + k2, 0, 255)`, no FADD exists in `mxu2.h`) and verify it
     against the LUT over all 32,770 values of `t`; use it only on a perfect match, else keep the LUT. Exact by construction, no blob change. First report the fit
     pass rate on yoloxn's A_SILU convs (host harness, before any kernel code); it decides the B1/B2 order. Then narrow 4x4 int32 to 16 bytes with SHUFV
     (ojzdl `REQ_OUT` style), one SU1Q to the output, same change in `mx2_dw_lut`, and do not allocate `lutc` for convs that passed. Expected: more than the 36 ms
     gather knockout (it kept the scalar load/store loop), plus ~3.5 MB less RSS. Measure.
  2. **B2: ic <= 64 1x1 kernel** (44 ops, ~130 ms at 0.7-1.6 GMAC/s): the head4x4 kernel pays 16 zeroings, control loads and horizontal lane sums per 4x4
     block. A specialised kernel (in `dot_mxu2.c`) with output channels in lanes and DADDS.w accumulation. Estimate 70 ms (measured-net) to ~130 ms.
  3. Depthwise (47 ms), stem (27 ms, scalar im2col), add (5 ms through a 64 KB LUT). Overlaps B1 for depthwise.
  4. Unproven, time-boxed: int16 accumulation (ojzdl's 1x1 kernel issues one DADDS.h per 16 MACs, ours DOTPS.h + DADDS.w; ~1.4x fewer instructions per MAC, not 2x).
     Needs a worst-case bound (actual weights x full code range, like `mx2_qsum_safe`, never calibration statistics); likely fails with full-range per-channel
     int8 weights. Low-bit codes would need the QAT checkpoint.
  `--qsum` is not a speed route on the T31 (401-413 ms against 287-294); do not promote it.
  Freeze gate: gates green, AP50 22.978 vs float 22.489, <= ~150 ms (or accepted by the owner), RSS within the agreed budget, no build dependency on `tools/ojzdl`
  (done, except `pipeline-t31`'s NV12 resize).
- **Before un-drafting PR #105 (Small6oy's conditions):** post this file's content to the PR description (or an issue), then `git rm` it; the PR must be taken out
  of draft by the owner. Small6oy merges with a merge commit.
- **T41:** the remaining per-op gap to the venus path on yoloxt is the stem (7.0 vs 5.9 ms with `--qsum`).
  `--qsum` is opt-in; making it the default is a decision on the accuracy bar (yoloxn AP50 mean dropped
  0.29 points with it).
- **Converter coverage:** Pad (can fold into a Conv), Reshape, Transpose, more than one input tensor.
- **Accuracy:** an in-domain AP50 set; retune `class_thresholds` when swapping runtimes (OGX scores track
  float, onnaq's run lower); calibrate on in-domain frames (COCO calibration costs ~4.5 dB head SQNR).
- **Determinism:** checked on one host, run to run. Cross-host is not checked (float calibration through
  ONNX Runtime could move a maximum by an LSB).
- **Soak:** OGX inside the real camera process tree under sustained ISP load at night (IR), and more than
  one model at once, are untested. The 60-minute run beside a live stream is reported in PR #105.
- **Packaging:** the reorganisation (tools/ogx, tools/onnx2ogx, eval/, experiments/) is done on this branch. If it
  moves to its own repository, use a history-preserving split of `tools/ogx` and `tools/onnx2ogx`, not a copy.

## Reproduce

```sh
D=$HOME/ogxwork; mkdir -p $D && cd <repo>
pip install --target $D/pylib onnx onnxruntime pillow numpy     # `python3 -I` ignores PYTHONPATH
export PYTHONPATH=$D/pylib
gh release download v2.2 -R dbro/frigate-detector-edgetpu-yolo9 -p yolov9-t-v22-best_320.onnx -D $D/m
python3 tools/onnx2ogx/fetch_eval.py $D/data          # 1300 COCO val2017 images -> cal100 + ev1200 (not committed)
git clone --depth 1 --filter=blob:none --sparse https://github.com/gtxaspec/qemu ~/gitprojects/qemu   # once
git -C ~/gitprojects/qemu sparse-checkout set hw/misc include/hw/misc
M=$D/m/yolov9-t-v22-best_320.onnx
FULL=1 tools/onnx2ogx/yolov9_gate.sh $M $D/data/cal100 $D/data/ev1200
```

The gate calibrates once, checks every cut (`convert.py --strict`, then C cpu / mxu2-ref / oracle against the
golden), converts twice to check determinism, fuzzes corrupted blobs and builds and verifies the package.
`--scales FILE` is read if present (its key hashes the model, input size, calibration files, kmax, zp), else
calibrated and written. On a device, build with `make -C tools/ogx ogx.mips ogx-nna.mips MIPSCC=...`, stop
the camera's own NNA user first (two NNA users wedge the chip), and run `tools/ogx/ogxrun.sh`.

## Conventions and traps

- Run `yolov9_gate.sh` before every commit.
- The oracle's QEMU source is GPL: it stays outside the repo, and `tools/onna/oracle/nnaoracle.*` and built
  binaries are never committed (they are in `.gitignore`).
- Scripted edits should assert they matched exactly once (an unguarded `str.replace` once hid a sign bug).
- `python3 -I` ignores `PYTHONPATH`; the gate runs the converter without `-I`.
- Calibration and evaluation sets must stay disjoint; choose hyperparameters on the first 400 eval images
  and report on the other 800.
- Findings that shaped the design: venus's SiLU table interpolates at segment edges and loses ~16 points of
  recall, so each segment is least-squares fitted instead; clipping scales at p99.9 destroys the strongest
  detections (the converter uses the k-th largest per-image max, kmax 5); fitting the zero point to the
  observed range is worth ~5 points of recall; the DFL decode conv must stay float.
