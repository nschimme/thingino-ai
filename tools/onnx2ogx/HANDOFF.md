# OGX (onnx2ogx): state and next steps

OGX runs a general ONNX model on the Ingenic T41 NNA (and on the T31 MXU2 and a scalar C fallback)
without going through the closed `magik` toolchain: `convert.py` turns an ONNX model into an `.ogx`
blob, `tools/onna/ogx.c` executes it. This file is the short public status. The long lab notebook is
`README.md` (read its last two sections; the earlier ones are history). Format, API and package
documents live in `docs/` (`ogx-format.md`, `ogx-nn-api.md`, `ogx-package.md`, `ogx-t31.md`).

## What exists

| Piece | Where |
|---|---|
| ONNX -> OGX converter (Conv+act fusion, clamp chains, depthwise, grouped, ConvTranspose x2, BatchNorm folding, refusal by op name) | `convert.py`, `quant.py`, `ogx.py` (NumPy golden) |
| Executor: `-e cpu`, `-e mxu2` (T31), `-e oracle` (QEMU NNA, local only), `-e nna` (device) | `tools/onna/ogx.c`, `ogxmain.c`, `conv_mxu2.c` |
| Generic NN API (`nn_load / nn_inputs / nn_outputs / nn_run / nn_free`) | `tools/onna/nn.h`, `nn.c`, `docs/ogx-nn-api.md` |
| Model package (build, verify, tamper check) | `mkpackage.py`, `docs/ogx-package.md` |
| Decoders (YOLOv9 DFL, YOLOX anchors) and the one-process pipeline | `ogxdec*.c`, `tools/onna/pipeline.c` |
| Regression gates | `yolov9_gate.sh` (`FULL=1`, and `YOLOX="model.onnx model.conf"` for `yolox_gate.sh`) |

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

- **T31 speed (the road to retiring `ojzdl` on the T31).** Wyze v3, yoloxn, `-e mxu2`, raptor stopped: 776 -> **287 ms** per frame this
  session (yolov9-t 776 -> 401 ms) against **102 ms** for `ojzdl` on `yoloxn-v1_t31.bin` (3.0x; it was 7.5x), heads bit-exact to `-e cpu`.
  Done: requant fused into the conv strip loop, requant on the MXU2 vector float unit, depthwise on MXU2 with the requant fused
  (`docs/ogx-t31.md`, "T31 speed, 2026-12"). The parity bar is speed inside rvd, so re-time after each lever. How to measure: stop everything with
  `/etc/init.d/S31raptor stop` (a lone `raptorctl rvd stop` is not enough: a supervisor brought rvd back mid-run), `ogx-t31.mips -e mxu2 -T -n 8
  yoloxn.ogx yf400.rgb out`, compare with `ojzdlrun.mips -n 20 [-t] yoloxn-v1_t31.bin yf400.rgb out`, restore with `/etc/init.d/S31raptor start`.
  Gate for every step: `-c` 0 differ (yoloxn, and yolov9-t `full.ogx`), `mx2test` on the board and the host, the heads' md5, `nntest-t31.mips
  -e mxu2 -G outN inN.rgb model.ogx` on the package golden, `yolov9_gate.sh` (FULL=1 + YOLOX). ojzdl's per-layer times (`-t`) line up with `ogx -TT`
  (same architecture): its stem is 5.7 ms against 33 ms here, and its 1x1 convs take 0.4-1.0 ms where ours take 5-10 ms.
  Budget by op class (docs/ogx-t31.md, measured at 313 ms; now 287 ms after the vector xor pass; ojzdl 102): gap = 1x1 convs 136 ms (OGX 0.7 GMAC/s at
  ic <= 32, 2.5 at ic > 128), depthwise 47 ms, stem 27 ms, add 5 ms. Knockouts: the strip fill was 61 ms (now about 35 ms less), the LUT gather is 36 ms.
  What can still close the gap, in this order (start each with a knockout timing: a temporary build that skips the step and gives wrong output, never
  committed; re-time and re-run all gates after each):
  1. The small-ic 1x1 convs (ic <= 64: 44 ops, about 130 ms at 0.7-1.6 GMAC/s): `ojzdl_head4x4_mxu2` pays a fixed cost per 4x4 block (16 zeroings,
     control loads, horizontal lane sums). Write a kernel (a new function; do not edit the shared `ojzdl` kernels, their gate cannot run here) that keeps
     output channels in lanes and accumulates with DADDS.w, no horizontal sums.
  2. The LUT gather (36 ms) and tables: store `t & 0xff` is the knockout. Count the distinct tables and check whether yoloxn's ReLU / identity tables are
     affine (or two-piece) in `t`: if so compute the table step with the same float operations in vector form (exact, checked in `mx2test` against
     `nna_requant_silu`), which removes the gather and about 3.5 MB of tables (memory row: 12.7 MB vs 3.0 MB); if not, share identical tables. A vector
     act-6 (QSUM) requant is the other route (see the decision below).
  3. Depthwise (47 ms gap): per-pixel tap pointers and two asm statements per tap pair; process 2 pixels per call and keep weights in registers across
     pixels.
  4. The stem (27 ms gap): an `ojzdl_first`-style row kernel over a pre-padded, pre-XORed copy of the image, exact int32 widening.
  5. Add (5 ms) through a 64 KB scalar LUT: a vector form of the exact `nna_add` arithmetic. Keeping T31 intermediates in XORed form end to end
     (pre-XORed LUTs, a re-indexed Add LUT) would also drop the xor pass.
  Floor: expect about 1.5-2x ojzdl, not 1x (it accumulates in int16 and requantizes in integers; OGX needs exact int32 sums). The last factor is a
  decision for the maintainers: accept it, keep ojzdl for yoloxn on the T31 and use OGX for new models, or make the QSUM blob the default.
  Settle whether 3x is good enough to retire `ojzdl` on the T31 (parity table in `docs/ogx-t31.md`); check that yolov9 really cannot go through
  `ojzdl` on the T31 (the "magik crashes" note is about the T41 toolchain).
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
- **Packaging:** the code is a prototype and needs a reorganisation before it can leave this branch. If it
  moves to its own repository, use a history-preserving split of `tools/onna` and `tools/onnx2ogx`, not a copy.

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
calibrated and written. On a device, build with `make -C tools/onna ogx.mips ogx-nna.mips MIPSCC=...`, stop
the camera's own NNA user first (two NNA users wedge the chip), and run `tools/onna/ogxrun.sh`.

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
