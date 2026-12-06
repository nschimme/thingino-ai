# OGX (onnx2nna): state and next steps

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
| Regression gates | `gate.sh` (`FULL=1`, and `YOLOX="model.onnx model.conf"` for `yolox_gate.sh`) |

Models: `yoloxn` v1 (Apache-2.0, the default detector) and `yolov9-t` (test model; its weights licence
is unverified). Opt-in `convert.py --qsum` (act 6) lets the NNA requantize.

Measured on a T41 (T110 and Wyze Cam v4, rvd stopped), bit-exact against the host CPU run:

| Model | OGX network | Notes |
|---|---|---|
| yoloxn v1, `--qsum` | ~32 ms (T110); 50 ms without `--qsum` (v4) | `pipeline -e nna` 37.5 ms per frame on the T110 |
| yoloxt v1 | 90.6 ms (v4) | ties the venus `.bin` path |
| yolov9-t | ~52-54 ms | |

Details, the dropped experiments and the T31 numbers are in `docs/ogx-t31.md`. The gate was last run
green (including the ASan fuzz and the two-run determinism check) on the PR #105 branch.

## Next steps

- **T31 speed.** OGX on the Wyze v3 (MXU2) is about 0.78 s per frame for yoloxn against about 104 ms for
  the `ojzdl` path (~7.5x). Measured split: requant ~365 ms, sums ~411 ms (depthwise ~0.2 s). Plan, in order:
  1. requant on MXU2 SIMD (`MULQ.w` with a per-channel pre-shift; the margin/fallback design and tie test
     are in `docs/ogx-t31.md` and `mx2test.c`; the LUT gather stays scalar), or fuse requant into the conv
     epilogue so S never goes through memory (a scalar integer version was tried and is slower);
  2. depthwise on MXU2 (SHUFV-interleave two taps, DOTPS.h, widen with DADDS.w);
  3. dense kernel tiling (about 1.5 of 3.5 GMAC/s today).
  Keep heads bit-exact to `-e cpu` (`-c`, `mx2test`, the package golden, the gate). Estimated floor is
  1.5-2x `ojzdl` (an estimate). Settle first whether it beats keeping `ojzdl` on the T31 and using OGX only
  for models `ojzdl` cannot carry.
- **T41:** yoloxt spends ~27% of its time in the nine convs whose output channels are not a multiple of 16.
  Stem is 7.0 ms against 5.9 ms for the venus path.
- **Converter coverage:** Pad (can fold into a Conv), Reshape, Transpose, more than one input tensor.
- **Accuracy:** an in-domain AP50 set; retune `class_thresholds` when swapping runtimes (OGX scores track
  float, onnaq's run lower); calibrate on in-domain frames (COCO calibration costs ~4.5 dB head SQNR).
- **Determinism:** checked on one host, run to run. Cross-host is not checked (float calibration through
  ONNX Runtime could move a maximum by an LSB).
- **Soak:** OGX inside the real camera process tree under sustained ISP load at night (IR), and more than
  one model at once, are untested. The 60-minute run beside a live stream is reported in PR #105.
- **Packaging:** the code is a prototype and needs a reorganisation before it can leave this branch. If it
  moves to its own repository, use a history-preserving split of `tools/onna` and `tools/onnx2nna`, not a copy.

## Reproduce

```sh
D=$HOME/ogxwork; mkdir -p $D && cd <repo>
pip install --target $D/pylib onnx onnxruntime pillow numpy     # `python3 -I` ignores PYTHONPATH
export PYTHONPATH=$D/pylib
gh release download v2.2 -R dbro/frigate-detector-edgetpu-yolo9 -p yolov9-t-v22-best_320.onnx -D $D/m
python3 tools/onnx2nna/fetch_eval.py $D/data          # 1300 COCO val2017 images -> cal100 + ev1200 (not committed)
git clone --depth 1 --filter=blob:none --sparse https://github.com/gtxaspec/qemu ~/gitprojects/qemu   # once
git -C ~/gitprojects/qemu sparse-checkout set hw/misc include/hw/misc
M=$D/m/yolov9-t-v22-best_320.onnx
FULL=1 tools/onnx2nna/gate.sh $M $D/data/cal100 $D/data/ev1200
```

The gate calibrates once, checks every cut (`convert.py --strict`, then C cpu / mxu2-ref / oracle against the
golden), converts twice to check determinism, fuzzes corrupted blobs and builds and verifies the package.
`--scales FILE` is read if present (its key hashes the model, input size, calibration files, kmax, zp), else
calibrated and written. On a device, build with `make -C tools/onna ogx.mips ogx-nna.mips MIPSCC=...`, stop
the camera's own NNA user first (two NNA users wedge the chip), and run `tools/onna/ogxrun.sh`.

## Conventions and traps

- Run `gate.sh` before every commit.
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
