# Hand-off: yolov9n (native YOLOv9-style, ReLU) for the T31 — benchmark on the 1080 Ti machine

Branch `train/yoloxn-v9-kd` (fork `nschimme/thingino-ai`). Written 2026-12-10 for a fresh session on a Windows + WSL2 machine with a
GTX 1080 Ti. Nothing here has been trained to an accuracy result yet.

## Goal
A **native YOLOv9-style** detector (GELAN / RepNCSPELAN blocks, DFL head, no YOLOX parts) that runs **under 100 ms on the T31** (Wyze Cam v3)
and **beats the shipped distilled yoloxn** (`model-yoloxn3-v1`, 3 classes person / pet / vehicle) on accuracy. Bar: full-val (6,223 images)
T31-exact mean AP50 **0.578**; on the 3,000-image training-time val split yoloxn is about **0.61 float / 0.585 after T31 quantisation**.

## What exists (all in this branch)
- `train/qat/yolov9.py`: ReLU variants of the YOLOv9 net. **`n_d`** is the real one (0.94M params, `light` head: no grouped convs; `align16`: no
  8-wide convs, because the T31 pads channels to 16 lanes). `n_a`..`n_c`, `n_e`, `n_f`, `t_relu` are timing probes only. `T31_VARIANT = 'n_d'`.
- `build_model.py --arch yolov9n` (= `n_d`, from scratch; `--init` is `scratch` only). Float training -> ONNX -> OGX; ReLU nets are
  converted with `--target t31` (6-bit, QSUM path), and `--strict` falls back to non-strict if the LSB bound is exceeded.
- `--distill yolov9_s|m|c` (MIT teacher, DFL KL + class BCE) works with `yolov9n`; `--teacher-ckpt PATH/teacher_best.pt` loads a teacher already
  fine-tuned on our classes instead of training one (skips ~9.5 h). Paul's `yolov9_m` teacher (AP50 0.782) is in his work dir for the run
  `open3-yolov9t-kd-yolov9_m-r3`, not in the tarball he sent; ask him for `teacher_best.pt`.
- `AnchorTeacher` (a YOLOv9 teacher for yoloxn/yoloxt/mnv4n) is also in the tree. Unrelated to this task: ignore it.
- `scripts/bench_yolov9n.py`: the benchmark below. Triton colour-aug kernels are switched off on ROCm (`torch.version.hip`).

## Measured so far (untrained, so timing only)
T31 (Wyze Cam v3, OGX `--target t31`, camera services stopped), `n_d`: **384x224 84-86 ms, 416x224 94 ms, 448x256 113-117 ms**. yoloxn at
384x224 is 61 ms and at 448x256 82 ms, so this net is ~1.4x slower per shape and has to be clearly more accurate. 384x224 is the only shape with
real margin under 100 ms (rvd adds ~10 ms; resize/decode not timed). Timing must be re-checked after training (int16-path coverage depends on weights).

Training speed: Radeon 780M (ROCm, fp16, no teacher) ~100-120 img/s, so ~10-13 min per 69,854-image epoch. Not measured on the 3060 or 1080 Ti.

## Your job: measure, then decide
1. WSL2: `nvidia-smi` must list the card. The Windows NVIDIA driver must be a branch that still supports Pascal (as far as I recall R580 is the last).
2. Venv + **a PyTorch wheel that contains sm_61** (newest CUDA wheels dropped Pascal, try `--index-url https://download.pytorch.org/whl/cu126`;
   `torch.cuda.get_arch_list()` must show `sm_61`; if not, try cu118/cu124). `pip install -r train/requirements.txt`.
3. Data: either copy the 3k slice `dataset.tar` or fetch one:
   ```
   THINGINO_AI_CLASSES=person,pet,vehicle python3 -c "import sys; sys.path.insert(0,'train'); import build_model as b; \
   print(b.get_dataset('/path/dataset', 32, 3000, b.Status('/path/status.json')))"
   ```
4. `python3 scripts/bench_yolov9n.py /path/dataset` -> img/s from `train/out-bench/log.txt` (epoch time minus eval; first epoch includes warm-up, use epoch 2).
   bf16 is unavailable on Pascal: the code falls back to fp32. Also try `--bs 16/64`, `--workers` to see if the CPU data loader is the limit.
5. Teacher cost: fetch `yolov9_m` (`python3 train/data/fetch_pretrained.py <dir> --only yolov9_m` with `THINGINO_PRETRAINED=<dir>`) and time a few
   iterations of `train_float_ogx(..., teacher=...)` or just a `--quick` run of the real command with `--teacher-ckpt` omitted. 11 GB: use `--teacher-bs 16/32`.
6. Report back: img/s with and without teacher, VRAM peak, and the estimated wall time for the full recipe:
   `INPUT=384x224 DISTILL=yolov9_m TAG=r1 scripts/train-open-3class.sh yolov9n --epochs 120 [--teacher-ckpt teacher_best.pt]`
   (full dataset ~4.5 GB, 69,854 train / 3,000 val; `--teacher-epochs` default 30).

## Decision rule for the real run
Train `n_d` float with the `yolov9_m` teacher (or without, on slower hardware), then compare the float AP50 on the 3k val split to yoloxn's **0.61**:
below ~0.60 -> drop the idea; well above -> worth building QAT. **Do not send a float-only model to the camera as a win**: 6-bit PTQ cost ~5 points of
recall agreement even on the QAT-trained yoloxn (8-bit ~95 % vs `--target t31` ~90 % against its float model), so float-only `yolov9n` needs
in-house fake-quant QAT mirroring `tools/onnx2ogx/quant.py` + `convert.py` (see the yolov9t QAT plan) before it can beat 0.578 on the T31.
The final comparison must be the 6-bit OGX model on the **full 6,223-image val set**, not `report.json`'s 600-frame eval.

## Things not to do
- Don't touch the cameras unless asked (Wyze v3 192.168.0.39, v4 192.168.0.74 are the owner's; they need `S31raptor` stopped for timing).
- Don't push to `upstream` (Small6oy); `origin` is the fork.
- Don't use `torch.compile` for the benchmark (Triton is not available on every target here).
