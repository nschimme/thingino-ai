# onnx2ogx: ONNX -> OGX model converter and its gates

Converts a float ONNX model (plus a calibration set) to an `.ogx` blob that the runtime in `../ogx` executes on the T31 (MXU2),
the T41 (NNA) and the host. Format: `docs/ogx-format.md`; package layout: `docs/ogx-package.md`; history and measurements:
`docs/ogx-notes.md` and `docs/ogx-t31.md`.

| File | What |
|---|---|
| `convert.py` | ONNX -> `.ogx` (`--strict`, `--qsum` opt-in, `--until`, `--scales`) |
| `quant.py`, `silu_table.py`, `ogx.py` | calibration and activation tables; blob writer/reader and the NumPy golden executor |
| `mkpackage.py` | `build` / `verify` the model package (blob, manifest, golden inputs, `SHA256SUMS`) |
| `evalsim.py`, `ogx_cmp.py`, `silu_cmp.*`, `synth_test.py`, `dec_test.py`, `dec5_test.py`, `yolox_dec.py`, `fetch_eval.py` | what the gates import or run |
| `yolov9_gate.sh` | regression gate for the YOLOv9 / SiLU path (run before every commit); `FULL=1 YOLOX="model.onnx model.conf"` also runs the next one |
| `yolox_gate.sh` | regression gate for the yoloxn (ReLU / anchor-head) path, default and `--qsum`; needs `make -C ../ogx ORACLE=1 ogx` |
| `eval/` | accuracy tools (labelled AP50, preprocessing sensitivity) |
| `experiments/` | one-off scripts nothing else references |

```
export PYTHONPATH=dir-with-onnx,onnxruntime,PIL
FULL=1 tools/onnx2ogx/yolox_gate.sh yoloxn-v1_t41.onnx yoloxn-v1.conf cal_dir eval_dir
```
