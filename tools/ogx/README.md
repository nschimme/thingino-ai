# ogx: the OGX-format runtime

**What OGX is.** OGX is this project's own open model format for running a general ONNX network on Ingenic cameras, plus its runtime. The converter
(`../onnx2ogx`) turns a float ONNX model and a calibration set into one `.ogx` blob; the executor here runs that blob on the T41 NNA, on the T31's MXU2
SIMD unit, or in portable C, with byte-identical results on all three. It exists so that detection models need neither the closed venus/magik toolchain
nor a separate hand-built format per chip. The name is not an acronym in the docs: it follows the `o...` naming of the other open runtimes in this tree
(`onna`, `onnaq`, `ojzdl`).

Executes `.ogx` models (`docs/ogx-format.md`) and exposes the `nn_*` tensor API (`nn.h`, `docs/ogx-nn-api.md`). Engines: `cpu`,
`oracle` (host NNA model), `nna` (T41), `mxu2` / `mxu2-ref` (T31). Sources shared with onnaq (`nnaeng`, `nnacpu`, `be_*`) live in `../onna`.
Converter and gates: `../onnx2ogx`. T31 kernel notes: `docs/ogx-t31.md`.

```
make ogx nntest ogxdec mx2test            # host (ORACLE=1 adds -e oracle)
make MIPSCC=mipsel-linux-gnu-gcc ogx-t31.mips   # Wyze v3; also ogx-nna.mips, nntest-t31.mips, mx2test-t31.mips, pipeline-t31.mips
```

`ogx-t31.mips -e mxu2 [-T|-TT] [-n N] model.ogx input.rgb out-prefix` (`-T` totals, `-TT` per op). `ogxrun.sh` and `yoloxrun.sh` run it on a board.

`dot_mxu2.c` and `mxu2.h` are copies of the MXU2 dot kernels and instruction encodings from `../ojzdl` (frozen), so OGX does not depend on that tree
(only `pipeline-t31` still links `../ojzdl/ojzdl_mxu2.c`, for the NV12 resize).
