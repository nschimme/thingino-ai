#!/bin/sh
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
# Regression gate for the yoloxn (ReLU / anchor-head) path: yolox_gate.sh model.onnx model.conf caldir evaldir
# convert --strict (clamp-chain fusion, ReLU/linear tables, pad_x, depthwise, ConvTranspose), C cpu and NNA oracle
# == golden, the C anchor decode == Python. Needs tools/ogx/ogx built with ORACLE=1 (yolov9_gate.sh does that, or make -C tools/ogx ORACLE=1 ogx).
set -eu
# a failing step must fail the gate: without pipefail `step | grep ...` takes grep's status, and
# a convert.py --strict or ogx_cmp assertion failure still ended in GATE OK. Readers in pipelines
# read their whole input (no grep -q / head), so pipefail never sees a SIGPIPE from an early exit.
set -o pipefail
ONNX=$1; CONF=$2; CAL=$3; EVAL=$4
HERE=$(cd "$(dirname "$0")" && pwd)
OGX=$HERE/../ogx
W=$(mktemp -d)
echo "== yoloxn: convert --strict"
PYTHONHASHSEED=1 python3 "$HERE/convert.py" "$ONNX" "$W/y.ogx" --cal "$CAL" --eval "$EVAL" --scales "$W/s.json" --check 2 --strict | grep -E "worst conv|head convs|ops,"
PYTHONHASHSEED=12345 python3 "$HERE/convert.py" "$ONNX" "$W/y2.ogx" --cal "$CAL" --eval "$EVAL" --scales "$W/s2.json" >/dev/null
cmp "$W/y.ogx" "$W/y2.ogx" && cmp "$W/s.json" "$W/s2.json" || { echo "yoloxn converter is NOT deterministic"; exit 1; }
echo "deterministic: $(sha256sum < "$W/y.ogx" | cut -c1-16) (blob and scales, recalibrated)"
python3 - "$HERE" "$W" "$EVAL" "$ONNX" <<'PY'
import sys, onnx
sys.path.insert(0, sys.argv[1])
import quant
quant.set_input(onnx.load(sys.argv[4]))
quant.load_dir(sys.argv[3])[0].tofile(sys.argv[2] + '/img.rgb')
PY
for E in cpu mxu2-ref oracle; do
	python3 -I "$HERE/ogx_cmp.py" -e $E "$W/y.ogx" "$OGX/ogx" "$W/img.rgb" 2>&1 | grep -E "vs golden|rror"
done
# the opt-in QSUM mode (act 6: the NNA'"'"'s integer requant for ReLU / linear convs): same scales, C cpu / mxu2-ref / oracle == golden
echo "== yoloxn --qsum"
python3 "$HERE/convert.py" "$ONNX" "$W/yq.ogx" --cal "$CAL" --eval "$EVAL" --scales "$W/s.json" --check 2 --strict --qsum | grep -E "qsum:|worst conv|head convs"
PYTHONHASHSEED=12345 python3 "$HERE/convert.py" "$ONNX" "$W/yq2.ogx" --cal "$CAL" --eval "$EVAL" --scales "$W/sq2.json" --qsum >/dev/null
cmp "$W/yq.ogx" "$W/yq2.ogx" || { echo "yoloxn --qsum is NOT deterministic (blob, recalibrated)"; exit 1; }
cmp "$W/s.json" "$W/sq2.json" || { echo "yoloxn --qsum scales are NOT deterministic"; exit 1; }
echo "qsum deterministic: $(sha256sum < "$W/yq.ogx" | cut -c1-16)"
for E in cpu mxu2-ref oracle; do
	python3 -I "$HERE/ogx_cmp.py" -e $E "$W/yq.ogx" "$OGX/ogx" "$W/img.rgb" 2>&1 | grep -E "vs golden|rror"
done
"$OGX/nntest" -e cpu "$W/img.rgb" "$W/yq.ogx" 2>&1 | tail -n 1 | grep "nntest ok" >/dev/null || { echo "nntest qsum FAILED"; exit 1; }
if [ -n "${FULL:-}" ]; then "$OGX/nntest" -e cpu -F "$W/img.rgb" "$W/yq.ogx" 2>&1 | grep -E "fuzz:|no crash" | sed -n 1p; fi
for E in cpu mxu2-ref; do
	"$OGX/nntest" -e $E "$W/img.rgb" "$W/y.ogx" 2>&1 | tail -n 1 | grep "nntest ok" >/dev/null || { echo "nntest $E FAILED"; exit 1; }
done
echo "nntest ok (yoloxn: cpu, mxu2-ref)"
# the T31 conv backend's algorithm (im2col, the 128 * sum(w) fold, padding) against a naive conv; the SIMD kernel itself runs on the board
make -s -B -C "$OGX" mx2test && "$OGX/mx2test" 1500 | grep " 0 differ" >/dev/null || { echo "mx2test FAILED"; exit 1; }
echo "mx2test ok (portable)"
# the model package (#2367 layout): build, then verify = SHA256SUMS, byte-identical rebuild from source/ + convert.json, golden through nn_load
LICENSE_FILE=${LICENSE_FILE:-/usr/share/common-licenses/Apache-2.0}
make -s -C "$OGX" nntest
python3 "$HERE/mkpackage.py" build --onnx "$ONNX" --conf "$CONF" --cal "$CAL" --eval "$EVAL" --license "$LICENSE_FILE" --out "$W/pkg" | tail -n 1
python3 "$HERE/mkpackage.py" verify "$W/pkg" --cal "$CAL" --nntest "$OGX/nntest" | tail -n 1
# a tampered blob must be caught, even with SHA256SUMS regenerated to match (the rebuild comparison)
cp -r "$W/pkg" "$W/pkg2"
printf '\001' | dd of="$W/pkg2/targets/ogx/model.ogx" bs=1 seek=100000 conv=notrunc 2>/dev/null
(cd "$W/pkg2" && find . -type f ! -name SHA256SUMS | sed 's|^\./||' | sort | xargs sha256sum > SHA256SUMS)
if python3 "$HERE/mkpackage.py" verify "$W/pkg2" --cal "$CAL" --nntest "$OGX/nntest" >/dev/null 2>&1; then echo "tampered package passed verify"; exit 1; fi
echo "tampered package refused"
make -s -C "$OGX" ogxdec5
python3 "$HERE/dec5_test.py" "$ONNX" "$CONF" "$EVAL" "$OGX/ogxdec5" 20 | tail -n 2
rm -rf "$W"
echo "YOLOX GATE OK"
