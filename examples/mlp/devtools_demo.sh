#!/usr/bin/env bash
# Copyright 2026 The Torch-Spyre / ExecuTorch-Spyre Authors.
# Licensed under the Apache License, Version 2.0.
#
# ExecuTorch devtools end to end on the MLP example (run on a Spyre pod):
#
#   1. export the MLP with an ETRecord          (export_mlp.py --etrecord)
#   2. run it on the device with an ETDump       (spyre_mlp_runner --etdump_path
#                                                 --debug_level outputs)
#   3. open both in the ExecuTorch Inspector     (inspect_mlp.py)
#
# Needs a runner built with SPYRE_DEVTOOLS=1:
#     SPYRE_DEVTOOLS=1 bash scripts/build_device_runtime.sh
# and the pod guardrails (FLEX_DEVICE=PF, the torch-spyre venv; docs/setup_pod.md).
#
# Usage:
#     bash examples/mlp/devtools_demo.sh [ARTIFACTS_DIR]
#   env: RUN_BUILD   build dir holding spyre_mlp_runner (default $HOME/build-spyre)
#        PYTHON      interpreter with torch + torch_spyre + executorch (default python)
#        SYNC_EACH_KERNEL=1  also time each kernel (serializes submission)
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-${HOME:-/tmp}/artifacts-mlp-devtools}
RUN_BUILD=${RUN_BUILD:-${HOME:-/tmp/work}/build-spyre}
PY=${PYTHON:-python}
RUNNER="$RUN_BUILD/spyre_mlp_runner"

if [ "${FLEX_DEVICE:-}" != "PF" ]; then
  echo "FATAL: FLEX_DEVICE=PF is not set; a MOCK run gives a plausible but meaningless ETDump." >&2
  exit 2
fi
[ -x "$RUNNER" ] || {
  echo "FATAL: $RUNNER not found. Build it with: SPYRE_DEVTOOLS=1 bash scripts/build_device_runtime.sh" >&2
  exit 2
}

echo "== 1. export (with ETRecord) -> $OUT"
"$PY" "$HERE/export_mlp.py" --out-dir "$OUT" --etrecord "$OUT/mlp.etrecord" | grep -E "^wrote"

echo "== 2. run on the device (ETDump + delegate outputs)"
if [ "${SYNC_EACH_KERNEL:-0}" = 1 ]; then export EXECUTORCH_SPYRE_SYNC_EACH_KERNEL=1; fi
"$RUNNER" --etdump_path "$OUT/mlp.etdp" --debug_level outputs "$OUT"

echo "== 3. inspect"
"$PY" "$HERE/inspect_mlp.py" "$OUT"
