#!/bin/bash
# Copyright 2026 The ExecuTorch-Spyre Authors.
# Licensed under the Apache License, Version 2.0.
#
# Issue #20 acceptance: compare the delegate's device-side kernel times
# (EXECUTORCH_SPYRE_DEVICE_TIMESTAMPS=1, an SPYRE_AIUPTI=1 build) with
# torch.profiler kernel durations for the same kernel.
#
# The two collectors cannot both be armed in one process, so each side runs in
# its own process:
#
#   device side    spyre_coverage_runner on the exported .pte, ETDump kernel rows
#   profiler side  the same fp16 Linear (with bias) in eager torch-spyre under torch.profiler
#                  (CPU + PrivateUse1), chrome-trace kernel events
#
# Both compile the same op at the same shape, but through different paths
# (ExecuTorch delegate vs eager torch-spyre), so the kernels are not
# guaranteed identical. The script prints both and the ratio; it gates
# nothing. Run in the pod after run_checks.sh has built the runner and the
# AOT overlay (it reuses run_checks.sh's environment setup).
#
# Usage: bash compare_device_ts.sh [SIZE ...]      (default sizes: 256 1024 2048)
#
# Each SIZE n exports Linear(n, 64) on an [n, n] input. The output stays one
# 64-wide stick: the partitioner keeps a wider output-bound matmul on CPU
# (spyre_partitioner.py, _writes_scrambled_output), so Linear(n, n) would not
# be delegated at all. The rows and the reduction grow with n instead.
set -uo pipefail

WORK=${WORK:-/tmp/work}
REPO=${REPO:-$WORK/es}
OUT=$WORK/compare
SIZES=("$@")
[ ${#SIZES[@]} -gt 0 ] || SIZES=(256 1024 2048)

export pybind11_DIR=$(find /usr/local/lib/python3.12 -maxdepth 3 -name pybind11 2>/dev/null | head -1)
set +u
source /etc/profile.d/ibm-aiu-setup.sh >/dev/null 2>&1
set -u
export FLEX_DEVICE=PF FLEX_COMPUTE=SENTIENT HOME=$WORK XDG_CACHE_HOME=$WORK/.cache
export PYTHONUTF8=1 LANG=C.UTF-8 LC_ALL=C.UTF-8
VENV=/home/senuser/.venv
[ -x "$VENV/bin/python" ] || VENV=/home/senuser/torch-spyre/.venv
PY=$VENV/bin/python
SP=$("$PY" -c "import site; print(site.getsitepackages()[0])")
export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$WORK/aot-overlay:$SP:/home/senuser/torch-spyre:$REPO:${PYTHONPATH:-}"
export EXECUTORCH_SPYRE_PARTITION_MODE=allowlist
R=$WORK/build-spyre/spyre_coverage_runner
cd "$REPO" || exit 1
mkdir -p "$OUT"

for n in "${SIZES[@]}"; do
  D=$OUT/linear$n; mkdir -p "$D"
  echo "##### Linear($n,64), input [$n,$n] fp16"
  "$PY" -m executorch.backends.spyre.export --model torch.nn:Linear \
    --model-kwargs "{\"in_features\":$n,\"out_features\":64}" \
    --input "$n,$n" --out-dir "$D" --etrecord "$D/m.etrecord" > "$D/export.log" 2>&1 \
    || { echo "  export FAILED: $(tail -2 "$D/export.log" | tr '\n' ' ')"; continue; }
  # A Linear the partitioner does not take runs on CPU: no kernel to compare.
  grep -a "delegated ops" "$D/export.log" | sed 's/^/  /'
  if grep -aq "delegated ops (0 nodes)" "$D/export.log"; then
    echo "  SKIP: nothing delegated to Spyre"; continue
  fi

  # Device side: three separate processes, one forward each (the coverage
  # runner traces its verification forward). Each process arms the collector
  # at load.
  for i in 1 2 3; do
    EXECUTORCH_SPYRE_DEVICE_TIMESTAMPS=1 "$R" --etdump_path "$D/dts$i.etdp" "$D" > "$D/dts$i.log" 2>&1
  done
  DEV=$("$PY" - "$D" <<'PY' 2>&1 | grep -v -i "warn\|Symbol s"
import sys
from executorch.devtools.etdump.serialize import deserialize_from_etdump_flatcc
d = sys.argv[1]
durs, srcs = [], set()
for i in (1, 2, 3):
    dump = deserialize_from_etdump_flatcc(open(f"{d}/dts{i}.etdp", "rb").read())
    for rd in dump.run_data:
        if rd.name != "Execute":
            continue
        for ev in rd.events or []:
            p = ev.profile_event
            if p and p.delegate_debug_id_str and p.delegate_debug_id_str.split("/")[-1].startswith("k"):
                durs.append((p.end_time - p.start_time) / 1e3)
                srcs.add(bytes(p.delegate_debug_metadata or b"").decode())
print(" ".join(f"{x:.1f}" for x in durs), "|", ",".join(sorted(srcs)) or "none")
PY
)
  echo "  device (ETDump, us):  $DEV"
  grep -ah "MATCH\|device kernel times\|unavailable" "$D"/dts*.log | sort | uniq -c | sed 's/^/    /'

  # Profiler side: same op and shape, eager torch-spyre, its own process.
  "$PY" - "$n" <<'PY' 2>&1 | grep -v -i "warn\|SyncActivityProfiler\|collection.cpp"
import json, sys, tempfile
import torch
from torch.profiler import ProfilerActivity, profile
n = int(sys.argv[1])
torch.manual_seed(0)
lin = torch.nn.Linear(n, 64).half().to("spyre")
x = torch.randn(n, n, dtype=torch.float16).to("spyre")
with torch.no_grad():
    lin(x); torch.spyre.synchronize()          # compile + warm up outside the trace
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as prof:
        for _ in range(5):
            lin(x)
            torch.spyre.synchronize()
f = tempfile.NamedTemporaryFile(suffix=".json", delete=False).name
prof.export_chrome_trace(f)
k = [e for e in json.load(open(f))["traceEvents"]
     if isinstance(e, dict) and e.get("ph") == "X" and e.get("cat") == "kernel"]
src = sorted({e.get("args", {}).get("timestamp_source", "?") for e in k})
print("  torch.profiler (us): ", " ".join(f"{e['dur']:.1f}" for e in k), "|", ",".join(src))
PY
done
echo "=== compare EXIT ==="
