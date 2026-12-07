#!/bin/bash
# In-pod devtools device checks (M2 / M3 / M4 of issue #2). Copied to
# /tmp/work/run_checks.sh by prep.sh; launch it detached (see prep.sh output).
#
# Prints one line per check, "CHECK <name>: PASS|FAIL <detail>", then
# "=== checks EXIT <n> ===" where n is the number of failed checks.
#
#   setup   environment, ExecuTorch AOT overlay, devtools runtime build
#   M2      runner writes an ETDump: one DELEGATE_CALL per delegate plus the
#           CPU-fallback op (mixed model)
#   M3      in-delegate phase rows h2d/alloc/launch_submit/device_sync/d2h
#           present and attributed; per-kernel rows only with
#           EXECUTORCH_SPYRE_SYNC_EACH_KERNEL=1 (check_kernel_events.py);
#           bucketed ids b{b}/k{k} with matching bucket metadata
#   M4      --debug_level outputs: numeric gap per delegate output equals the
#           runner's max_abs_err on a single-delegate model
#   M6b     SPYRE_AIUPTI=1 only: EXECUTORCH_SPYRE_DEVICE_TIMESTAMPS=1 runs give
#           one source=device kernel row per kernel, checked like M3
#   example examples/mlp/devtools_demo.sh end to end
#
# Env: REPO (default /tmp/work/es), WORK (default /tmp/work),
#      SKIP_BUILD=1 to reuse an existing devtools runner as is,
#      SPYRE_AIUPTI=1 to build and check the device-timestamp collector.
set -uo pipefail

WORK=${WORK:-/tmp/work}
REPO=${REPO:-$WORK/es}
OUT=$WORK/checks
FAILED=0
trap '[ -n "${DONE:-}" ] || echo "=== checks EXIT aborted ==="' EXIT
check() { # name status detail
  echo "CHECK $1: $2 ${3:-}"
  [ "$2" = PASS ] || FAILED=$((FAILED + 1))
}

# ---- setup ------------------------------------------------------------------
# ibm-aiu-setup.sh hangs in a non-login shell unless pybind11_DIR is preset;
# it must still be sourced (device discovery / topology).
export pybind11_DIR=$(find /usr/local/lib/python3.12 -maxdepth 3 -name pybind11 2>/dev/null | head -1)
# It also reads unset variables, so `set -u` would kill this shell silently.
set +u
source /etc/profile.d/ibm-aiu-setup.sh >/dev/null 2>&1
set -u
export FLEX_DEVICE=PF FLEX_COMPUTE=SENTIENT HOME=$WORK XDG_CACHE_HOME=$WORK/.cache
export PYTHONUTF8=1 LANG=C.UTF-8 LC_ALL=C.UTF-8
mkdir -p "$XDG_CACHE_HOME" "$OUT"
VENV=/home/senuser/.venv
[ -x "$VENV/bin/python" ] || VENV=/home/senuser/torch-spyre/.venv
PY=$VENV/bin/python
SP=$("$PY" -c "import site; print(site.getsitepackages()[0])")
OVL=$WORK/aot-overlay
export PATH="$VENV/bin:$PATH"
export PYTHONPATH="$OVL:$SP:/home/senuser/torch-spyre:$REPO:${PYTHONPATH:-}"
export EXECUTORCH_SPYRE_PARTITION_MODE=allowlist
cd "$REPO" || { check setup FAIL "no repo at $REPO"; DONE=1; echo "=== checks EXIT 1 ==="; exit 1; }
"$PY" -c "import torch; print('torch', torch.__version__)"

# ExecuTorch AOT overlay: the image has no executorch. --no-deps keeps the
# image's torch; binary wheels only (a source build of ruamel.yaml.clib fails).
ET_VER=$("$PY" -c "import json; print(json.load(open('compatibility-manifest.json'))['executorch'])")
if ! "$PY" -c "from executorch.exir import to_edge" 2>/dev/null; then
  pip3 install -q --no-deps --only-binary=:all: --target "$OVL" \
    "executorch==$ET_VER" ruamel.yaml ruamel.yaml.clib flatbuffers tabulate 2>&1 \
    | grep -v "already exists" | tail -2
fi
for p in spyre spyre2; do
  ln -sfn "$REPO/executorch/backends/$p" "$OVL/executorch/backends/$p"
done
if "$PY" -c "from executorch.exir import to_edge; from executorch.backends.spyre import SpyrePartitioner; from executorch.devtools import Inspector" 2>/dev/null; then
  check setup.overlay PASS "executorch $ET_VER"
else
  check setup.overlay FAIL "executorch AOT import failed"
fi

RUN_BUILD=$WORK/build-spyre
if [ "${SKIP_BUILD:-0}" != 1 ] || [ ! -x "$RUN_BUILD/spyre_coverage_runner" ]; then
  SPYRE_DEVTOOLS=1 SPYRE_AIUPTI=${SPYRE_AIUPTI:-0} VENV=$VENV REPO=$REPO ET_SRC=$WORK/src/executorch \
    ET_INSTALL=$WORK/et-install RUN_BUILD=$RUN_BUILD HOME_DIR=$WORK \
    bash scripts/build_device_runtime.sh > "$OUT/build.log" 2>&1
fi
if grep -aq "DEVICE RUNTIME READY.*SPYRE_DEVTOOLS=1" "$OUT/build.log" 2>/dev/null || [ "${SKIP_BUILD:-0}" = 1 ]; then
  check setup.build PASS "$RUN_BUILD"
else
  check setup.build FAIL "see $OUT/build.log"
  DONE=1; echo "=== checks EXIT $FAILED ==="; exit "$FAILED"
fi
R=$RUN_BUILD/spyre_coverage_runner

export_model() { # dir model-args...
  local d=$1; shift
  "$PY" -m executorch.backends.spyre.export "$@" --out-dir "$d" --etrecord "$d/m.etrecord" > "$d.export.log" 2>&1
}
inspect_py() { "$PY" - "$@" 2>&1 | grep -v -i "warn\|Symbol s"; }

# ---- M2: op-level ETDump ------------------------------------------------------
D=$OUT/mixed; mkdir -p "$D"
export_model "$D" --model executorch.backends.spyre.export_mixed:MixedUnsupported --input 1,64
"$R" --etdump_path "$D/m.etdp" "$D" > "$D/run.log" 2>&1
RES=$(inspect_py "$D" <<'PY'
import sys
from executorch.backends.spyre.devtools import inspect_run
d = sys.argv[1]
insp = inspect_run(f"{d}/m.etdp", f"{d}/m.etrecord", print_table=False)
ex = [e for b in insp.event_blocks if b.name == "Execute" for e in b.events]
n_dc = sum(e.name == "DELEGATE_CALL" and e.delegate_backend_name == "SpyreBackend" for e in ex)
cpu = sorted({t for e in ex if e.name == "OPERATOR_CALL" for t in e.op_types})
print(f"delegate_calls={n_dc} cpu_ops={cpu}")
PY
)
if grep -aq "^MATCH: pass" "$D/run.log" && echo "$RES" | grep -q "delegate_calls=2 cpu_ops=\['aten.sin.default'\]"; then
  check M2.etdump PASS "$RES"
else
  check M2.etdump FAIL "$RES $(grep -a 'MATCH\|rror' "$D/run.log" | head -2 | tr '\n' ' ')"
fi

# ---- M3: phase rows, kernel rows, buckets --------------------------------------
CHK=(scripts/devtools/check_kernel_events.py)   # run as: "$PY" "${CHK[@]}" ...
RES=$(inspect_py "$D" <<'PY'
import sys
from executorch.backends.spyre.devtools import PHASE_IDS, inspect_run
d = sys.argv[1]
insp = inspect_run(f"{d}/m.etdp", f"{d}/m.etrecord", print_table=False)
rows = [e for b in insp.event_blocks for e in b.events if e.is_delegated_op]
seen = {e.delegate_debug_identifier for e in rows}
missing = [p for p in PHASE_IDS if p != "init" and p not in seen]
unattr = sorted({e.delegate_debug_identifier for e in rows if not e.op_types})
print(f"missing={missing} unattributed={unattr}")
PY
)
if echo "$RES" | grep -q "missing=\[\] unattributed=\[\]"; then check M3.phases PASS; else check M3.phases FAIL "$RES"; fi

"$PY" "${CHK[@]}" --no-kernel-rows "$D/spyre_mixed_unsupported.pte" "$D/m.etdp" "$D/m.etrecord" > "$D/chk_default.log" 2>&1 \
  && check M3.default_no_kernel_rows PASS || check M3.default_no_kernel_rows FAIL "$(tail -3 "$D/chk_default.log" | tr '\n' ' ')"
EXECUTORCH_SPYRE_SYNC_EACH_KERNEL=1 "$R" --etdump_path "$D/sync.etdp" "$D" > "$D/sync.log" 2>&1
"$PY" "${CHK[@]}" "$D/spyre_mixed_unsupported.pte" "$D/sync.etdp" "$D/m.etrecord" > "$D/chk_sync.log" 2>&1 \
  && check M3.sync_each_kernel PASS || check M3.sync_each_kernel FAIL "$(tail -3 "$D/chk_sync.log" | tr '\n' ' ')"

D=$OUT/bucketed; mkdir -p "$D"
"$PY" examples/mlp/export_mlp.py --out-dir "$D" --buckets 1,4 --etrecord "$D/m.etrecord" > "$D.export.log" 2>&1
# export_mlp.py writes no runner manifest: write one case per bucket, with
# references from the exporter's own model (same seed, same construction order).
"$PY" - "$D" <<'PY' 2>&1 | grep -v -i warn
import sys, torch
sys.path.insert(0, "examples/mlp")
from export_mlp import MLP
d = sys.argv[1]
torch.manual_seed(0)
torch.randn(1, 64, dtype=torch.float16)  # export_mlp.py draws x before the model
mod = MLP(64, 128, 64).eval().half()
lines = ["pte spyre_mlp.pte"]
g = torch.Generator().manual_seed(1)
for b in (1, 4):
    x = torch.randn(b, 64, dtype=torch.float16, generator=g)
    with torch.no_grad():
        ref = mod.float()(x.float()).half()
    mod.half()
    x.numpy().tofile(f"{d}/x{b}.bin")
    ref.numpy().tofile(f"{d}/ref{b}.bin")
    lines += [f"case b{b}", f"input x{b}.bin fp16 2 {b} 64", f"output ref{b}.bin fp16 2 {b} 64"]
open(f"{d}/manifest.txt", "w").write("\n".join(lines) + "\n")
PY
EXECUTORCH_SPYRE_SYNC_EACH_KERNEL=1 "$R" --etdump_path "$D/sync.etdp" "$D" > "$D/sync.log" 2>&1
"$PY" "${CHK[@]}" "$D/spyre_mlp.pte" "$D/sync.etdp" "$D/m.etrecord" > "$D/chk_sync.log" 2>&1
if grep -q "^PASS" "$D/chk_sync.log" && grep -q "buckets used=\[0, 1\]" "$D/chk_sync.log" \
   && grep -aq "^MATCH: pass" "$D/sync.log"; then
  check M3.buckets PASS "$(grep -a 'buckets used' "$D/chk_sync.log" | head -1 | sed 's/^ *//')"
else
  check M3.buckets FAIL "$(tail -4 "$D/chk_sync.log" | tr '\n' ' ')"
fi

# ---- M6b: device-side kernel timestamps (SPYRE_AIUPTI=1 builds only) -----------
# The same kernel rows as sync-each-kernel, from libaiupti instead of a sync per
# kernel: check_kernel_events.py must pass unchanged, every kernel row must say
# source=device, and the runner's own MATCH gate must still pass.
if [ "${SPYRE_AIUPTI:-0}" = 1 ]; then
  for m in mixed bucketed; do
    D=$OUT/$m; P=$(ls "$D"/*.pte | head -1)
    EXECUTORCH_SPYRE_DEVICE_TIMESTAMPS=1 "$R" --etdump_path "$D/dts.etdp" "$D" > "$D/dts.log" 2>&1
    "$PY" "${CHK[@]}" "$P" "$D/dts.etdp" "$D/m.etrecord" > "$D/chk_dts.log" 2>&1
    SRC=$(inspect_py "$D/dts.etdp" <<'PY'
import sys
from executorch.devtools.etdump.serialize import deserialize_from_etdump_flatcc
dump = deserialize_from_etdump_flatcc(open(sys.argv[1], "rb").read())
md = [bytes(e.profile_event.delegate_debug_metadata or b"").decode()
      for rd in dump.run_data if rd.name == "Execute" for e in rd.events or []
      if e.profile_event and e.profile_event.delegate_debug_id_str
      and e.profile_event.delegate_debug_id_str.split("/")[-1].startswith("k")]
print(f"kernel_rows={len(md)} device={sum(m == 'source=device' for m in md)}")
PY
)
    if grep -q "^PASS" "$D/chk_dts.log" && ! grep -aq "MATCH.*fail" "$D/dts.log" \
       && echo "$SRC" | grep -Eq "kernel_rows=([1-9][0-9]*) device=\1$"; then
      check "M6b.device_ts.$m" PASS "$SRC"
    else
      check "M6b.device_ts.$m" FAIL "$SRC $(grep -a 'device kernel times\|unavailable' "$D/dts.log" | head -1) $(tail -2 "$D/chk_dts.log" | tr '\n' ' ')"
    fi
  done
fi

# ---- M4: delegate outputs + numeric gap ---------------------------------------
D=$OUT/linear; mkdir -p "$D"
export_model "$D" --model torch.nn:Linear --model-kwargs '{"in_features":64,"out_features":64}' --input 1,64
"$R" --etdump_path "$D/m.etdp" --debug_level outputs "$D" > "$D/run.log" 2>&1
RUNNER_ERR=$(grep -ao "max_abs_err = [0-9.]*" "$D/run.log" | head -1 | awk '{print $3}')
GAP=$(inspect_py "$D" <<'PY'
import sys
from executorch.backends.spyre.devtools import max_abs_error
d = sys.argv[1]
df = max_abs_error(f"{d}/m.etdp", f"{d}/m.etrecord", f"{d}/m.etdp.debug.bin")
print(f"{df.iloc[0]['gap'][0]:.6f}" if len(df) == 1 else f"rows={len(df)}")
PY
)
GAP=$(echo "$GAP" | tail -1)
if [ -n "$RUNNER_ERR" ] && [ "$GAP" = "$RUNNER_ERR" ]; then
  check M4.numeric_gap PASS "gap=$GAP runner max_abs_err=$RUNNER_ERR"
else
  check M4.numeric_gap FAIL "gap=$GAP runner max_abs_err=${RUNNER_ERR:-?}"
fi

# ---- #11: intermediate_output_tap partitioning (reported, not gated) -----------
for mode in allowlist fallbacklist; do
  "$PY" scripts/devtools/eval/tap_partition.py --mode "$mode" > "$OUT/tap_$mode.log" 2>&1 \
    && check eval.tap_partition.$mode PASS "$(grep -c 'delegates=' "$OUT/tap_$mode.log") rows, see $OUT/tap_$mode.log" \
    || check eval.tap_partition.$mode FAIL "$(tail -2 "$OUT/tap_$mode.log" | tr '\n' ' ')"
done

# ---- #11: BundledProgram verdicts vs the manifest gate -------------------------
# Same cases and files as the manifest; the bundled verdicts never change the
# runner's exit code. PASS when the bundled gate-tolerance verdict agrees with
# the manifest MATCH verdict on every model.
for m in linear mixed bucketed; do
  D=$OUT/$m
  [ -f "$D/manifest.txt" ] || continue
  "$PY" scripts/devtools/eval/bundle_cases.py "$D" > "$D/bundle.log" 2>&1
  "$R" --bundled "$D" > "$D/bundled_run.log" 2>&1
  MAN=$(grep -a "^MATCH: " "$D/bundled_run.log" | tail -1 | awk '{print $2}')
  BUN=$(grep -a "^BUNDLED: " "$D/bundled_run.log" | tail -1)
  GATE=$(echo "$BUN" | grep -o "gate=[a-z]*" | cut -d= -f2)
  if [ -n "$MAN" ] && [ "$MAN" = "$GATE" ]; then
    check eval.bundled.$m PASS "manifest=$MAN $BUN"
  elif [ "$m" = bucketed ] && [ "$MAN" = pass ] \
       && grep -aq "^BUNDLED\[$(( $(grep -c '^case ' "$D/manifest.txt") - 1 ))\]: gate=pass" "$D/bundled_run.log"; then
    # Known: verify_method_outputs compares the full planned (largest-bucket)
    # output, so only the largest bucket (the last case) can pass; smaller
    # buckets fill only its front (see bundled_util.h). PASS when the largest
    # bucket agrees with the manifest.
    check eval.bundled.$m PASS "known limitation: only the largest bucket is comparable; manifest=$MAN $BUN"
  else
    check eval.bundled.$m FAIL "manifest=${MAN:-?} ${BUN:-no BUNDLED line, see $D/bundled_run.log}"
  fi
done

# ---- the documented example -----------------------------------------------------
RUN_BUILD=$RUN_BUILD PYTHON=$PY bash examples/mlp/devtools_demo.sh "$OUT/example" > "$OUT/example.log" 2>&1
if grep -aq "^OK$" "$OUT/example.log"; then
  check example.devtools_demo PASS "$(grep -a 'Spyre phase rows' "$OUT/example.log")"
else
  check example.devtools_demo FAIL "see $OUT/example.log"
fi

DONE=1
echo "=== checks EXIT $FAILED ==="
exit "$FAILED"
