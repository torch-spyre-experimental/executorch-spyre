<!--
Copyright 2026 The ExecuTorch-Spyre Authors.
Licensed under the Apache License, Version 2.0.
-->

# ExecuTorch devtools (ETRecord / ETDump / Inspector)

This page shows how to profile and debug a Spyre `.pte` with the ExecuTorch
developer tools: export with an **ETRecord**, run on a Spyre pod to get an
**ETDump**, and open both in the ExecuTorch **Inspector**.

Status (tracked in issue #2):

| Piece | State |
|---|---|
| ETRecord export (`--etrecord`) and the delegate debug map | Available |
| Devtools-enabled runtime build and runner flags (`--etdump_path`) | Available |
| ETDump op-level events (CPU-fallback ops, one `DELEGATE_CALL` per delegate) | Available |
| Phase events *inside* the Spyre delegate (`h2d`, `alloc`, `launch_submit`, `device_sync`, `d2h`) | Available |
| Per-delegate `init` event | Not emitted (ExecuTorch limitation, see below) |
| Per-kernel events (`k0`, `b1/k0`, ...) | Available with `EXECUTORCH_SPYRE_SYNC_EACH_KERNEL=1` (see below) |
| Delegate outputs in the debug buffer (`--debug_level outputs`) and the numeric gap | Available |
| Per-kernel intermediates in the debug buffer | Not yet (planned) |
| Device-side kernel timestamps without serializing | Opt-in; verified on a pod for single-kernel delegates (see below) |

## 1. Export with an ETRecord

Every exporter takes `--etrecord PATH`:

```bash
executorch-spyre-export --model torch.nn:Linear \
  --model-kwargs '{"in_features":64,"out_features":64}' --input 1,64 \
  --out-dir out/lin --etrecord out/lin/lin.etrecord
```

## 2. Build the runtime with devtools (pod)

Devtools are a build-time choice. `SPYRE_DEVTOOLS=1` builds ExecuTorch with
`EXECUTORCH_BUILD_DEVTOOLS`, `EXECUTORCH_ENABLE_EVENT_TRACER` and
`EXECUTORCH_ENABLE_BUNDLE_IO`, and the runners with
`-DEXECUTORCH_SPYRE_DEVTOOLS=ON`:

```bash
SPYRE_DEVTOOLS=1 bash scripts/build_device_runtime.sh
```

The default (`SPYRE_DEVTOOLS=0`) builds exactly as before. The ExecuTorch
install remembers which mode built it, so switching modes rebuilds it instead
of reusing an install of the other kind.

When configuring the runners by hand, `-DEXECUTORCH_SPYRE_DEVTOOLS=ON` fails at
configure time if the ExecuTorch install lacks `etdump` or was built without the
event tracer. Without the tracer every hook compiles to a no-op, and the run
would produce an empty ETDump without any error.

A hand configure also needs `-DEXECUTORCH_ROOT=<ExecuTorch source tree>` (the
build script passes it): the ExecuTorch install ships the etdump libraries but
not their headers.

## 3. Run and write an ETDump

All four runners accept the same flags, before or after their own arguments:

| Flag | Meaning |
|---|---|
| `--etdump_path PATH` | Write an ETDump to `PATH` after the run. |
| `--debug_level none\|outputs\|intermediates` | What to log into the debug buffer (default `none`). |
| `--debug_buffer_size BYTES` | Debug buffer size (default 16 MiB). Written to `PATH.debug.bin` when the level is not `none`. |

```bash
export FLEX_DEVICE=PF FLEX_COMPUTE=SENTIENT   # never profile a MOCK device
build-spyre/spyre_coverage_runner --etdump_path out/lin/lin.etdp out/lin
```

The runner prints `ETDUMP: wrote out/lin/lin.etdp (N bytes)`. It writes the
file even when `forward()` or the reference compare fails, so a failing run can
still be inspected.

Notes:

- `FLEX_DEVICE=PF` matters even more here: a MOCK run still produces a normal
  ETDump, but its timings and values are meaningless.
- `spyre_coverage_runner` traces the verification pass (one ETDump run block per
  manifest case), not the optional `EXECUTORCH_SPYRE_PERF_ITERS` loop.
- `spyre_llm_runner` supports the flags in `--mode components` and
  `--mode runner`, but not in `--mode factory`: the stock factory builds its own
  Module without a tracer.
- Using these flags with a runner built without devtools exits with status 2
  and a message saying so.

What a run shows today (MLP with a CPU `aten::sin` between two delegates, on a
Spyre pod, in allowlist mode):

```
-- block 'Execute': 5 events
   DELEGATE_CALL        backend=SpyreBackend  ops=[permute_copy, addmm, ...]
   native_call_sin.out                        ops=[aten.sin.default]
   OPERATOR_CALL                              ops=[aten.sin.default]
   DELEGATE_CALL        backend=SpyreBackend  ops=[aten.relu.default]
   Method::execute
```

### Events inside the Spyre delegate

Each delegate call reports its phases to the ETDump. Their names are the
delegate debug ids that the AOT `debug_handle_map` maps to the partition's
nodes, so the Inspector links each row to its source ops:

| Event | What it times |
|---|---|
| `h2d` | Host-to-device input copies, including weight-cache lookups. |
| `alloc` | Device allocation of outputs, the scratch pool and inter-kernel buffers. |
| `launch_submit` | Submitting every kernel (`launchJobPlan` only enqueues). |
| `device_sync` | Waiting for the device: where the actual compute time shows up. |
| `d2h` | Device-to-host output copies. |

`h2d` and `launch_submit` carry metadata: the selected shape bucket and
`shape_key`, the number of host-to-device copies and weight-cache hits, and the
kernel count.

**No per-delegate `init` row.** ExecuTorch v1.5.1 records delegate events
logged during `Method::init` without an instruction id, so with more than one
delegate the Inspector cannot tell their `init` events apart and keeps only
one. The delegate therefore does not emit one; ExecuTorch's own `Method::init`
row shows the total, and `EXECUTORCH_SPYRE_PROFILE=1` logs the per-delegate
breakdown (`init_total_ms`, `tar_extract_ms`, `prepare_kernels_ms`).

**Per-kernel times.** Kernels are only enqueued and the device is synced once,
so by default there is no per-kernel time to report. Set
`EXECUTORCH_SPYRE_SYNC_EACH_KERNEL=1` to sync after every kernel; each one is
then logged under its id (`k{k}`, or `b{b}/k{k}` for a bucketed `.pte`). This
serializes submission, so use these numbers to find relative hotspots, not as
production timings, and do not expect them to add up to a normal
`device_sync`. In this mode `launch_submit` contains the kernels (each one is
synced inside it) and `device_sync` drops to almost nothing.

**Device-side kernel times (opt-in).** `EXECUTORCH_SPYRE_SYNC_EACH_KERNEL=1` times each
kernel from the host and serializes submission. To get the device's own start/end per kernel
*without* serializing, build with `SPYRE_DEVTOOLS=1 SPYRE_AIUPTI=1` and run with
`EXECUTORCH_SPYRE_DEVICE_TIMESTAMPS=1` and `--etdump_path`:

```bash
SPYRE_DEVTOOLS=1 SPYRE_AIUPTI=1 bash scripts/build_device_runtime.sh
EXECUTORCH_SPYRE_DEVICE_TIMESTAMPS=1 build-spyre/spyre_coverage_runner --etdump_path out/lin/lin.etdp out/lin
```

The delegate arms libaiupti's kernel-record collection when the `.pte` is loaded. After the one
device sync of each forward it maps the records onto the kernels in launch order. Rows carry the
kernel's own id (`k0`, `b1/k0`, ...) and the metadata `source=device`, so
`check_kernel_events.py` and the Inspector treat them like the other kernel rows. Device times
are converted onto ExecuTorch's tick clock with one offset measured per forward. `launch_submit`
and `device_sync` keep their normal, unserialized meaning. Things to know:

- **Not combinable with `torch.profiler` in the same process.** While the collector is armed,
  starting `torch.profiler` raises `Kineto Profiler on AIU got error ... enableAiuptiActivities`
  (measured on the pod, see [devtools-device-timestamps.md](devtools-device-timestamps.md)).
- **One record per kernel, or no row.** Records are mapped only when their count equals the
  forward's kernel count and none is `timestamps_estimated`. Otherwise no kernel row is logged
  for that forward, and one `ET_LOG` error line names the reason (`count_mismatch`, `estimated`,
  `bad_span`), once per reason per process.
- **Sync-each-kernel wins** when both variables are set: the host-timed rows are logged and the
  device collector is not used.
- With the variable unset, or a build without `SPYRE_AIUPTI=1`, behaviour is unchanged. If the
  variable is set on a build without it, one error line says the build lacks it.
- **Verified on a pod only for single-kernel delegates** (the mixed and bucketed examples). A
  multi-kernel delegate cannot run yet (see #12), so the kernel-order mapping is covered by host
  tests only.

The existing `EXECUTORCH_SPYRE_PROFILE=1` log lines are unchanged and
independent of the ETDump.

**Checking kernel rows.** `scripts/devtools/check_kernel_events.py PTE ETDUMP
ETRECORD` compares a sync-each-kernel run with the kernel ids in the `.pte`'s
payload headers. For every forward it checks that the selected bucket's kernel
rows appear exactly once, in launch order, and that the `bucket` in the phase
metadata is the bucket that ran. It also reports any delegate row that does
not resolve to source ops. With `--no-kernel-rows` it checks a default run
instead, which must log no kernel rows.

`scripts/devtools/export_multikernel.py` exports `fc2(cumsum(fc1(x)))` as one
delegate (`--buckets 1,4` for a bucketed variant). In fallbacklist mode it
compiles to two kernels, but the current runtime rejects that payload: the
intermediate between the kernels is not device-resident ("host round-trip
edge"). It shows the multi-kernel header ids (`k0`, `k1`), but until the
runtime supports such edges it cannot run on a device.

### Delegate outputs and the numeric gap

With `--debug_level outputs` (or `intermediates`) the delegate logs each output
it returned to the host, after `d2h`, into the debug buffer
(`PATH.debug.bin`) under the id `out{j}` for output `j`. The export-time map
ties every `out{j}` to the partition's source ops, so
`Inspector.calculate_numeric_gap` can compare it with the CPU reference it
re-computes from the ETRecord.

For that, the ETRecord needs the run's inputs: every exporter's `--etrecord`
records the example inputs it exported with, so run the model on those same
inputs (the runner's manifest does).

```python
from executorch.backends.spyre.devtools import numeric_gap, max_abs_error

numeric_gap("out/lin/lin.etdp", "out/lin/lin.etrecord", "out/lin/lin.etdp.debug.bin", "L1")
max_abs_error(...)   # same arguments; comparable with the runner's max_abs_err
```

Notes:

- Outputs that only update the delegate's own KV-cache state never reach the
  host and are not logged.
- A bucketed `.pte` is logged at the selected bucket's real shape, but the
  ETRecord holds only one set of inputs, so compare gaps only for the shape that
  was exported.
- ExecuTorch v1.5.1 cannot write fp16 tensors to an ETDump. `SPYRE_DEVTOOLS=1`
  therefore applies the upstream fix as a patch (see
  [`scripts/patches/`](../scripts/patches/README.md)). A devtools install
  built before that patch is rebuilt automatically.
- ExecuTorch aborts the run if the debug buffer fills up. Size it with
  `--debug_buffer_size` (default 16 MiB).
- At this level ExecuTorch's own events for the delegate's *inputs* are also
  logged; they cost buffer space but are ignored by the comparison.
- ExecuTorch v1.5.1's Inspector cannot compute a gap while the Spyre phase rows
  are present (they share the delegate's instruction id and carry no data), so
  `numeric_gap` drops those rows before comparing. `inspect_run` still shows
  them.

## 4. Inspect

```python
from executorch.backends.spyre.devtools import inspect_run

insp = inspect_run("out/lin/lin.etdp", "out/lin/lin.etrecord")
```

`inspect_run` opens the ExecuTorch `Inspector` with the Spyre metadata parser
(`spyre_delegate_metadata_parser`) and prints the table. The same parser can
be passed to `Inspector(..., delegate_metadata_parser=...)` directly.

## intermediate_output_tap and BundledProgram

Both were evaluated on a Spyre pod in issue #11.

**`devtools/intermediate_output_tap`** (tap intermediate values as extra program outputs):

- **Partitioning:** tapping every op adds no delegates in allowlist or fallbacklist mode,
  so taps do not fragment the graph. The extra CPU nodes are the tap placeholders, which
  are never delegated.
- **`STATS` taps in fallbacklist mode do not compile.** The partitioner pulls the STATS
  reducer ops (`isnan`, `pow`, dtype casts) into the delegate, and Spyre has no kernels for
  them (`aten::isnan` is not registered for the `spyre` backend).
- **Use:** `FULL_TENSOR` taps, or allowlist mode, with Spyre. The `out{j}` delegate-output
  logging above is the supported way to get per-delegate numerics.

**BundledProgram** (`spyre_coverage_runner --bundled DIR`, using `DIR/spyre.bpte` from
`scripts/devtools/eval/bundle_cases.py`):

- **Static `.pte`:** the bundled verdict agrees with the manifest MATCH gate, at both the
  gate's tolerance (atol 0.1, rtol 0.02) and ExecuTorch's defaults (0.01 / 0.01).
- **Bucketed `.pte`:** only the largest bucket is comparable. ExecuTorch's
  `verify_method_outputs` compares the full planned output, and a smaller bucket fills
  only its front, so smaller buckets fail even when their values are right. The manifest
  gate compares the real prefix.
- **Error statistics:** ExecuTorch v1.5.1's `compute_method_output_error_stats` reads fp16
  outputs as fp32 and reports nonsense, so `--bundled` prints only the pass/fail verdicts.
  The upstream fix (pytorch/executorch#22018) is newer than v1.5.1.
- **Use:** keep the manifest gate. BundledProgram adds nothing for static models and is
  wrong for bucketed ones.

## Example and device checks

- [`examples/mlp/devtools_demo.sh`](../examples/mlp/devtools_demo.sh) does export → run → inspect on
  the MLP in one command on a pod. It prints the Inspector table with the Spyre phase rows and
  the numeric gap.
- [`examples/notebooks/02_run_on_device.ipynb`](../examples/notebooks/02_run_on_device.ipynb) has an
  optional devtools section (§4) that does the same for the matmul.
- [`scripts/devtools/pod/`](../scripts/devtools/pod/README.md) reruns the M2–M4 device checks on a
  fresh pod: `prep.sh` from the laptop, then `run_checks.sh` in the pod.

## See also

- [setup_pod.md](setup_pod.md): pod environment.
- [setup-reference.md](setup-reference.md#building-the-c-runtime): the runtime build.
- [debugging-guide.md](debugging-guide.md): MOCK vs PF device and other pitfalls.
