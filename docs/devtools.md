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
| Events *inside* the Spyre delegate (h2d / alloc / launch / sync / d2h, per kernel) | Not yet (planned) |
| Delegate outputs / intermediates in the debug buffer | Not yet (planned) |

Until the in-delegate events land, a Spyre delegate shows up in the Inspector
as a single `DELEGATE_CALL` row.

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

## 4. Inspect

```python
from executorch.devtools import Inspector

insp = Inspector(etdump_path="out/lin/lin.etdp", etrecord="out/lin/lin.etrecord")
insp.print_data_tabular()
```

## See also

- [setup_pod.md](setup_pod.md): pod environment.
- [setup-reference.md](setup-reference.md#building-the-c-runtime): the runtime build.
- [debugging-guide.md](debugging-guide.md): MOCK vs PF device and other pitfalls.
