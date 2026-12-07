# Device-side kernel timestamps: decision (devtools M6, #14)

**Status:** decision: **option 1.** Implemented opt-in in the delegate (issue #20); verified on a
pod for single-kernel delegates. Pod probes run on 2026-12-07. Part of epic #2.

## Problem

Per-kernel time in the ETDump exists only with `EXECUTORCH_SPYRE_SYNC_EACH_KERNEL=1`.
That syncs after each kernel, which serializes submission, so the numbers are relative
hotspots and not production timings (see [devtools.md](devtools.md)). The question is
whether to get real device-side start/end per kernel without serializing.

## What the torch-spyre source shows

Read from `third_party/torch-spyre` (`4283b158`), `torch_spyre/csrc/profiler/`.

- AIUPTI is compiled into torch-spyre's `_C.so` (`USE_SPYRE_PROFILER`, default on). There is
  no separate wheel.
- A kernel (`AIUPTI_ACTIVITY_KIND_CMPT`) record has `start`, `end`, `correlation_id`, raw
  `cycles_ts1..5`, and a `timestamps_estimated` flag. The profiler labels the result
  `calibrated`, or `estimated (host completion, 1 ns/tick)`.
- Activities are enabled through `AiuptiActivityApi::enableAiuptiActivities`, which takes a
  set of `libkineto::ActivityType`. There is no standalone "turn on kernel timestamps" call
  in this layer; the supported route is a Kineto/`torch.profiler` session.
- IR-instrumentation profiling and scratchpad utilization are listed as *Planned* in
  torch-spyre's profiling toolkit matrix (RFC 0601).

## Pod probe result

[`scripts/devtools/probe_aiupti_timestamps.py`](../scripts/devtools/probe_aiupti_timestamps.py)
ran 8 fp16 2048×2048 matmuls on the device under `torch.profiler` (CPU + PrivateUse1).
Image `icr.io/ai_sw_accel/2.0/torch-spyre:amd64`, torch 2.14.1, `FLEX_DEVICE=PF`.

| Question | Result |
|---|---|
| `timestamp_source` on kernel events | **`calibrated` on 8 of 8** (none `estimated`) |
| Raw `cycles_ts1..5` | Present and monotonic within each kernel |
| Kernel duration | 382–388 µs, stable across 8 runs |
| Kernel start vs correlated host launch event | +3.4 to +17.3 µs (never negative) |
| Kernel clock vs host clock | Trace `ts` + `baseTimeNanoseconds` falls inside the host `CLOCK_REALTIME` window read around the profiled region (first and last kernel both inside the 68 ms window) |

So the device timestamps are real, not host-completion estimates, and the profiler already
places them on `CLOCK_REALTIME`. ExecuTorch's default PAL ticks come from `steady_clock`
(`runtime/platform/default/posix.cpp`), which is a different clock. Converting needs one
`CLOCK_REALTIME − CLOCK_MONOTONIC` offset per run (1794986339125713 µs on this pod, identical
before and after the 68 ms profiled region); drift over a longer run was not measured.

## Options

| | Option 1: read AIUPTI directly in the delegate | Option 2: correlate with a torch-spyre Kineto trace | Option 3: defer |
|---|---|---|---|
| Needs | Link `libaiupti` into the runner, register buffer callbacks, enable CMPT, flush after the run | Run under a `torch.profiler` session, join to ETDump by kernel name | Nothing |
| Non-serializing | Yes (timestamps are calibrated) | Yes | No (stays sync-each-kernel) |
| Fits the C++ runners | Yes | No. The session lives in Python; the C++ runners have none | n/a |
| Main risks | Link conflict with the pod image's `libaiupti`; ABI drift (torch-spyre skips `test_basic_profile` because `libaiupti` grew a struct by 40 bytes, libaiupti #114); clock conversion to ExecuTorch ticks | Name join is fragile (kernel names carry an encoded provenance key under a 128-byte AIUPTI limit, `profiler_event.py`; our `k{k}` ids are not in them); no ETDump integration | Hotspot numbers stay perturbed |
| Overlap | Duplicates what RFC 0601 will provide in-tree | Reuses `aiu-trace-analyzer` | None |

## Decision

**Option 1, as a follow-up implementation issue, after two checks.** The deciding fact for
deferring was whether timestamps are calibrated; they are, so the benefit over
`SYNC_EACH_KERNEL` is real: non-serialized per-kernel times.

Not option 2: it cannot work from the C++ runners and has no ETDump path.

Still open before implementation starts (the issue should list them as its first tasks):

1. **Enable collection without `torch.profiler`.** The source only shows enabling through
   Kineto activity types. The embedded-Python delegate may need to start a profiler session
   itself, or call `aiuptiActivityEnable` directly. Neither was tried.
2. **`libaiupti` link conflict.** Taken from the issue and not reproduced. The probe ran
   Python-side, where torch-spyre's own `_C.so` already links it.
3. **RFC 0601 overlap.** If in-tree kernel instrumentation lands first, reuse it.

Interim guidance for users who need real kernel timings now: run the model from Python under
`torch.profiler` (CPU + PrivateUse1) and read the kernel rows in the trace. That path is
separate from the ETDump and is not correlated to it.

## Direct-collection probe (issue #20, 2026-12-07)

[`scripts/devtools/aiupti_direct_probe/`](../scripts/devtools/aiupti_direct_probe/) is a
small C++ shim (`aiuptiActivityRegisterCallbacks` + `aiuptiActivityEnable(CMPT)` +
`aiuptiFlushAllActivities`, no Kineto) driven from Python. Same pod image, 8 matmuls per phase.

| Question | Result |
|---|---|
| CMPT records without `torch.profiler` | **8 of 8 delivered**, `timestamps_estimated == 0`, no dropped records, 0 other record kinds |
| Units and clock of `start`/`end` | **Nanoseconds on `CLOCK_REALTIME`**: inside the host window read around the run; as microseconds it is not |
| Durations | 378–385 µs, matching the 382–388 µs seen under `torch.profiler` |
| Link conflict | None seen: the shim links the same `/opt/ibm/spyre/runtime/lib/libaiupti.so` that torch-spyre's `_C.so` resolves, and loads in the same process |
| Direct collector, then `torch.profiler` | **The profiler fails**: `RuntimeError: Kineto Profiler on AIU got error from function enableAiuptiActivities. The error code is 1`. Disabling CMPT first does not help; the next attempt fails in `disablePtiActivities` |
| After that failure, direct collector again | Recovers: 8 of 8 records |
| `torch.profiler` finished, then direct collector | Works: 8 of 8 records |

So the two collectors are **mutually exclusive in one process while both are armed**. Whichever
registers its callbacks first wins; a later `torch.profiler` start raises. That the failing call
is the callback registration is an inference from the call order, not checked: the error code
is the only evidence. Not tested: arming the direct collector while a profiler session is
already active.

Consequences for #20:

- Devtools collection must be opt-in and documented as not combinable with `torch.profiler` in
  the same process. Failing loudly beats silent loss, and torch.profiler already does that.
- The ns/`CLOCK_REALTIME` unit settles the conversion to ExecuTorch ticks: one
  `CLOCK_REALTIME − steady_clock` offset per run.
- Still open: a delegate launched by `spyre_runner` (the shim ran in a Python process),
  offset drift over a long run, timer wrap-around, and the RFC 0601 overlap.

## What the first probe does not show

- Only eager matmuls were profiled, not a delegate launched by `spyre_runner`. The delegate
  launches through the same `_C.so`, but that was not run.
- One pod, one run, one kernel shape. Multi-kernel ordering and timer wrap-around are not
  covered (torch-spyre's `test_kernel_timestamp_after_cpu_dispatch` targets the latter).
- The `CLOCK_REALTIME` alignment is a containment check inside a 68 ms window, not a
  microsecond-level calibration.

## Implementation (issue #20)

`runtime/SpyreAiuptiCollector.h` (libaiupti calls) and `runtime/SpyreDeviceTime.h` (clock
conversion and record-to-kernel mapping, host-tested), wired into `SpyreBackend::execute` and
`init`. Usage and caveats: [devtools.md](devtools.md). Pod findings from building it:

- **Arm the collector at load, not at the first launch.** Armed right before the first
  `execute()`, the first kernel record of the process was `timestamps_estimated=1` and no kernel
  row was logged. Armed at `init()` (the `.pte` load), all rows were calibrated. A standalone
  Python test did not reproduce the estimated first record whether the collector started before
  or after a warm-up, so the cause is not established; arming early is what was verified to work.
- **Rows match sync-each-kernel structurally.** `check_kernel_events.py` passes unchanged on the
  mixed (two delegates) and bucketed (two buckets) models, every kernel row is marked
  `source=device`, and the runner's own MATCH gate passes.
- **Agreement with `torch.profiler`** (`scripts/devtools/compare_device_ts.sh`, one pod, 2026-12-07).
  `Linear(n, 64)` fp16 on an `[n, n]` input, exported through the delegate and run in its own
  process (3 runs), against the same op in eager torch-spyre under `torch.profiler` (5 runs, its
  own process, since the two collectors cannot share one). Median durations in us:

  | n | device (ETDump) | `torch.profiler` | device / profiler |
  |---|---|---|---|
  | 256 | 5.8 | 4.5 | 1.29 |
  | 1024 | 28.6 | 26.5 | 1.08 |
  | 2048 | 63.5 | 57.3 | 1.11 |
  | 4096 | 230.4 | 217.2 | 1.06 |

  All rows are calibrated (`source=device` / `timestamp_source=calibrated`) and the runner's MATCH
  gate passes. The delegate's rows are always longer, by 6-11 % from n = 1024 up and by 1.3 us on
  the 5 us kernel. The ranges do not overlap at any size (e.g. n = 2048: device 62.2-63.7 us,
  profiler 57.0-60.2 us), so this is a real difference, not noise. The two paths compile the op
  separately (delegate vs eager torch-spyre) and only durations were compared; which side
  accounts for the difference was not investigated. Stated tolerance: device time is within
  12 % of `torch.profiler` for kernels of 25 us and longer on this model. Single-stick output only: the
  partitioner keeps a wider output-bound matmul on CPU, so `Linear(n, n)` is not delegated.
