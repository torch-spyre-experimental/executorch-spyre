#!/usr/bin/env python3
# Copyright 2026 The ExecuTorch-Spyre Authors.
# Licensed under the Apache License, Version 2.0.
"""Pod probe for issue #14: are AIUPTI kernel timestamps calibrated?

Runs a few fp16 matmuls on the Spyre device under ``torch.profiler``
(CPU + PrivateUse1), exports the chrome trace, and prints for every kernel event:

  * ``timestamp_source``  ("calibrated" or "estimated (host completion, 1 ns/tick)")
  * the raw ``cycles_ts`` TS1..TS5
  * start - launch delta against the correlated ``aiuLaunchControlBlocks`` host event
  * kernel duration

It also prints host clock readings taken just before and after the profiled region
(CLOCK_REALTIME and CLOCK_MONOTONIC, in us), so the trace ``ts`` can be placed on one
of them. Nothing here is gated; it only reports. Run in the pod, not on a laptop.

Usage: python probe_aiupti_timestamps.py [--iters N] [--size S] [--trace PATH]
"""
import argparse
import json
import math
import time
from collections import Counter

import torch
from torch.profiler import ProfilerActivity, profile


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--trace", default="aiupti_probe_trace.json")
    a = ap.parse_args()

    x = torch.randn((a.size, a.size), dtype=torch.float16, device="spyre")
    y = torch.randn((a.size, a.size), dtype=torch.float16, device="spyre")
    torch.matmul(x, y)  # warm up outside the profiled region
    torch.spyre.synchronize()

    real0, mono0 = time.time_ns() // 1000, time.monotonic_ns() // 1000
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]
    ) as prof:
        for _ in range(a.iters):
            torch.matmul(x, y)
        torch.spyre.synchronize()
    real1, mono1 = time.time_ns() // 1000, time.monotonic_ns() // 1000
    prof.export_chrome_trace(a.trace)

    events = json.load(open(a.trace))["traceEvents"]
    print(f"host_us before: realtime={real0} monotonic={mono0}")
    print(f"host_us after : realtime={real1} monotonic={mono1}")
    cats = Counter(e.get("cat") for e in events if isinstance(e, dict))
    print("event categories:", dict(cats))

    launches = {}
    for e in events:
        if (
            isinstance(e, dict)
            and e.get("ph") == "X"
            and e.get("cat") == "privateuse1_runtime"
            and e.get("name") == "aiuLaunchControlBlocks"
        ):
            c = e.get("args", {}).get("correlation")
            if c is not None:
                launches[c] = e

    kernels = [
        e
        for e in events
        if isinstance(e, dict) and e.get("ph") == "X" and e.get("cat") == "kernel"
    ]
    print(f"kernel events: {len(kernels)}  launch events: {len(launches)}")
    sources = Counter()
    for e in kernels:
        args = e.get("args", {})
        src = args.get("timestamp_source", "<missing>")
        sources[src] += 1
        launch = launches.get(args.get("correlation"))
        delta = (e["ts"] - launch["ts"]) if launch and _num(e.get("ts")) else None
        print(
            f"  kernel ts={e.get('ts')} dur={e.get('dur')}us "
            f"start-launch={delta}us source={src!r} cycles_ts={args.get('cycles_ts')} "
            f"name={e.get('name')!r}"
        )
    print("timestamp_source counts:", dict(sources))
    print("PROBE DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
