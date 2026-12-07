#!/usr/bin/env python3
# Copyright 2026 The ExecuTorch-Spyre Authors.
# Licensed under the Apache License, Version 2.0.
"""Issue #20 probe: AIUPTI kernel records without torch.profiler.

Phases (each prints a ``PHASE <n> ...`` line, then facts; nothing is gated):

  1. Direct collection. Warm up the device, call libaiupti through the C++ shim
     (register callbacks + enable CMPT), run N matmuls, flush. Are CMPT records
     delivered, are they ``timestamps_estimated == 0``, and how do their
     start/end compare to the host CLOCK_REALTIME window around the run?
  2. Coexistence. With the direct collector still registered, run the same
     matmuls under torch.profiler. Does the profiler still see kernel events,
     and does the direct collector still receive records?
  3. After the profiler exits, run N matmuls again. Does the direct collector
     recover, or has the profiler replaced / disabled it?

``--order profiler-first`` runs the profiler first, then tries the direct
collector (separate process, so state does not leak between orders).

Usage (in the pod, after building libaiupti_direct.so next to this file):
    python aiupti_direct_probe.py --lib ./libaiupti_direct.so [--iters 8] [--size 2048]
"""
import argparse
import ctypes
import json
import os
import tempfile
import time

import torch
from torch.profiler import ProfilerActivity, profile


def load(lib_path):
    lib = ctypes.CDLL(lib_path)
    lib.aiupti_direct_start.restype = ctypes.c_int
    lib.aiupti_direct_flush.restype = ctypes.c_int
    lib.aiupti_direct_stop.restype = ctypes.c_int
    lib.aiupti_direct_count.restype = ctypes.c_size_t
    lib.aiupti_direct_dump.restype = ctypes.c_size_t
    lib.aiupti_direct_dump.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.aiupti_direct_stats.argtypes = [ctypes.POINTER(ctypes.c_size_t)]
    return lib


def records(lib):
    buf = ctypes.create_string_buffer(1 << 20)
    n = lib.aiupti_direct_dump(buf, len(buf))
    out = []
    for line in buf.raw[:n].decode().splitlines():
        p = line.split(" ", 9)
        out.append(
            dict(
                corr=int(p[0]),
                start=int(p[1]),
                end=int(p[2]),
                estimated=int(p[3]),
                cycles=[int(v) for v in p[4:9]],
                name=p[9],
            )
        )
    return out


def stats(lib):
    a = (ctypes.c_size_t * 4)()
    lib.aiupti_direct_stats(a)
    return dict(buf_requested=a[0], buf_completed=a[1], other_kinds=a[2], dropped=a[3])


def run(x, y, iters):
    r0 = time.time_ns()
    for _ in range(iters):
        torch.matmul(x, y)
    torch.spyre.synchronize()
    return r0, time.time_ns()


def report(tag, lib, win):
    rs = records(lib)
    print(f"  [{tag}] direct CMPT records: {len(rs)}  stats={stats(lib)}")
    r0, r1 = win
    for r in rs:
        # AIUPTI start/end units are not documented here; report raw and the
        # value scaled as ns, us for comparison with the host window.
        print(
            f"    corr={r['corr']} start={r['start']} end={r['end']} "
            f"dur_raw={r['end'] - r['start']} estimated={r['estimated']} "
            f"cycles={r['cycles']} name={r['name']!r}"
        )
    if rs:
        s = rs[0]["start"]
        print(f"  [{tag}] host window ns: {r0} .. {r1}")
        for unit, mult in (("ns", 1), ("us", 1000)):
            v = s * mult
            print(
                f"  [{tag}] first start as {unit} -> {v}  inside_host_realtime_window={r0 <= v <= r1}"
            )
    return rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument(
        "--order", choices=["direct-first", "profiler-first"], default="direct-first"
    )
    a = ap.parse_args()

    x = torch.randn((a.size, a.size), dtype=torch.float16, device="spyre")
    y = torch.randn((a.size, a.size), dtype=torch.float16, device="spyre")
    torch.matmul(x, y)
    torch.spyre.synchronize()

    lib = load(os.path.abspath(a.lib))

    def under_profiler():
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            trace = f.name
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]
        ) as prof:
            win = run(x, y, a.iters)
        prof.export_chrome_trace(trace)
        kern = [
            e
            for e in json.load(open(trace))["traceEvents"]
            if isinstance(e, dict) and e.get("cat") == "kernel" and e.get("ph") == "X"
        ]
        return win, len(kern)

    if a.order == "direct-first":
        print("PHASE 1 direct collection, no torch.profiler")
        rc = lib.aiupti_direct_start()
        print(f"  start rc={rc}")
        win = run(x, y, a.iters)
        print(f"  flush rc={lib.aiupti_direct_flush()}")
        p1 = report("phase1", lib, win)

        print("PHASE 2 collector still registered AND enabled, start torch.profiler")
        lib.aiupti_direct_clear()
        try:
            win, nk = under_profiler()
            print(f"  profiler OK, kernel events: {nk}")
            print(f"  flush rc={lib.aiupti_direct_flush()}")
            report("phase2", lib, win)
        except Exception as e:  # noqa: BLE001 - report whatever the profiler raises
            print(f"  profiler FAILED: {type(e).__name__}: {e}")

        print(
            "PHASE 2b disable CMPT in the direct collector, then start torch.profiler"
        )
        print(f"  stop rc={lib.aiupti_direct_stop()}")
        lib.aiupti_direct_clear()
        try:
            win, nk = under_profiler()
            print(f"  profiler OK, kernel events: {nk}")
        except Exception as e:  # noqa: BLE001
            print(f"  profiler FAILED: {type(e).__name__}: {e}")

        print("PHASE 3 re-enable the direct collector after the above")
        lib.aiupti_direct_clear()
        print(f"  start rc={lib.aiupti_direct_start()}")
        win = run(x, y, a.iters)
        print(f"  flush rc={lib.aiupti_direct_flush()}")
        p3 = report("phase3", lib, win)
        print(
            "SUMMARY phase1=%d phase3=%d, expected %d each"
            % (len(p1), len(p3), a.iters)
        )
    else:
        print("PHASE A torch.profiler first, then the direct collector")
        win, nk = under_profiler()
        print(f"  profiler OK, kernel events: {nk}")
        lib.aiupti_direct_clear()
        rc = lib.aiupti_direct_start()
        print(f"  direct start rc={rc}")
        win = run(x, y, a.iters)
        print(f"  flush rc={lib.aiupti_direct_flush()}")
        pa = report("phaseA", lib, win)
        print("SUMMARY phaseA=%d, expected %d" % (len(pa), a.iters))

    print("stop rc=%d" % lib.aiupti_direct_stop())
    print("PROBE DONE")


if __name__ == "__main__":
    main()
