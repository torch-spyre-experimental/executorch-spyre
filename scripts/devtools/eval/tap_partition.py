#!/usr/bin/env python3
# Copyright 2026 The ExecuTorch-Spyre Authors.
# Licensed under the Apache License, Version 2.0.
"""Does intermediate_output_tap change how Spyre partitions a model? (issue #11)

For each model, lowers it with the Spyre partitioner twice: untapped, and
tapped with ``tap_intermediate_outputs_`` (+ ``strip_taps_`` after lowering,
which is the documented order). Reports the delegate count, the CPU-fallback
node count, and the program output count. Run it on a pod, where torch_spyre
is importable; it needs no device.

A tap is a program output, so it changes the output layout the partitioner
sees. Two effects matter for Spyre: extra delegate outputs, and a wide output
reaching the host (the >64-wide scrambled-output gate, see
``_writes_scrambled_output``). A change in ``delegates`` or ``cpu_nodes`` is a
partitioning change the tap introduces; the numbers are the evidence.

Usage: ``python tap_partition.py [--mode allowlist|fallbacklist]``
"""

import argparse
import copy
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import torch  # noqa: E402
from executorch.devtools.intermediate_output_tap import (  # noqa: E402
    FULL_TENSOR,
    STATS,
    select_all_call_function,
    strip_taps_,
    tap_intermediate_outputs_,
)
from executorch.exir import to_edge_transform_and_lower  # noqa: E402

from executorch.backends.spyre import SpyrePartitioner  # noqa: E402


class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(64, 128)
        self.fc2 = torch.nn.Linear(128, 64)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class Mixed(torch.nn.Module):
    """fc -> sin (CPU fallback) -> relu: two Spyre delegates around a CPU op."""

    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(64, 64)

    def forward(self, x):
        return torch.relu(torch.sin(self.fc(x)))


class Wide(torch.nn.Module):
    """A 128-wide output: the case the scrambled-output gate is about."""

    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(64, 128)

    def forward(self, x):
        return torch.relu(self.fc(x))


MODELS = {"mlp": (MLP, (1, 64)), "mixed": (Mixed, (1, 64)), "wide": (Wide, (1, 64))}
TAPS = {
    "untapped": None,
    "tap-all STATS": [(select_all_call_function(), STATS)],
    "tap-all FULL_TENSOR": [(select_all_call_function(), FULL_TENSOR)],
}


def lower(model_cls, shape, rules):
    mod = model_cls().eval().half()
    x = torch.randn(*shape, dtype=torch.float16)
    ep = torch.export.export(mod, (x,))
    n_taps = 0
    if rules is not None:
        ep, specs = tap_intermediate_outputs_(copy.deepcopy(ep), rules=rules)
        n_taps = len(specs)
    part = SpyrePartitioner()
    edge = to_edge_transform_and_lower(ep, partitioner=[part])
    if rules is not None:
        strip_taps_(edge)
    report = part.last_report
    n_outputs = len(edge.exported_program().graph.output_node().args[0])
    return {
        "delegates": report["n_partitions"],
        "cpu_nodes": report["n_cpu_nodes"],
        "taps": n_taps,
        "program_outputs": n_outputs,
    }


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        default=os.environ.get("EXECUTORCH_SPYRE_PARTITION_MODE", "fallbacklist"),
    )
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv[1:])
    os.environ["EXECUTORCH_SPYRE_PARTITION_MODE"] = args.mode
    rows = []
    for name, (cls, shape) in MODELS.items():
        base = None
        for tap_name, rules in TAPS.items():
            try:
                r = lower(cls, shape, rules)
                err = None
            except Exception as e:  # a tap can make lowering fail; that is a result too
                r, err = None, f"{type(e).__name__}: {str(e).splitlines()[0][:140]}"
            if tap_name == "untapped":
                base = r
            delta = (
                None
                if (r is None or base is None)
                else {k: r[k] - base[k] for k in ("delegates", "cpu_nodes")}
            )
            rows.append(
                {
                    "model": name,
                    "tap": tap_name,
                    "result": r,
                    "delta": delta,
                    "error": err,
                }
            )
    if args.json:
        print(json.dumps(rows, indent=1))
    else:
        print(f"mode={args.mode}")
        for row in rows:
            r = row["result"]
            if r is None:
                print(f"  {row['model']:<6} {row['tap']:<22} ERROR {row['error']}")
            else:
                d = row["delta"] or {}
                print(
                    f"  {row['model']:<6} {row['tap']:<22} delegates={r['delegates']} "
                    f"cpu_nodes={r['cpu_nodes']} taps={r['taps']} outputs={r['program_outputs']}"
                    f"  Δdelegates={d.get('delegates', 0):+d} Δcpu={d.get('cpu_nodes', 0):+d}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
