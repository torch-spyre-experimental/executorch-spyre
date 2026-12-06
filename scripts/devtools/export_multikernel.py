#!/usr/bin/env python3
# Copyright 2026 The ExecuTorch-Spyre Authors.
# Licensed under the Apache License, Version 2.0.
"""Export a .pte whose single Spyre delegate compiles to more than one kernel.

``fc2(cumsum(fc1(x)))`` is delegated as ONE partition (``--granularity model``):
inside it torch-spyre has no SDSC lowering for ``cumsum``, so Inductor splits the
graph into two SDSC kernels with an inter-kernel buffer -- the v2 multi-kernel
payload. ``--buckets 1,4`` additionally makes the batch dim dynamic, giving a v3
payload with one two-kernel set per bucket (ids ``b{b}/k{k}``).

Writes ``spyre_mk.pte``, ``mk.etrecord`` (with the run inputs), the runner's
``manifest.txt`` (one case per bucket) and inputs/references, so
``spyre_coverage_runner`` can run it and ``check_kernel_events.py`` can check
the resulting ETDump. Pod-only: needs torch-spyre for the SDSC compile.
"""

import argparse
import json
import os

import torch
from executorch.exir import to_edge
from executorch.exir.backend.backend_details import CompileSpec

from executorch.backends.spyre import SpyrePartitioner
from executorch.backends.spyre.devtools import save_etrecord


class LinearCumsumLinear(torch.nn.Module):
    def __init__(self, d_in=64, d_hidden=128):
        super().__init__()
        self.fc1 = torch.nn.Linear(d_in, d_hidden)
        self.fc2 = torch.nn.Linear(d_hidden, d_in)

    def forward(self, x):
        return self.fc2(torch.cumsum(self.fc1(x), dim=-1))


def _dump(path, t):
    t.detach().to(torch.float16).contiguous().cpu().numpy().tofile(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--buckets", default="", help="e.g. 1,4 -> v3 payload")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    buckets = [int(b) for b in args.buckets.split(",") if b.strip()]
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    mod = LinearCumsumLinear().eval().half()
    batches = buckets or [1]
    xs = {b: torch.randn(b, 64, dtype=torch.float16) for b in batches}

    compile_specs = [CompileSpec("spyre_partition_granularity", b"model")]
    if buckets:
        trace = torch.randn(max(buckets), 64, dtype=torch.float16)
        dim = torch.export.Dim("batch", min=min(buckets), max=max(buckets))
        ep = torch.export.export(mod, (trace,), dynamic_shapes={"x": {0: dim}})
        compile_specs.append(
            CompileSpec(
                "spyre_dynamic_buckets",
                json.dumps(
                    {"arg_dims": [{"arg": 0, "axis": 0}], "buckets": buckets}
                ).encode(),
            )
        )
        rec_inputs = (xs[max(buckets)],)
    else:
        ep = torch.export.export(mod, (xs[1],))
        rec_inputs = (xs[1],)

    edge = to_edge(ep, generate_etrecord=True)
    part = SpyrePartitioner(compile_specs, granularity="model")
    et = edge.to_backend(part).to_executorch()
    pte = os.path.join(args.out_dir, "spyre_mk.pte")
    with open(pte, "wb") as f:
        f.write(et.buffer)
    save_etrecord(et, os.path.join(args.out_dir, "mk.etrecord"), rec_inputs)

    manifest = ["pte spyre_mk.pte"]
    for b in batches:
        with torch.no_grad():
            ref = mod.float()(xs[b].float()).half()
        mod.half()
        _dump(os.path.join(args.out_dir, f"x{b}.bin"), xs[b])
        _dump(os.path.join(args.out_dir, f"ref{b}.bin"), ref)
        if len(batches) > 1:
            manifest.append(f"case b{b}")
        manifest.append(f"input x{b}.bin fp16 2 {b} 64")
        manifest.append(f"output ref{b}.bin fp16 2 {b} 64")
    with open(os.path.join(args.out_dir, "manifest.txt"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    n_dl = len(et.executorch_program.execution_plan[0].delegates)
    print(
        f"wrote {pte} ({len(et.buffer)} bytes, {n_dl} delegate(s), buckets={buckets or 'static'})"
    )


if __name__ == "__main__":
    main()
