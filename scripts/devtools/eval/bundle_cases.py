#!/usr/bin/env python3
# Copyright 2026 The ExecuTorch-Spyre Authors.
# Licensed under the Apache License, Version 2.0.
"""Write a BundledProgram (.bpte) with the same cases as a coverage manifest.

``spyre_coverage_runner --bundled DIR`` then verifies the device outputs against
the bundled expected outputs, with ExecuTorch's verifier, next to the existing
manifest gate. Each manifest ``case`` becomes one bundled test case, using the
same input and reference files, so the two verdicts are about the same data.

Usage: ``python bundle_cases.py ARTIFACTS_DIR``. Reads ``manifest.txt``, writes
``spyre.bpte`` next to it.
"""

import os
import sys

import numpy as np
import torch

from executorch.devtools.bundled_program.config import MethodTestCase, MethodTestSuite
from executorch.devtools.bundled_program.core import BundledProgram
from executorch.devtools.bundled_program.serialize import (
    serialize_from_bundled_program_to_flatbuffer,
)

_DT = {"fp16": np.float16, "fp32": np.float32, "int64": np.int64, "bool": np.bool_}


def _load(path, dtype, shape):
    arr = np.fromfile(path, dtype=_DT[dtype])
    return torch.from_numpy(arr.reshape(shape).copy())


def read_manifest(d):
    """Return (pte_name, [case...]); a case is (name, [input specs], output spec)."""
    pte, cases, cur = None, [], None
    for line in open(os.path.join(d, "manifest.txt")):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] == "pte":
            pte = parts[1]
        elif parts[0] == "case":
            cur = {
                "name": parts[1] if len(parts) > 1 else "",
                "inputs": [],
                "output": None,
            }
            cases.append(cur)
        elif parts[0] in ("input", "output"):
            if cur is None:  # the implicit first case of a single-shape manifest
                cur = {"name": "", "inputs": [], "output": None}
                cases.append(cur)
            fn, dt, nd = parts[1], parts[2], int(parts[3])
            shape = tuple(int(x) for x in parts[4 : 4 + nd])
            if parts[0] == "input":
                cur["inputs"].append((fn, dt, shape))
            else:
                cur["output"] = (fn, dt, shape)
    return pte, cases


def main(argv):
    d = argv[1]
    pte, cases = read_manifest(d)
    suite_cases = []
    for c in cases:
        ins = [_load(os.path.join(d, fn), dt, sh) for fn, dt, sh in c["inputs"]]
        fn, dt, sh = c["output"]
        exp = _load(os.path.join(d, fn), dt, sh)
        suite_cases.append(MethodTestCase(inputs=ins, expected_outputs=[exp]))
    bp = BundledProgram(
        executorch_program=None,
        method_test_suites=[
            MethodTestSuite(method_name="forward", test_cases=suite_cases)
        ],
        pte_file_path=os.path.join(d, pte),
    )
    out = os.path.join(d, "spyre.bpte")
    with open(out, "wb") as f:
        f.write(serialize_from_bundled_program_to_flatbuffer(bp))
    print(f"wrote {out} ({len(suite_cases)} test case(s), pte={pte})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
