#!/usr/bin/env python3
# Copyright 2026 The ExecuTorch-Spyre Authors.
# Licensed under the Apache License, Version 2.0.
"""Check a Spyre ETDump's in-delegate kernel events against its ``.pte``.

For every Spyre delegate in the program, read the kernel ``debug_id``s that
``preprocess`` wrote into its payload header (``k{k}`` or ``b{b}/k{k}``), then
check the ETDump of a run made with ``EXECUTORCH_SPYRE_SYNC_EACH_KERNEL=1``:

* every forward of the delegate logs one kernel row per kernel of the selected
  bucket, in launch order, with exactly that bucket's ids;
* every delegate-side row (phases, kernels, outputs) resolves to source ops
  through the ETRecord, i.e. nothing is unattributed;
* phase metadata names the bucket that was used.

With ``--no-kernel-rows`` it checks a default run instead (no
``EXECUTORCH_SPYRE_SYNC_EACH_KERNEL``): every forward must log *no* kernel rows,
since kernels are only enqueued and cannot be timed individually.

Exit status 0 when every check passes. Usage::

    check_kernel_events.py [--no-kernel-rows] PTE ETDUMP ETRECORD
"""

import json
import struct
import sys
from collections import defaultdict


def _headers(pte_path):
    from executorch.exir._serialize._program import deserialize_pte_binary

    prog = deserialize_pte_binary(open(pte_path, "rb").read()).program
    plan = prog.execution_plan[0]
    out = {}
    for di, d in enumerate(plan.delegates):
        if d.id != "SpyreBackend":
            continue
        raw = bytes(prog.backend_delegate_data[d.processed.index].data)
        (n,) = struct.unpack("<I", raw[:4])
        out[di] = json.loads(raw[4 : 4 + n])
    # instruction index of each delegate call
    instr_of = {}
    for ii, ins in enumerate(plan.chains[0].instructions):
        a = ins.instr_args
        if type(a).__name__ == "DelegateCall" and a.delegate_index in out:
            instr_of[ii] = a.delegate_index
    return out, instr_of


def _bucket_ids(header):
    """Per bucket: the kernel debug ids in launch order."""
    if "buckets" in header:
        return [[k.get("debug_id") for k in b["kernels"]] for b in header["buckets"]]
    return [[k.get("debug_id") for k in header["kernels"]]]


def main(argv):
    args = list(argv[1:])
    expect_none = "--no-kernel-rows" in args
    if expect_none:
        args.remove("--no-kernel-rows")
    pte, etdp, rec = args[:3]
    from executorch.devtools.etdump.serialize import deserialize_from_etdump_flatcc

    from executorch.backends.spyre.devtools import (
        PHASE_IDS,
        inspect_run,
        parse_phase_metadata,
    )

    headers, instr_of = _headers(pte)
    failures = []

    # Raw ETDump order is the emission order (the Inspector regroups events).
    dump = deserialize_from_etdump_flatcc(open(etdp, "rb").read())
    runs = defaultdict(list)  # instr -> [ [ids of one forward], ... ]
    bucket_of_run = defaultdict(list)
    for rd in dump.run_data:
        if rd.name != "Execute":
            continue
        cur = defaultdict(list)
        for ev in rd.events or []:
            p = ev.profile_event
            if p is None:
                continue
            did = p.delegate_debug_id_str
            if did and p.instruction_id in instr_of:
                if did == "h2d":  # a new forward of this delegate starts
                    if cur[p.instruction_id]:
                        runs[p.instruction_id].append(cur[p.instruction_id])
                    cur[p.instruction_id] = []
                    md = parse_phase_metadata(p.delegate_debug_metadata)
                    bucket_of_run[p.instruction_id].append(md.get("bucket"))
                if did not in PHASE_IDS and not did.startswith("out"):
                    cur[p.instruction_id].append(did)
        for i, ids in cur.items():
            runs[i].append(ids)

    print(f"{len(headers)} Spyre delegate(s)")
    for instr, di in sorted(instr_of.items()):
        per_bucket = _bucket_ids(headers[di])
        fwds = runs.get(instr, [])
        bks = bucket_of_run.get(instr, [])
        print(
            f"  delegate {di} (instr {instr}): buckets={len(per_bucket)} "
            f"kernels/bucket={[len(x) for x in per_bucket]} forwards={len(fwds)} "
            f"buckets used={bks}"
        )
        if not fwds:
            failures.append(f"delegate {di}: no kernel rows (was the run synced?)")
        for f, (ids, b) in enumerate(zip(fwds, bks)):
            if b is None or not 0 <= b < len(per_bucket):
                failures.append(f"delegate {di} forward {f}: bad bucket {b}")
                continue
            want = [] if expect_none else per_bucket[b]
            ok = ids == want
            print(
                f"    forward {f}: bucket {b} rows={ids} {'OK' if ok else 'MISMATCH want ' + str(want)}"
            )
            if not ok:
                failures.append(f"delegate {di} forward {f}: {ids} != {want}")

    insp = inspect_run(etdp, rec, print_table=False)
    unattributed = sorted(
        {
            e.delegate_debug_identifier
            for b in insp.event_blocks
            for e in b.events
            if e.is_delegated_op and not e.op_types
        }
    )
    print("unattributed delegate rows:", unattributed or "none")
    if unattributed:
        failures.append(f"unattributed rows: {unattributed}")

    if failures:
        print("FAIL")
        for f in failures:
            print("  -", f)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
