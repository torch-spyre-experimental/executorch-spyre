# Copyright 2026 The Torch-Spyre / ExecuTorch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Open a devtools run of the MLP example in the ExecuTorch Inspector.

Reads ``mlp.etdp`` (ETDump), ``mlp.etrecord`` and, if present,
``mlp.etdp.debug.bin`` (debug buffer) from the artifacts directory written by
``devtools_demo.sh``, then prints:

* the Inspector table, including the Spyre delegate's phase rows
  (``h2d``, ``alloc``, ``launch_submit``, ``device_sync``, ``d2h``), each
  linked to the source ops it covers;
* the per-output numeric gap against the CPU reference recorded in the
  ETRecord, when the run used ``--debug_level outputs``.

Exits non-zero if a Spyre phase row is missing, so the example doubles as a
smoke test. Usage::

    python examples/mlp/inspect_mlp.py <artifacts-dir>
"""

import os
import sys

from executorch.backends.spyre.devtools import PHASE_IDS, inspect_run, max_abs_error

# init is reserved in the AOT map but not emitted (see docs/devtools.md).
EXECUTE_PHASES = [p for p in PHASE_IDS if p != "init"]


def main(argv) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    d = argv[1]
    etdp = os.path.join(d, "mlp.etdp")
    rec = os.path.join(d, "mlp.etrecord")
    buf = etdp + ".debug.bin"
    have_buf = os.path.exists(buf)

    insp = inspect_run(etdp, rec, buf if have_buf else None, print_table=True)

    seen = {
        e.delegate_debug_identifier
        for b in insp.event_blocks
        for e in b.events
        if e.is_delegated_op and e.delegate_backend_name == "SpyreBackend"
    }
    missing = [p for p in EXECUTE_PHASES if p not in seen]
    print()
    print("Spyre phase rows:", [p for p in EXECUTE_PHASES if p in seen])
    if missing:
        print("MISSING phase rows:", missing)
        print("Was the runner built with SPYRE_DEVTOOLS=1 and run with --etdump_path?")
        return 1

    if have_buf:
        print()
        print("Numeric gap (max abs error vs the CPU reference in the ETRecord):")
        for _, row in max_abs_error(etdp, rec, buf).iterrows():
            gap = row["gap"][0] if isinstance(row["gap"], (list, tuple)) else row["gap"]
            print(f"  {list(row['runtime_ops'])} <- {list(row['aot_ops'])}: {gap:.6f}")
    else:
        print("(no debug buffer: rerun with --debug_level outputs for the numeric gap)")
    print()
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
