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
"""ExecuTorch devtools (ETRecord / ETDump / Inspector) support for the Spyre delegate.

AOT side (this module, host-only):

* **Delegate debug ids.** The Spyre delegate uses *string* delegate debug ids
  only (one key type per delegate, as the Inspector requires):

  - phase ids :data:`PHASE_IDS` (``init``, ``h2d``, ``alloc``, ``launch_submit``,
    ``device_sync``, ``d2h``) -- each maps to every debug handle in the
    partition;
  - kernel ids from :func:`kernel_debug_id` -- ``k{k}`` (v2) or ``b{b}/k{k}``
    (v3, bucketed) -- each maps to that kernel's edge nodes. Until fine
    kernel->node attribution lands they map to the whole partition too.

  ``preprocess`` writes each kernel's id into its header entry (``debug_id``),
  so the C++ runtime never builds names itself, and returns the map as
  ``PreprocessResult.debug_handle_map``.

* **ETRecord.** :func:`save_etrecord` writes the ETRecord produced by
  ``to_edge(..., generate_etrecord=True)`` once the program is lowered.

This module must stay importable without ``torch_spyre`` or a device.
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, Optional, Sequence, Tuple

import torch

# Delegate-level phases, in the order the runtime goes through them. ``init``
# is logged once per delegate at load time; the rest once per ``execute``.
PHASE_IDS: Tuple[str, ...] = (
    "init",
    "h2d",
    "alloc",
    "launch_submit",
    "device_sync",
    "d2h",
)


def kernel_debug_id(kernel: int, bucket: Optional[int] = None) -> str:
    """Delegate debug id of kernel ``kernel`` (in launch order).

    ``bucket`` is the v3 bucket index, or ``None`` for a v2 (static) payload.
    """
    if kernel < 0 or (bucket is not None and bucket < 0):
        raise ValueError(f"negative kernel/bucket index: k={kernel} b={bucket}")
    return f"k{kernel}" if bucket is None else f"b{bucket}/k{kernel}"


def partition_debug_handles(graph_module: torch.fx.GraphModule) -> Tuple[int, ...]:
    """Sorted, de-duplicated debug handles of every ``call_function`` node.

    ``to_edge`` stamps ``meta["debug_handle"]`` on each ``call_function`` node,
    and the partition subgraph handed to ``preprocess`` keeps those values, so
    they link back to the edge program recorded in the ETRecord. Nodes without
    a handle (e.g. a graph built outside ``to_edge``) are skipped.
    """
    handles = set()
    for node in graph_module.graph.nodes:
        if node.op != "call_function":
            continue
        h = node.meta.get("debug_handle")
        if isinstance(h, int):
            handles.add(h)
        elif isinstance(h, (list, tuple)):
            handles.update(x for x in h if isinstance(x, int))
    return tuple(sorted(handles))


def build_debug_handle_map(
    handles: Sequence[int],
    kernel_ids: Iterable[str] = (),
    kernel_handles: Optional[Dict[str, Sequence[int]]] = None,
) -> Optional[Dict[str, Tuple[int, ...]]]:
    """Build the delegate's ``debug_handle_map`` (string keys only).

    Every phase id and every id in ``kernel_ids`` gets an entry. A kernel maps
    to ``kernel_handles[kid]`` when given (fine attribution), else to all of
    ``handles`` (coarse attribution). Returns ``None`` when the partition has no
    debug handles at all -- ExecuTorch then records no delegate map, exactly as
    before this was added.
    """
    all_handles = tuple(sorted(set(handles)))
    if not all_handles:
        return None
    kernel_handles = kernel_handles or {}
    out: Dict[str, Tuple[int, ...]] = {pid: all_handles for pid in PHASE_IDS}
    for kid in kernel_ids:
        if kid in out:
            raise ValueError(f"duplicate delegate debug id {kid!r}")
        fine = tuple(sorted(set(kernel_handles.get(kid, ())) & set(all_handles)))
        out[kid] = fine or all_handles
    return out


def parse_phase_metadata(raw) -> Dict[str, object]:
    """Decode one Spyre phase-event metadata blob.

    The runtime (``runtime/SpyreTracing.h``, ``PhaseMetadata::encode``) writes a
    short ``key=value;...`` ASCII string. Integers become ``int``, and
    ``shape_key`` becomes a ``list[int]``. Unknown keys are kept as strings so a
    newer runtime does not break an older parser. Empty input decodes to ``{}``.
    """
    if raw is None:
        return {}
    if isinstance(raw, (bytes, bytearray)):
        raw = bytes(raw).decode("ascii", errors="replace")
    out: Dict[str, object] = {}
    for part in str(raw).split(";"):
        if not part or "=" not in part:
            continue
        key, val = part.split("=", 1)
        if key == "shape_key":
            out[key] = [int(x) for x in val.split(",") if x]
            continue
        try:
            out[key] = int(val)
        except ValueError:
            out[key] = val
    return out


def spyre_delegate_metadata_parser(raws) -> Dict[str, object]:
    """``delegate_metadata_parser`` for :class:`executorch.devtools.Inspector`.

    The Inspector passes one Event's metadata, one entry per run of that event,
    and shows whatever this returns. Each run's blob is decoded with
    :func:`parse_phase_metadata`. Keys that have the same value in every run are
    returned as plain values; keys that vary (e.g. ``n_cache_hit`` across warm
    and cold runs) become a list with one value per run.
    """
    decoded = [parse_phase_metadata(r) for r in (raws or [])]
    keys: list = []
    for d in decoded:
        for k in d:
            if k not in keys:
                keys.append(k)
    out: Dict[str, object] = {}
    for k in keys:
        vals = [d.get(k) for d in decoded]
        first = vals[0]
        out[k] = first if all(v == first for v in vals) else vals
    return out


def inspect_run(
    etdump_path: "str | os.PathLike",
    etrecord_path: "str | os.PathLike | None" = None,
    debug_buffer_path: "str | os.PathLike | None" = None,
    print_table: bool = True,
):
    """Open a Spyre run's ETDump (+ ETRecord) in the ExecuTorch Inspector.

    Wires in :func:`spyre_delegate_metadata_parser`, prints the tabular view
    when ``print_table`` is true, and returns the :class:`Inspector`. With an
    ETRecord, the Spyre phase and kernel rows resolve to their source nodes
    through the delegate's debug handle map.
    """
    from executorch.devtools import Inspector

    insp = Inspector(
        etdump_path=os.fspath(etdump_path),
        etrecord=os.fspath(etrecord_path) if etrecord_path else None,
        debug_buffer_path=os.fspath(debug_buffer_path) if debug_buffer_path else None,
        delegate_metadata_parser=spyre_delegate_metadata_parser,
        enable_module_hierarchy=False,
    )
    if print_table:
        insp.print_data_tabular(include_delegate_debug_data=True)
    return insp


def add_etrecord_arg(ap) -> None:
    """Add the shared ``--etrecord PATH`` option to an exporter's argparse parser."""
    ap.add_argument(
        "--etrecord",
        metavar="PATH",
        default=None,
        help="also write an ETRecord to PATH, for the ExecuTorch Inspector "
        "(pair it with an ETDump from a devtools-enabled runner)",
    )


def save_etrecord(et_program, path: "str | os.PathLike") -> None:
    """Write the ETRecord of an ``ExecutorchProgramManager`` to ``path``.

    The program must come from ``to_edge(..., generate_etrecord=True)`` followed
    by ``to_backend`` / ``to_executorch``; ExecuTorch carries the record through
    both and adds the lowered program and its delegate debug maps.
    """
    parent = os.path.dirname(os.fspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    et_program.get_etrecord().save(os.fspath(path))
