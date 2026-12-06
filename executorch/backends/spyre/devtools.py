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

  - output ids from :func:`output_debug_id` -- ``out{j}`` for delegate output
    ``j`` -- each maps to the debug handle of the node that produces that
    output (:func:`output_debug_handles`), or to the whole partition when the
    output has no producing node. The runtime logs the delegate's outputs
    under these ids at ``--debug_level outputs``, so the Inspector compares
    each with that node's AOT value (:func:`numeric_gap`).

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


def output_debug_id(index: int) -> str:
    """Delegate debug id under which the runtime logs delegate output ``index``.

    Must match ``output_debug_id()`` in ``runtime/SpyreTracing.h``.
    """
    if index < 0:
        raise ValueError(f"negative output index: {index}")
    return f"out{index}"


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


def output_debug_handles(
    graph_module: torch.fx.GraphModule,
) -> list:
    """Per delegate output, the debug handle(s) of the node that produces it.

    One entry per argument of the partition's output node, in output order
    (the order the delegate returns them). An entry is ``None`` when the output
    is not produced by a ``call_function`` with a debug handle (e.g. an input
    returned as is); such an output is attributed to the whole partition.
    """
    out_node = next(
        (n for n in graph_module.graph.nodes if getattr(n, "op", None) == "output"),
        None,
    )
    if out_node is None:  # not a real FX graph (e.g. a test stub): no outputs
        return []
    args = out_node.args[0]
    if not isinstance(args, (list, tuple)):
        args = (args,)
    result = []
    for a in args:
        h = getattr(a, "meta", {}).get("debug_handle") if a is not None else None
        if getattr(a, "op", None) == "call_function" and isinstance(h, int):
            result.append((h,))
        elif getattr(a, "op", None) == "call_function" and isinstance(h, (list, tuple)):
            result.append(tuple(x for x in h if isinstance(x, int)) or None)
        else:
            result.append(None)
    return result


def build_debug_handle_map(
    handles: Sequence[int],
    kernel_ids: Iterable[str] = (),
    kernel_handles: Optional[Dict[str, Sequence[int]]] = None,
    output_handles: Sequence[Optional[Sequence[int]]] = (),
) -> Optional[Dict[str, Tuple[int, ...]]]:
    """Build the delegate's ``debug_handle_map`` (string keys only).

    Every phase id, every id in ``kernel_ids`` and ``out0`` .. ``out{n-1}`` for
    the ``n = len(output_handles)`` delegate outputs get an entry. A kernel maps
    to ``kernel_handles[kid]`` when given (fine attribution), else to all of
    ``handles`` (coarse attribution). Output ``j`` maps to
    ``output_handles[j]`` (its producing node, see
    :func:`output_debug_handles`), or to the whole partition when that is
    ``None`` or outside the partition.
    Returns ``None`` when the partition has no debug handles at all --
    ExecuTorch then records no delegate map, exactly as before this was added.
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
    for j, oh in enumerate(output_handles):
        oid = output_debug_id(j)
        if oid in out:
            raise ValueError(f"duplicate delegate debug id {oid!r}")
        fine = tuple(sorted(set(oh or ()) & set(all_handles)))
        out[oid] = fine or all_handles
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
        import sys

        # Pass the current stdout explicitly: ExecuTorch's default binds the
        # sys.stdout of import time, which is stale once stdout is redirected.
        insp.print_data_tabular(file=sys.stdout, include_delegate_debug_data=True)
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


def save_etrecord(
    et_program, path: "str | os.PathLike", inputs: Optional[Sequence] = None
) -> None:
    """Write the ETRecord of an ``ExecutorchProgramManager`` to ``path``.

    The program must come from ``to_edge(..., generate_etrecord=True)`` followed
    by ``to_backend`` / ``to_executorch``; ExecuTorch carries the record through
    both and adds the lowered program and its delegate debug maps.

    ``inputs`` are the forward inputs the run will use (the exporter's example
    inputs). They are recorded as the ETRecord's representative inputs, which
    ``Inspector.calculate_numeric_gap`` replays on the CPU to get the reference
    it compares the device outputs with. Without them the gap cannot be
    computed. The comparison is only meaningful when the runner feeds exactly
    these inputs: a single-case run of a static export. A bucketed export's
    manifest cases use other shapes, so their gaps are not comparable.
    """
    parent = os.path.dirname(os.fspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    rec = et_program.get_etrecord()
    if inputs is not None:
        rec.update_representative_inputs([tuple(inputs)])
    rec.save(os.fspath(path))


def _gap_inspector(etdump_path, etrecord_path, debug_buffer_path):
    """An Inspector prepared for ``calculate_numeric_gap`` on a Spyre run.

    ExecuTorch v1.5.1 picks, per group of debug handles, the event with the
    largest instruction id as the runtime value. The Spyre phase and kernel
    rows share the delegate's instruction id and handles but carry no data, so
    one of them can win and the gap fails with ``IndexError``. Keep only the
    events that carry logged values (the delegate's ``out{j}`` and CPU ops'
    outputs); the profiling rows are irrelevant to the numeric comparison.
    """
    if not os.path.exists(os.fspath(debug_buffer_path)):
        raise FileNotFoundError(
            f"{debug_buffer_path}: no debug buffer. Run the runner with "
            "--etdump_path ... --debug_level outputs"
        )
    insp = inspect_run(etdump_path, etrecord_path, debug_buffer_path, print_table=False)
    for block in insp.event_blocks:
        block.events = [e for e in block.events if e.debug_data]
        # Each out{j} event holds exactly one of the delegate's outputs. The
        # Inspector otherwise takes the delegate's full output count from the
        # program and indexes past the single logged value.
        for e in block.events:
            if (e.delegate_debug_identifier or "").startswith("out"):
                e.num_outputs = 1
    if not any(block.events for block in insp.event_blocks):
        raise ValueError(
            f"{etdump_path}: no logged outputs. Run the runner with "
            "--debug_level outputs (a devtools build, see docs/devtools.md)"
        )
    return insp


def _shape_safe(comparator_cls_or_obj):
    """Wrap an ExecuTorch numerical comparator so a shape mismatch gives NaN.

    A delegate output can be a fragment of one source op: when ``to_edge``
    decomposes an op (e.g. ``linear`` into ``permute`` / ``view`` / ``mm``)
    and only part of it is delegated, the delegate's output carries the op's
    debug handle but holds an intermediate shape, and the op's real result is
    computed later on the CPU. There is no AOT value to compare it with, so
    the row reports ``nan`` instead of failing the whole comparison. Equal
    element counts with different shapes (e.g. a dropped leading 1) are
    compared after a reshape.
    """
    from executorch.devtools.inspector._inspector_utils import (
        convert_to_float_tensor,
    )
    from executorch.devtools.inspector.numerical_comparator.numerical_comparator_base import (
        NumericalComparatorBase,
    )

    base = comparator_cls_or_obj

    class _ShapeSafe(NumericalComparatorBase):
        def element_compare(self, a, b) -> float:
            ta, tb = convert_to_float_tensor(a), convert_to_float_tensor(b)
            if ta.numel() != tb.numel():
                return float("nan")
            return base.element_compare(ta, tb.reshape(ta.shape))

    return _ShapeSafe()


def _builtin_comparator(distance: str):
    from executorch.devtools.inspector.numerical_comparator.l1_numerical_comparator import (
        L1Comparator,
    )
    from executorch.devtools.inspector.numerical_comparator.mse_numerical_comparator import (
        MSEComparator,
    )
    from executorch.devtools.inspector.numerical_comparator.snr_numerical_comparator import (
        SNRComparator,
    )

    table = {"L1": L1Comparator, "MSE": MSEComparator, "SNR": SNRComparator}
    key = distance.strip().upper()
    if key not in table:
        raise ValueError(f"unsupported distance {distance!r}; use L1, MSE or SNR")
    return table[key]()


def numeric_gap(
    etdump_path: "str | os.PathLike",
    etrecord_path: "str | os.PathLike",
    debug_buffer_path: "str | os.PathLike",
    distance: str = "L1",
):
    """Device-vs-reference numeric gap of a Spyre run, as a DataFrame.

    Needs a run with ``--debug_level outputs`` (or ``intermediates``), its debug
    buffer, and an ETRecord saved with ``inputs`` (see :func:`save_etrecord`).
    ``distance`` is one of ExecuTorch's ``"L1"``, ``"MSE"``, ``"SNR"``. Each row
    pairs a delegate output (``out{j}``) or a CPU-fallback op's output with the
    AOT value of the source op that produces it. A ``nan`` gap marks a delegate
    output that is only part of a decomposed source op (see
    :func:`_shape_safe`); it has no AOT counterpart.
    """
    insp = _gap_inspector(etdump_path, etrecord_path, debug_buffer_path)
    return insp.calculate_numeric_gap(_shape_safe(_builtin_comparator(distance)))


def max_abs_error(
    etdump_path: "str | os.PathLike",
    etrecord_path: "str | os.PathLike",
    debug_buffer_path: "str | os.PathLike",
):
    """Per-row max absolute error (the runners' ``max_abs_err``) of a run.

    Same rows as :func:`numeric_gap`, with a max-abs comparator, so each number
    can be compared directly with the runner's own MATCH line.
    """

    class _MaxAbs:
        @staticmethod
        def element_compare(a, b) -> float:
            return (a - b).abs().max().item()

    insp = _gap_inspector(etdump_path, etrecord_path, debug_buffer_path)
    return insp.calculate_numeric_gap(_shape_safe(_MaxAbs()))
