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
"""Host-only tests for the devtools AOT side (ETRecord + delegate debug map).

Covers ``executorch.backends.spyre.devtools`` and how ``preprocess`` uses it:
the delegate ``debug_handle_map`` exists, uses a single (string) key type,
covers every partition node, and every id the runtime can emit has an entry.
The last test closes the loop: a hand-built ETDump plus the exported ETRecord
go through the real ExecuTorch ``Inspector``, which must resolve the Spyre
phase / kernel ids back to the source nodes.
"""

import json
import struct

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("executorch")

from executorch.exir import to_edge  # noqa: E402
from executorch.exir.backend.backend_details import PreprocessResult  # noqa: E402

from executorch.backends.spyre import devtools  # noqa: E402
from executorch.backends.spyre.devtools import (  # noqa: E402
    PHASE_IDS,
    build_debug_handle_map,
    kernel_debug_id,
    output_debug_handles,
    output_debug_id,
    partition_debug_handles,
)
from executorch.backends.spyre import SpyrePartitioner  # noqa: E402
from executorch.backends.spyre.spyre_backend import SpyreBackend  # noqa: E402

from .test_preprocess import (  # noqa: E402
    _BUCKET_SPEC,
    MLP,
    _fake_compile_env,
    _redirect_tempdir,
)


def _edge_of(module=None, generate_etrecord=False):
    module = module or MLP().eval()
    ep = torch.export.export(module, (torch.randn(2, 64),))
    return to_edge(ep, generate_etrecord=generate_etrecord)


def _header(payload: bytes) -> dict:
    (n,) = struct.unpack("<I", payload[:4])
    return json.loads(payload[4 : 4 + n].decode("utf-8"))


# --- ids ---------------------------------------------------------------------


def test_kernel_debug_id_v2_and_v3():
    assert kernel_debug_id(0) == "k0"
    assert kernel_debug_id(3) == "k3"
    assert kernel_debug_id(1, bucket=2) == "b2/k1"


@pytest.mark.parametrize("k,b", [(-1, None), (0, -1)])
def test_kernel_debug_id_rejects_negative(k, b):
    with pytest.raises(ValueError):
        kernel_debug_id(k, b)


def test_phase_ids_are_the_documented_set():
    assert PHASE_IDS == (
        "init",
        "h2d",
        "alloc",
        "launch_submit",
        "device_sync",
        "d2h",
    )


# --- build_debug_handle_map ----------------------------------------------------


def test_map_covers_phases_and_kernels_with_string_keys_only():
    m = build_debug_handle_map([5, 3, 3, 9], ["k0", "k1"])
    assert set(m) == set(PHASE_IDS) | {"k0", "k1"}
    assert all(isinstance(k, str) for k in m)
    # Coarse attribution: every id maps to the whole (sorted, de-duplicated) partition.
    assert all(v == (3, 5, 9) for v in m.values())


def test_map_fine_attribution_overrides_coarse_and_ignores_foreign_handles():
    m = build_debug_handle_map(
        [1, 2, 3], ["k0", "k1", "k2"], {"k0": [1], "k1": [2, 3, 99], "k2": []}
    )
    assert m["k0"] == (1,)
    assert m["k1"] == (2, 3)  # 99 is not a partition handle
    assert m["k2"] == (1, 2, 3)  # empty attribution falls back to the partition
    assert m["h2d"] == (1, 2, 3)


def test_map_is_none_without_debug_handles():
    assert build_debug_handle_map([], ["k0"]) is None


def test_map_rejects_duplicate_kernel_ids():
    with pytest.raises(ValueError, match="duplicate"):
        build_debug_handle_map([1], ["k0", "k0"])
    with pytest.raises(ValueError, match="duplicate"):
        build_debug_handle_map([1], ["h2d"])  # clashes with a phase id


def test_partition_debug_handles_reads_call_function_nodes():
    edge = _edge_of()
    gm = edge.exported_program().graph_module
    expected = {
        n.meta["debug_handle"]
        for n in gm.graph.nodes
        if n.op == "call_function" and n.meta.get("debug_handle") is not None
    }
    assert expected, "to_edge should stamp debug handles"
    assert set(partition_debug_handles(gm)) == expected


def test_partition_debug_handles_skips_nodes_without_handle():
    gm = _edge_of().exported_program().graph_module
    for n in gm.graph.nodes:
        n.meta.pop("debug_handle", None)
    assert partition_debug_handles(gm) == ()


# --- preprocess -----------------------------------------------------------------


def _preprocess_env(monkeypatch, bucketed=False):
    """Like test_preprocess._preprocess_env, but over a real edge program so the
    partition has real debug handles."""
    import executorch.backends.spyre.spyre_backend as spyre_backend

    def make_inputs(edge, shape_overrides=None):
        return (
            [torch.zeros(1)],
            [{"shape": [1], "dtype": "float16", "kind": "user_input", "state_out": -1}],
            [{"shape": [1], "dtype": "float32"}],
        )

    monkeypatch.setattr(spyre_backend, "_retarget_edge_to_aten", lambda gm: 0)
    monkeypatch.setattr(spyre_backend, "_make_spyre_example_inputs", make_inputs)
    if bucketed:
        monkeypatch.setattr(
            spyre_backend, "_resolve_dynamic_dims", lambda ep, gm, arg_dims: [(0, 0)]
        )
    return SpyreBackend, _edge_of().exported_program()


def _assert_map_is_complete(result: PreprocessResult, edge_program):
    """The invariants the Inspector relies on."""
    m = result.debug_handle_map
    assert m, "preprocess must return a debug_handle_map"
    assert {type(k) for k in m} == {str}, "one key type per delegate"
    all_handles = set(partition_debug_handles(edge_program.graph_module))
    assert all_handles
    # Covers every node of the partition ...
    assert set().union(*map(set, m.values())) == all_handles
    # ... every phase id is present ...
    assert set(PHASE_IDS) <= set(m)
    # ... every delegate output has an out{j} entry ...
    header = _header(result.processed_bytes)
    out_ids = {output_debug_id(j) for j in range(header["n_outputs"])}
    assert out_ids <= set(m)
    # ... and every kernel id written in the header has an entry.
    kernels = header.get("kernels") or [
        k for b in header["buckets"] for k in b["kernels"]
    ]
    ids = [k["debug_id"] for k in kernels]
    assert ids and len(ids) == len(set(ids))
    assert set(ids) <= set(m)
    # Nothing else (a stale id would show up as an unattributed event).
    assert set(m) == set(PHASE_IDS) | set(ids) | out_ids
    return ids


def test_preprocess_static_returns_map_and_header_ids(monkeypatch, tmp_path):
    _redirect_tempdir(monkeypatch, tmp_path)
    backend, ep = _preprocess_env(monkeypatch)
    cfx, ac, kr = _fake_compile_env(launches=1)
    result = backend._preprocess_impl(ep, [], cfx, ac, kr)
    assert _assert_map_is_complete(result, ep) == ["k0"]


def test_preprocess_bucketed_uses_bucket_qualified_ids(monkeypatch, tmp_path):
    _redirect_tempdir(monkeypatch, tmp_path)
    backend, ep = _preprocess_env(monkeypatch, bucketed=True)
    cfx, ac, kr = _fake_compile_env(launches=1)
    result = backend._preprocess_impl(ep, _BUCKET_SPEC, cfx, ac, kr)
    assert _assert_map_is_complete(result, ep) == ["b0/k0", "b1/k0"]


def test_assign_kernel_debug_ids_follows_launch_order():
    from executorch.backends.spyre.spyre_backend import _assign_kernel_debug_ids

    kernels = [{"subdir": f"spyreCodeDir_{i}"} for i in range(3)]
    assert _assign_kernel_debug_ids(kernels) == ["k0", "k1", "k2"]
    assert [k["debug_id"] for k in kernels] == ["k0", "k1", "k2"]
    assert _assign_kernel_debug_ids([{}, {}], bucket=1) == ["b1/k0", "b1/k1"]


def test_preprocess_map_is_none_when_partition_has_no_handles(monkeypatch, tmp_path):
    # e.g. a graph built outside to_edge: behave exactly as before (no map).
    _redirect_tempdir(monkeypatch, tmp_path)
    backend, ep = _preprocess_env(monkeypatch)
    for n in ep.graph_module.graph.nodes:
        n.meta.pop("debug_handle", None)
    cfx, ac, kr = _fake_compile_env(launches=1)
    result = backend._preprocess_impl(ep, [], cfx, ac, kr)
    assert result.debug_handle_map is None
    assert _header(result.processed_bytes)["kernels"][0]["debug_id"] == "k0"


# --- ETRecord end to end (stubbed SDSC compile) ---------------------------------


@pytest.fixture
def stub_preprocess_with_map(monkeypatch):
    """Replace the device compile, keep the debug-map logic real."""

    def preprocess(edge_program, compile_specs):
        handles = partition_debug_handles(edge_program.graph_module)
        header = {
            "version": 2,
            "backend": "SpyreBackend",
            "n_inputs": 1,
            "n_outputs": 1,
            "kernels": [
                {
                    "subdir": "spyreCodeDir_0",
                    "debug_id": "k0",
                    "launch_layout": [{"role": "output", "index": 0}],
                }
            ],
        }
        raw = json.dumps(header).encode()
        payload = struct.pack("<I", len(raw)) + raw
        return PreprocessResult(
            processed_bytes=payload,
            debug_handle_map=build_debug_handle_map(
                handles,
                ["k0"],
                output_handles=output_debug_handles(edge_program.graph_module),
            ),
        )

    monkeypatch.setattr(SpyreBackend, "preprocess", staticmethod(preprocess))


def _lower(generate_etrecord=True):
    edge = _edge_of(generate_etrecord=generate_etrecord)
    return edge.to_backend(SpyrePartitioner()).to_executorch()


def test_etrecord_roundtrip_carries_delegate_map(
    tmp_path, stub_preprocess_with_map, monkeypatch
):
    monkeypatch.setenv("EXECUTORCH_SPYRE_PARTITION_MODE", "allowlist")
    from executorch.devtools import parse_etrecord

    et = _lower()
    path = tmp_path / "sub" / "model.etrecord"
    devtools.save_etrecord(et, path)  # also creates the parent directory
    rec = parse_etrecord(str(path))
    assert rec.edge_dialect_program is not None
    # The lowered program records the delegate's string-keyed map.
    plan = et.executorch_program.execution_plan[0]
    assert [d.id for d in plan.delegates] == ["SpyreBackend"]
    (entry,) = et.delegate_map["forward"].values()
    assert entry["name"] == "SpyreBackend"
    assert set(entry["delegate_map"]) == set(PHASE_IDS) | {"k0", "out0"}


def test_get_etrecord_requires_generate_etrecord(stub_preprocess_with_map, monkeypatch):
    monkeypatch.setenv("EXECUTORCH_SPYRE_PARTITION_MODE", "allowlist")
    et = _lower(generate_etrecord=False)
    with pytest.raises(RuntimeError, match="ETRecord was not generated"):
        devtools.save_etrecord(et, "/unused")


# --- Inspector resolves the delegate ids (synthetic ETDump) ------------------------


def _synthetic_etdump(instruction_id: int, ids, start=1000, step=10, metadata=None):
    """An ETDump with one run holding a profile event per delegate debug id.

    ``metadata`` optionally maps a debug id to its raw metadata bytes."""
    from executorch.devtools.etdump import schema_flatcc as sc
    from executorch.devtools.etdump.serialize import serialize_to_etdump_flatcc

    events = []
    t = start
    for did in ids:
        events.append(
            sc.Event(
                profile_event=sc.ProfileEvent(
                    name="",
                    chain_index=0,
                    instruction_id=instruction_id,
                    # flatc wants scalars, not JSON null: -1 / b"" mean
                    # "unset", as the runtime writes them.
                    delegate_debug_id_int=-1,
                    delegate_debug_id_str=did,
                    delegate_debug_metadata=(metadata or {}).get(did, b""),
                    start_time=t,
                    end_time=t + step,
                ),
                allocation_event=None,
                debug_event=None,
            )
        )
        t += step
    run = sc.RunData(
        name="forward",
        bundled_input_index=-1,
        allocators=[],
        events=events,
    )
    blob = serialize_to_etdump_flatcc(sc.ETDumpFlatCC(version=0, run_data=[run]))
    # The C++ ETDumpGen (and so the Inspector's reader) uses size-prefixed
    # flatbuffers; the Python serializer does not add the prefix. A size prefix
    # is the little-endian u32 length of the buffer that follows.
    return struct.pack("<I", len(blob)) + blob


def test_inspector_resolves_phase_and_kernel_ids_to_source_nodes(
    tmp_path, stub_preprocess_with_map, monkeypatch
):
    monkeypatch.setenv("EXECUTORCH_SPYRE_PARTITION_MODE", "allowlist")
    from executorch.devtools import Inspector

    et = _lower()
    etrecord_path = tmp_path / "m.etrecord"
    devtools.save_etrecord(et, etrecord_path)

    (instr_id,) = et.delegate_map["forward"]
    etdump_path = tmp_path / "m.etdump"
    etdump_path.write_bytes(_synthetic_etdump(instr_id, ["h2d", "k0", "d2h"]))

    insp = Inspector(
        etdump_path=str(etdump_path),
        etrecord=str(etrecord_path),
        enable_module_hierarchy=False,
    )
    (block,) = insp.event_blocks
    by_id = {e.delegate_debug_identifier: e for e in block.events}
    assert set(by_id) == {"h2d", "k0", "d2h"}
    for did, ev in by_id.items():
        assert ev.is_delegated_op
        assert ev.delegate_backend_name == "SpyreBackend", did
        # Linked back to the source nodes: ops were resolved from the ETRecord.
        assert ev.op_types, f"{did} did not resolve to any source node"
        # Coarse map: every id covers the whole partition (MLP: 2x linear + relu).
        assert {"aten.addmm.default", "aten.relu.default"} <= set(ev.op_types), did


# --- M3: phase metadata + Inspector helper --------------------------------------


def test_parse_phase_metadata_decodes_runtime_encoding():
    raw = b"bucket=2;shape_key=128,4;n_h2d=1;n_cache_hit=4"
    assert devtools.parse_phase_metadata(raw) == {
        "bucket": 2,
        "shape_key": [128, 4],
        "n_h2d": 1,
        "n_cache_hit": 4,
    }
    assert devtools.parse_phase_metadata("bucket=0;n_kernels=3") == {
        "bucket": 0,
        "n_kernels": 3,
    }


@pytest.mark.parametrize("raw", [None, b"", "", b";;", b"garbage"])
def test_parse_phase_metadata_tolerates_empty_or_odd_input(raw):
    assert devtools.parse_phase_metadata(raw) == {}


def test_parse_phase_metadata_keeps_unknown_keys_as_text():
    assert devtools.parse_phase_metadata(b"future=abc;n_h2d=2") == {
        "future": "abc",
        "n_h2d": 2,
    }


def test_delegate_metadata_parser_merges_runs():
    # First run uploads the weights, the second hits the cache.
    out = devtools.spyre_delegate_metadata_parser(
        [b"bucket=0;n_h2d=5;n_cache_hit=0", b"bucket=0;n_h2d=1;n_cache_hit=4"]
    )
    assert out == {"bucket": 0, "n_h2d": [5, 1], "n_cache_hit": [0, 4]}
    assert devtools.spyre_delegate_metadata_parser([]) == {}


def test_phase_ids_match_the_runtime_header():
    # Mirror of SpyreTracingTest.PhaseIdsMatchTheAotMap: the C++ constants must
    # equal PHASE_IDS, or runtime events would have no map entry.
    from pathlib import Path
    import re

    hdr = (Path(devtools.__file__).parent / "runtime" / "SpyreTracing.h").read_text()
    found = re.findall(r'kPhase\w+ = "([a-z_0-9]+)";', hdr)
    assert tuple(found) == PHASE_IDS


def test_inspect_run_decodes_spyre_metadata(
    tmp_path, stub_preprocess_with_map, monkeypatch
):
    monkeypatch.setenv("EXECUTORCH_SPYRE_PARTITION_MODE", "allowlist")
    et = _lower()
    rec = tmp_path / "m.etrecord"
    devtools.save_etrecord(et, rec)
    (instr_id,) = et.delegate_map["forward"]
    etdp = tmp_path / "m.etdp"
    etdp.write_bytes(
        _synthetic_etdump(
            instr_id,
            ["h2d", "alloc", "launch_submit", "device_sync", "d2h", "k0"],
            metadata={
                "h2d": b"bucket=0;n_h2d=5;n_cache_hit=0",
                "launch_submit": b"bucket=0;n_kernels=1",
            },
        )
    )
    insp = devtools.inspect_run(etdp, rec, print_table=False)
    (block,) = insp.event_blocks
    by_id = {e.delegate_debug_identifier: e for e in block.events}
    assert set(by_id) == {"h2d", "alloc", "launch_submit", "device_sync", "d2h", "k0"}
    assert by_id["h2d"].delegate_debug_metadatas == {
        "bucket": 0,
        "n_h2d": 5,
        "n_cache_hit": 0,
    }
    assert by_id["launch_submit"].delegate_debug_metadatas == {
        "bucket": 0,
        "n_kernels": 1,
    }
    for ev in by_id.values():
        assert ev.delegate_backend_name == "SpyreBackend"
        assert {"aten.addmm.default", "aten.relu.default"} <= set(ev.op_types)


# --- M4a: delegate outputs + numeric gap ------------------------------------------


def test_output_debug_id():
    assert output_debug_id(0) == "out0"
    assert output_debug_id(3) == "out3"
    with pytest.raises(ValueError):
        output_debug_id(-1)


def test_map_output_ids_point_at_their_producing_node():
    m = build_debug_handle_map([4, 2, 7], ["k0"], output_handles=[(7,), None, (99,)])
    assert m["out0"] == (7,)  # its producing node
    assert m["out1"] == (2, 4, 7)  # no producer: the whole partition
    assert m["out2"] == (2, 4, 7)  # producer outside the partition: ditto
    assert "out3" not in m


def test_output_debug_handles_follows_output_order():
    class TwoOut(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Linear(8, 8)
            self.b = torch.nn.Linear(8, 8)

        def forward(self, x):
            h = torch.relu(self.a(x))
            return self.b(h), h, x

    gm = (
        to_edge(torch.export.export(TwoOut(), (torch.randn(2, 8),)))
        .exported_program()
        .graph_module
    )
    nodes = {n.name: n for n in gm.graph.nodes}
    oh = output_debug_handles(gm)
    assert len(oh) == 3
    out_args = gm.graph.output_node().args[0]
    assert oh[0] == (nodes[out_args[0].name].meta["debug_handle"],)
    assert oh[1] == (nodes[out_args[1].name].meta["debug_handle"],)
    assert oh[2] is None  # an input returned as is has no producing op


def test_output_ids_match_the_runtime_header():
    # Mirror of SpyreTracingTest.OutputIdsMatchTheAotMap.
    from pathlib import Path

    hdr = (Path(devtools.__file__).parent / "runtime" / "SpyreTracing.h").read_text()
    assert 'return "out" + std::to_string(index);' in hdr


def test_save_etrecord_records_representative_inputs(
    tmp_path, stub_preprocess_with_map, monkeypatch
):
    monkeypatch.setenv("EXECUTORCH_SPYRE_PARTITION_MODE", "allowlist")
    from executorch.devtools import parse_etrecord

    x = torch.randn(2, 64)
    et = _lower()
    devtools.save_etrecord(et, tmp_path / "r.etrecord", (x,))
    rec = parse_etrecord(str(tmp_path / "r.etrecord"))
    (inp,) = rec._representative_inputs
    assert torch.equal(inp[0], x)


def _gap_fixture(tmp_path, offset=0.01):
    """Lower the MLP (stubbed compile), save an ETRecord with its inputs, and
    write an ETDump + debug buffer shaped like a devtools run at
    --debug_level outputs: Spyre phase rows plus out0 holding the device
    output (here: the CPU output + ``offset``)."""
    from executorch.devtools.etdump import schema_flatcc as sc
    from executorch.devtools.etdump.serialize import serialize_to_etdump_flatcc

    torch.manual_seed(0)
    mod = MLP().eval()
    x = torch.randn(2, 64)
    edge = to_edge(torch.export.export(mod, (x,)), generate_etrecord=True)
    et = edge.to_backend(SpyrePartitioner()).to_executorch()
    rec = tmp_path / "m.etrecord"
    devtools.save_etrecord(et, rec, (x,))
    (iid,) = et.delegate_map["forward"]

    y = (mod(x).detach() + offset).contiguous()
    buf = tmp_path / "m.etdp.debug.bin"
    buf.write_bytes(y.numpy().tobytes())

    def prof(did, t):
        return sc.Event(
            profile_event=sc.ProfileEvent(
                name="",
                chain_index=0,
                instruction_id=iid,
                delegate_debug_id_int=-1,
                delegate_debug_id_str=did,
                delegate_debug_metadata=b"",
                start_time=t,
                end_time=t + 5,
            ),
            allocation_event=None,
            debug_event=None,
        )

    out0 = sc.Event(
        profile_event=None,
        allocation_event=None,
        debug_event=sc.DebugEvent(
            name="",
            chain_index=0,
            instruction_id=iid,
            delegate_debug_id_int=-1,
            delegate_debug_id_str="out0",
            debug_entry=sc.Value(
                val=sc.ValueType.TENSOR.value,
                tensor=sc.Tensor(
                    scalar_type=sc.ScalarType.FLOAT,
                    sizes=list(y.shape),
                    strides=[y.shape[1], 1],
                    offset=0,
                ),
                tensor_list=None,
                int_value=None,
                float_value=None,
                double_value=None,
                bool_value=None,
                output=None,
            ),
        ),
    )
    events = [prof(p, 10 * i) for i, p in enumerate(PHASE_IDS[1:])] + [out0]
    events.append(
        sc.Event(
            profile_event=sc.ProfileEvent(
                name="DELEGATE_CALL",
                chain_index=0,
                instruction_id=iid,
                delegate_debug_id_int=-1,
                delegate_debug_id_str="",
                delegate_debug_metadata=b"",
                start_time=0,
                end_time=100,
            ),
            allocation_event=None,
            debug_event=None,
        )
    )
    run = sc.RunData(
        name="Execute", bundled_input_index=-1, allocators=[], events=events
    )
    blob = serialize_to_etdump_flatcc(sc.ETDumpFlatCC(version=0, run_data=[run]))
    etdp = tmp_path / "m.etdp"
    etdp.write_bytes(struct.pack("<I", len(blob)) + blob)
    return etdp, rec, buf, y


def test_numeric_gap_compares_delegate_output_with_reference(
    tmp_path, stub_preprocess_with_map, monkeypatch
):
    monkeypatch.setenv("EXECUTORCH_SPYRE_PARTITION_MODE", "allowlist")
    etdp, rec, buf, y = _gap_fixture(tmp_path, offset=0.01)
    df = devtools.numeric_gap(etdp, rec, buf, "L1")
    assert len(df) == 1
    row = df.iloc[0]
    assert list(row["runtime_ops"]) == ["out0"]
    # out0 is attributed to the node that produces it (the last linear), so
    # it is compared with that node's AOT value, not the whole partition.
    assert list(row["aot_ops"]) == ["linear_1"]
    assert row["gap"][0] == pytest.approx(0.01 * y.numel(), rel=1e-3)


def test_max_abs_error_matches_the_injected_offset(
    tmp_path, stub_preprocess_with_map, monkeypatch
):
    monkeypatch.setenv("EXECUTORCH_SPYRE_PARTITION_MODE", "allowlist")
    etdp, rec, buf, _ = _gap_fixture(tmp_path, offset=0.0625)
    (gap,) = devtools.max_abs_error(etdp, rec, buf)["gap"].iloc[0]
    assert gap == pytest.approx(0.0625, abs=1e-6)


def test_numeric_gap_needs_a_debug_buffer(
    tmp_path, stub_preprocess_with_map, monkeypatch
):
    monkeypatch.setenv("EXECUTORCH_SPYRE_PARTITION_MODE", "allowlist")
    etdp, rec, _, _ = _gap_fixture(tmp_path)
    with pytest.raises(FileNotFoundError, match="--debug_level outputs"):
        devtools.numeric_gap(etdp, rec, tmp_path / "missing.bin")


def test_shape_safe_comparator_marks_fragments_nan():
    import math

    l1 = devtools._shape_safe(devtools._builtin_comparator("L1"))
    a = torch.ones(1, 16, 64)
    # Same element count, different shape (dropped leading 1): compared.
    assert l1.element_compare(a, torch.zeros(16, 64)) == pytest.approx(16 * 64)
    # Different element count: a fragment of a decomposed op, no AOT match.
    assert math.isnan(l1.element_compare(torch.ones(1, 16, 256), torch.zeros(16, 64)))
    with pytest.raises(ValueError, match="unsupported distance"):
        devtools._builtin_comparator("cosine")


# --- #12: kernel-event checker (scripts/devtools/check_kernel_events.py) ----------


def _load_checker():
    import importlib.util
    from pathlib import Path

    path = (
        Path(devtools.__file__).resolve().parents[3]
        / "scripts"
        / "devtools"
        / "check_kernel_events.py"
    )
    spec = importlib.util.spec_from_file_location("check_kernel_events", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def stub_bucketed_two_kernel(monkeypatch):
    """A v3 payload with two buckets of two kernels each, real debug map."""

    def preprocess(edge_program, compile_specs):
        gm = edge_program.graph_module
        ids = [kernel_debug_id(k, b) for b in range(2) for k in range(2)]
        header = {
            "version": 3,
            "backend": "SpyreBackend",
            "n_inputs": 1,
            "n_outputs": 1,
            "dynamic_input_dims": [[0, 0]],
            "buckets": [
                {
                    "shape_key": [key],
                    "subdir_prefix": f"bucket{b}",
                    "kernels": [
                        {
                            "subdir": f"spyreCodeDir_{k}",
                            "debug_id": kernel_debug_id(k, b),
                            "launch_layout": [{"role": "output", "index": 0}],
                        }
                        for k in range(2)
                    ],
                }
                for b, key in enumerate((1, 4))
            ],
        }
        raw = json.dumps(header).encode()
        return PreprocessResult(
            processed_bytes=struct.pack("<I", len(raw)) + raw,
            debug_handle_map=build_debug_handle_map(
                partition_debug_handles(gm),
                ids,
                output_handles=output_debug_handles(gm),
            ),
        )

    monkeypatch.setattr(SpyreBackend, "preprocess", staticmethod(preprocess))


def _write_run(tmp_path, instr_id, forwards):
    """ETDump with one Execute block; ``forwards`` = [(bucket, [kernel ids])]."""
    from executorch.devtools.etdump import schema_flatcc as sc
    from executorch.devtools.etdump.serialize import serialize_to_etdump_flatcc

    def prof(did, t, md=b""):
        return sc.Event(
            profile_event=sc.ProfileEvent(
                name="",
                chain_index=0,
                instruction_id=instr_id,
                delegate_debug_id_int=-1,
                delegate_debug_id_str=did,
                delegate_debug_metadata=md,
                start_time=t,
                end_time=t + 1,
            ),
            allocation_event=None,
            debug_event=None,
        )

    events, t = [], 0
    for bucket, kernels in forwards:
        events.append(prof("h2d", t, f"bucket={bucket};n_h2d=1".encode()))
        events.append(prof("alloc", t + 1))
        events += [prof(k, t + 2 + i) for i, k in enumerate(kernels)]
        events.append(
            prof("launch_submit", t + 9, f"bucket={bucket};n_kernels=2".encode())
        )
        events += [prof("device_sync", t + 10), prof("d2h", t + 11)]
        t += 20
    run = sc.RunData(
        name="Execute", bundled_input_index=-1, allocators=[], events=events
    )
    blob = serialize_to_etdump_flatcc(sc.ETDumpFlatCC(version=0, run_data=[run]))
    p = tmp_path / "run.etdp"
    p.write_bytes(struct.pack("<I", len(blob)) + blob)
    return p


def _lowered_bucketed(tmp_path):
    et = _lower()
    pte = tmp_path / "m.pte"
    pte.write_bytes(et.buffer)
    rec = tmp_path / "m.etrecord"
    devtools.save_etrecord(et, rec)
    (instr,) = et.delegate_map["forward"]
    return pte, rec, instr


def test_checker_passes_for_ordered_bucketed_kernels(
    tmp_path, stub_bucketed_two_kernel, monkeypatch, capsys
):
    monkeypatch.setenv("EXECUTORCH_SPYRE_PARTITION_MODE", "allowlist")
    pte, rec, instr = _lowered_bucketed(tmp_path)
    etdp = _write_run(
        tmp_path, instr, [(0, ["b0/k0", "b0/k1"]), (1, ["b1/k0", "b1/k1"])]
    )
    rc = _load_checker().main(["x", str(pte), str(etdp), str(rec)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "buckets used=[0, 1]" in out and "PASS" in out


@pytest.mark.parametrize(
    "forwards",
    [
        [(0, ["b0/k1", "b0/k0"])],  # wrong order
        [(1, ["b0/k0", "b0/k1"])],  # ids of a different bucket
        [(0, ["b0/k0"])],  # a kernel missing
    ],
)
def test_checker_flags_wrong_kernel_rows(
    tmp_path, stub_bucketed_two_kernel, monkeypatch, capsys, forwards
):
    monkeypatch.setenv("EXECUTORCH_SPYRE_PARTITION_MODE", "allowlist")
    pte, rec, instr = _lowered_bucketed(tmp_path)
    etdp = _write_run(tmp_path, instr, forwards)
    rc = _load_checker().main(["x", str(pte), str(etdp), str(rec)])
    assert rc == 1
    assert "FAIL" in capsys.readouterr().out


def test_checker_no_kernel_rows_mode(
    tmp_path, stub_bucketed_two_kernel, monkeypatch, capsys
):
    monkeypatch.setenv("EXECUTORCH_SPYRE_PARTITION_MODE", "allowlist")
    pte, rec, instr = _lowered_bucketed(tmp_path)
    chk = _load_checker()
    # A default run logs phases but no kernel rows: PASS with --no-kernel-rows ...
    etdp = _write_run(tmp_path, instr, [(0, []), (1, [])])
    assert chk.main(["x", "--no-kernel-rows", str(pte), str(etdp), str(rec)]) == 0
    # ... and FAIL if kernel rows show up anyway.
    etdp = _write_run(tmp_path, instr, [(0, ["b0/k0", "b0/k1"])])
    assert chk.main(["x", "--no-kernel-rows", str(pte), str(etdp), str(rec)]) == 1
    capsys.readouterr()


# --- #13: examples/mlp/inspect_mlp.py ---------------------------------------------


def _load_inspect_mlp():
    import importlib.util
    from pathlib import Path

    path = (
        Path(devtools.__file__).resolve().parents[3]
        / "examples"
        / "mlp"
        / "inspect_mlp.py"
    )
    spec = importlib.util.spec_from_file_location("inspect_mlp", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_inspect_mlp_reports_phases_and_gap(
    tmp_path, stub_preprocess_with_map, monkeypatch, capsys
):
    monkeypatch.setenv("EXECUTORCH_SPYRE_PARTITION_MODE", "allowlist")
    etdp, rec, buf, _ = _gap_fixture(tmp_path, offset=0.0625)
    # the example's file names
    etdp.rename(tmp_path / "mlp.etdp")
    rec.rename(tmp_path / "mlp.etrecord")
    buf.rename(tmp_path / "mlp.etdp.debug.bin")
    rc = _load_inspect_mlp().main(["inspect_mlp.py", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert (
        "Spyre phase rows: ['h2d', 'alloc', 'launch_submit', 'device_sync', 'd2h']"
        in out
    )
    assert "['out0'] <- ['linear_1']: 0.062500" in out
    assert out.rstrip().endswith("OK")


def test_inspect_mlp_fails_without_phase_rows(
    tmp_path, stub_preprocess_with_map, monkeypatch, capsys
):
    monkeypatch.setenv("EXECUTORCH_SPYRE_PARTITION_MODE", "allowlist")
    et = _lower()
    devtools.save_etrecord(et, tmp_path / "mlp.etrecord")
    (instr,) = et.delegate_map["forward"]
    # an ETDump from a run without the in-delegate events (only k0)
    (tmp_path / "mlp.etdp").write_bytes(_synthetic_etdump(instr, ["k0"]))
    rc = _load_inspect_mlp().main(["inspect_mlp.py", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "MISSING phase rows" in out
