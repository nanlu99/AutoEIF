"""Wire-only density-table replay controls; not new scientific acceptance cases."""
import copy
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction as F

import pytest
from test_raw_integral_semantics import _conditional_spec, finite_setup

from autoeif import ir, pipeline
from autoeif.density_binding import RV_MARGINAL
from autoeif.ir import (
    Add,
    CondExp,
    Const,
    Exp,
    Expectation,
    Indicator,
    Mul,
    Obs,
    Pow,
    RawBound,
    RawDensity,
    RawIntegral,
    ScalarParam,
    Select,
    Step,
    StrictStep,
    candidate_hash,
    raw_from_json,
    raw_to_json,
    serialize,
)
from autoeif.numeric import eval_ir
from autoeif.symbols import reset_registry


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


@pytest.fixture(autouse=True)
def clean_registry():
    reset_registry()
    yield
    reset_registry()


@pytest.fixture
def raw_case():
    _, _, law, context = finite_setup()
    source = context.densities[0][1]
    marginal = replace(source, name="f_X", coordinates=("X",), modality=("discrete",),
                       integrated_out=("Y",), role=RV_MARGINAL,
                       definition_srepr="Integral(f(X,Y), (Y,-oo,oo))",
                       definition_str="Integral(f(X, Y), (Y, -oo, oo))")
    density = RawDensity(source, source, (Obs("X"), RawBound("iy", "Y")))
    numerator = RawIntegral("iy", "Y", "counting", Mul((RawBound("iy", "Y"), density)))
    denominator = RawDensity(marginal, source, (Obs("X"),))
    return Mul((numerator, Pow(denominator, -1))), law


def _walk(data):
    yield data
    for field in ("args", "body", "base", "target", "arg"):
        if field in data:
            for child in data[field] if field == "args" else [data[field]]:
                yield from _walk(child)


def test_v1_is_the_default_encoding_and_auto_keeps_small_cases_v1(raw_case):
    node, _ = raw_case
    expected = _json({"version": 1, "node": ir._raw_data(node), "sha256": candidate_hash(node)})
    assert raw_to_json(node) == raw_to_json(node, version=1) == expected
    assert raw_to_json(node, version="auto") == expected
    constant_sha = hashlib.sha256(b"(const 3/2)").hexdigest()
    assert raw_to_json(Const(F(3, 2))) == (
        '{"node":{"op":"const","value":"3/2"},"sha256":"' + constant_sha + '","version":1}')


def test_v2_full_record_table_roundtrip_preserves_canonical_hash_and_values(raw_case):
    node, law = raw_case
    baseline = serialize(node)
    record = json.loads(raw_to_json(node, version=2))
    assert set(record) == {"version", "node", "density_bindings", "sha256"}
    assert len(record["density_bindings"]) == 2
    assert {row["role"] for row in record["density_bindings"]} == {
        "joint_density", RV_MARGINAL}
    density_nodes = [data for data in _walk(record["node"]) if data["op"] == "density"]
    assert all(type(data[field]) is int for data in density_nodes
               for field in ("binding", "source_binding"))
    reset_registry()
    recovered = raw_from_json(_json(record))
    assert serialize(recovered) == baseline
    assert candidate_hash(recovered) == candidate_hash(node) == record["sha256"]
    for x, expected in ((F(0), F(3)), (F(2), F(19, 7))):
        assert eval_ir(recovered, {"X": x, "Y": F(999)}, law) == expected


def test_auto_switches_only_at_v1_wire_limit_not_at_scientific_kind(raw_case, monkeypatch):
    node, _ = raw_case
    v1, v2 = raw_to_json(node), raw_to_json(node, version=2)
    assert len(v2) < len(v1)
    monkeypatch.setattr(ir, "_RAW_WIRE_LIMIT", len(v1))
    assert raw_to_json(node, version="auto") == v1
    monkeypatch.setattr(ir, "_RAW_WIRE_LIMIT", len(v1) - 1)
    assert raw_to_json(node, version="auto") == v2
    assert candidate_hash(raw_from_json(v2)) == candidate_hash(node)


def test_v2_fresh_process_registry_free_replay(raw_case):
    node, _ = raw_case
    script = """import sys
from fractions import Fraction as F
from autoeif.ir import raw_from_json, candidate_hash
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.symbols import reset_registry
reset_registry()
node = raw_from_json(sys.stdin.read())
law = DiscreteLaw(('X','Y'), ((F(0),F(1)),(F(0),F(4)),(F(2),F(1)),(F(2),F(4))),
                  (F(1,10),F(2,10),F(3,10),F(4,10)))
assert eval_ir(node, {'X':F(2),'Y':F(999)}, law) == F(19,7)
print(candidate_hash(node))
"""
    result = subprocess.run([sys.executable, "-c", script], input=raw_to_json(node, version=2),
                            text=True, capture_output=True, check=True, timeout=60)
    assert result.stdout.strip() == candidate_hash(node)


@pytest.mark.parametrize("reference", [True, False, -1, 2, 0.0, "0", None, {}, {"ref": 0}])
@pytest.mark.parametrize("field", ["binding", "source_binding"])
def test_v2_strict_integer_references(raw_case, reference, field):
    record = json.loads(raw_to_json(raw_case[0], version=2))
    next(data for data in _walk(record["node"]) if data["op"] == "density")[field] = reference
    with pytest.raises(ValueError, match="reference"):
        raw_from_json(_json(record))


@pytest.mark.parametrize("change", ["extra_root", "missing_table", "nonarray_table", "extra_node",
                                    "missing_node", "extra_row", "missing_row", "duplicate_row",
                                    "conflicting_row", "unused_row", "table_ref_row", "cycle",
                                    "bool_version", "bad_digest", "nonarray_args", "row_type"])
def test_v2_strict_schema_and_table_controls(raw_case, change):
    record = json.loads(raw_to_json(raw_case[0], version=2))
    row = record["density_bindings"][0]
    density = next(data for data in _walk(record["node"]) if data["op"] == "density")
    if change == "extra_root":
        record["extra"] = 1
    elif change == "missing_table":
        del record["density_bindings"]
    elif change == "nonarray_table":
        record["density_bindings"] = {}
    elif change == "extra_node":
        density["extra"] = 1
    elif change == "missing_node":
        del density["law"]
    elif change == "extra_row":
        row["extra"] = 1
    elif change == "missing_row":
        del row["definition_str"]
    elif change == "duplicate_row":
        record["density_bindings"].append(copy.deepcopy(row))
    elif change == "conflicting_row":
        record["density_bindings"].append({**row, "definition_str": "different full record"})
    elif change == "unused_row":
        record["density_bindings"].append({**row, "name": "unused"})
    elif change == "table_ref_row":
        record["density_bindings"][0] = {"ref": 0}
    elif change == "cycle":
        record["node"] = {"op": "ref", "index": 0}
    elif change == "bool_version":
        record["version"] = True
    elif change == "bad_digest":
        record["sha256"] = "not-a-digest"
    elif change == "nonarray_args":
        density["args"] = {}
    else:
        row["definition_str"] = 7
    with pytest.raises(ValueError):
        raw_from_json(_json(record))


def test_v2_duplicate_json_fields_are_not_last_writer_wins(raw_case):
    payload = raw_to_json(raw_case[0], version=2)
    with pytest.raises(ValueError, match="duplicate"):
        raw_from_json(payload.replace('"version":2', '"version":2,"version":2'))


def test_v2_table_preserves_ordered_integrated_out_definition_records(raw_case):
    source = next(row for row in json.loads(raw_to_json(raw_case[0], version=2))["density_bindings"]
                  if row["role"] == "joint_density")
    binding = ir._raw_binding_record(source)
    joint = replace(binding, coordinates=("X", "Y", "Z"), modality=("discrete",) * 3)
    first = replace(joint, name="f_X", coordinates=("X",), modality=("discrete",),
                    integrated_out=("Y", "Z"), role=RV_MARGINAL,
                    definition_srepr="Integral(f(X,Y,Z),Y,Z)",
                    definition_str="Integral(f(X, Y, Z), Y, Z)")
    second = replace(first, integrated_out=("Z", "Y"),
                     definition_srepr="Integral(f(X,Y,Z),Z,Y)",
                     definition_str="Integral(f(X, Y, Z), Z, Y)")
    nodes = tuple(RawDensity(marginal, joint, (Obs("X"),)) for marginal in (first, second))
    assert candidate_hash(nodes[0]) != candidate_hash(nodes[1])
    for node in nodes:
        assert raw_from_json(raw_to_json(node, version=2)) == node


@pytest.mark.parametrize("change", ["definition_srepr", "definition_str", "modality",
                                    "held_vs_bound", "binder", "ordered_joint", "law", "measure"])
def test_v2_retains_semantic_distinctions_and_refuses_wrong_candidate_metadata(raw_case, change):
    node, _ = raw_case
    record = json.loads(raw_to_json(node, version=2))
    if change.startswith("definition_"):
        record["density_bindings"][0][change] += " changed ordered definition"
    elif change == "modality":
        for row in record["density_bindings"]:
            if "Y" in row["coordinates"]:
                row["modality"][row["coordinates"].index("Y")] = "continuous"
                row["reference_measure"][row["coordinates"].index("Y")] = "Lebesgue"
    elif change == "held_vs_bound":
        for data in _walk(record["node"]):
            if data["op"] == "bound":
                data.clear()
                data.update(op="obs", name="Y")
    elif change == "binder":
        for data in _walk(record["node"]):
            if data["op"] in {"bound", "integral"}:
                data["binder"] = "different_binder"
    elif change == "ordered_joint":
        for row in record["density_bindings"]:
            if row["role"] == "joint_density":
                for field in ("coordinates", "modality", "reference_measure"):
                    row[field].reverse()
        for data in _walk(record["node"]):
            if data["op"] == "density" and len(data["args"]) == 2:
                data["args"].reverse()
    elif change == "law":
        next(data for data in _walk(record["node"]) if data["op"] == "density")["law"] = "Q"
    else:
        next(data for data in _walk(record["node"]) if data["op"] == "integral")["measure"] = "Lebesgue"
    with pytest.raises(ValueError):
        raw_from_json(_json(record))


def test_v2_definition_strings_are_inert(raw_case, tmp_path):
    node, _ = raw_case
    source = next(data for data in node.children() if isinstance(data, RawIntegral))
    density = next(child for child in source.body.children() if isinstance(child, RawDensity))
    marker = tmp_path / "must_not_execute"
    text = f"__import__('pathlib').Path({str(marker)!r}).write_text('wrong')"
    changed_source = replace(density.source_binding, definition_srepr=text, definition_str=text)
    inert = RawDensity(changed_source, changed_source, (Obs("X"), Obs("Y")))
    decoded = raw_from_json(raw_to_json(inert, version=2))
    assert decoded.binding.definition_str == text
    assert not marker.exists()


@pytest.mark.parametrize("change", ["unbound", "reused_binder", "compact_capture", "unknown_op"])
def test_v2_still_uses_existing_lexical_scope_and_compact_capture_guards(change):
    node = RawIntegral("ix", "X", "counting", RawBound("ix", "X"),
                       finite_domain=(F(0), F(2)))
    record = json.loads(raw_to_json(node, version=2))
    if change == "unbound":
        record["node"]["body"]["binder"] = "missing"
    elif change == "reused_binder":
        record["node"]["body"] = copy.deepcopy(record["node"])
    elif change == "compact_capture":
        record["node"]["body"] = {"op": "expectation", "law": "P", "body": record["node"]["body"]}
    else:
        record["node"]["body"] = {"op": "external_function", "name": "f"}
    with pytest.raises(ValueError):
        raw_from_json(_json(record))


@pytest.mark.parametrize("value", ["1e100000000", "1.0", "+1", "01", "-0", "2/2", "1/0"])
def test_v2_rationals_are_bounded_producer_canonical_strings(value):
    record = json.loads(raw_to_json(Const(1), version=2))
    record["node"]["value"] = value
    with pytest.raises(ValueError, match="rational"):
        raw_from_json(_json(record))


def test_v2_exponent_shortcut_is_rejected_before_fraction(monkeypatch):
    record = json.loads(raw_to_json(Const(1), version=2))
    record["node"]["value"] = "1e100000000"
    def forbidden(*args, **kwargs):
        raise AssertionError("unbounded rational conversion attempted")
    monkeypatch.setattr(ir, "Fraction", forbidden)
    with pytest.raises(ValueError, match="rational"):
        raw_from_json(_json(record))


def test_v1_rational_grammar_remains_compatible():
    record = json.loads(raw_to_json(Const(1000)))
    record["node"]["value"] = "1e3"
    assert raw_from_json(_json(record)) == Const(1000)


@pytest.mark.parametrize("node", [Const(F(-3, 2)), Obs("Y"), ScalarParam("psi"),
    Add((Const(1), Obs("Y"))), Mul((Const(2), Obs("Y"))), Pow(Obs("Y"), -2),
    Indicator(Obs("Y"), F(3, 2)), Step(Obs("Y")), StrictStep(Obs("Y")), Exp(Obs("Y")),
    Expectation(Obs("Y")), CondExp(Obs("Y"), ("X",)), Select("max", (Obs("X"), Obs("Y"))),
    RawIntegral("ix", "X", "counting", RawBound("ix", "X"), F(-1), F(2),
                finite_domain=(F(-1), F(0), F(2)))])
def test_v2_bottom_up_budget_matches_existing_serialization_boundary(node, monkeypatch):
    v1, v2 = raw_to_json(node), raw_to_json(node, version=2)
    boundary = max(len(v1), len(serialize(node)))
    monkeypatch.setattr(ir, "_RAW_EXPANDED_LIMIT", boundary)
    assert candidate_hash(raw_from_json(v2)) == candidate_hash(node)
    monkeypatch.setattr(ir, "_RAW_EXPANDED_LIMIT", boundary - 1)
    with pytest.raises(ValueError, match="serialization size"):
        raw_from_json(v2)


def test_v2_density_budget_counts_every_reference_before_hydration(raw_case, monkeypatch):
    record = json.loads(raw_to_json(raw_case[0], version=2))
    joint = next(i for i, row in enumerate(record["density_bindings"])
                 if row["role"] == "joint_density")
    row = copy.deepcopy(record["density_bindings"][joint])
    row["definition_str"] = "x" * 1_000_000
    record["density_bindings"] = [row]
    record["node"] = {"op": "add", "args": [
        {"op": "density", "binding": 0, "source_binding": 0, "law": "P",
         "args": [{"op": "obs", "name": "X"}, {"op": "obs", "name": "Y"}]}
        for _ in range(17)]}
    payload = _json(record)
    assert len(payload) < ir._RAW_WIRE_LIMIT == 10_000_000
    assert ir._RAW_EXPANDED_LIMIT == 32_000_000
    def forbidden(*args, **kwargs):
        raise AssertionError("IR hydration/hash happened before amplification guard")
    monkeypatch.setattr(RawDensity, "__post_init__", forbidden)
    monkeypatch.setattr(ir, "candidate_hash", forbidden)
    with pytest.raises(ValueError, match="serialization size"):
        raw_from_json(payload)


def test_v2_density_budget_matches_exact_expanded_v1_boundary(raw_case, monkeypatch):
    node, _ = raw_case
    v1, v2 = raw_to_json(node), raw_to_json(node, version=2)
    boundary = max(len(v1), len(serialize(node)))
    monkeypatch.setattr(ir, "_RAW_EXPANDED_LIMIT", boundary)
    assert serialize(raw_from_json(v2)) == serialize(node)
    monkeypatch.setattr(ir, "_RAW_EXPANDED_LIMIT", boundary - 1)
    with pytest.raises(ValueError, match="serialization size"):
        raw_from_json(v2)


@pytest.mark.parametrize("budget", ["nodes", "depth", "wire"])
def test_v2_original_wire_node_depth_limits_remain(raw_case, monkeypatch, budget):
    node, _ = raw_case
    record = json.loads(raw_to_json(node, version=2))
    assert (ir._RAW_WIRE_LIMIT, ir._RAW_NODE_LIMIT, ir._RAW_DEPTH_LIMIT) == (10_000_000, 100_000, 200)
    if budget == "nodes":
        monkeypatch.setattr(ir, "_RAW_NODE_LIMIT", 1)
    elif budget == "depth":
        record["density_bindings"] = []
        record["node"] = {"op": "const", "value": "1"}
        for _ in range(201):
            record["node"] = {"op": "pow", "power": 1, "base": record["node"]}
    else:
        monkeypatch.setattr(ir, "_RAW_WIRE_LIMIT", len(_json(record)) - 1)
    with pytest.raises(ValueError):
        raw_from_json(_json(record))


@pytest.mark.parametrize("version", [True, False, None, "2", "v2", 3])
def test_raw_encoder_refuses_unknown_version_modes(version):
    with pytest.raises(ValueError, match="version"):
        raw_to_json(Const(1), version=version)


def test_public_candidate_and_derivative_replays_request_generic_auto(tmp_path, monkeypatch):
    from autoeif import compositional_path
    _, _, law, _ = finite_setup()
    calls = []
    original = raw_to_json
    def observed(node, **kwargs):
        calls.append(kwargs)
        return original(node, **kwargs)
    monkeypatch.setattr(pipeline, "raw_to_json", observed)
    monkeypatch.setattr(compositional_path, "raw_to_json", observed)
    result = pipeline.run(_conditional_spec(fixed=True), laws=[law], derivation_path="auto",
                          artifact_dir=tmp_path, skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert calls and all(call == {"version": "auto"} for call in calls)
    assert len(calls) >= 3  # candidate, raw representer, centered derivative
    _, replayed = pipeline.replay_raw_report(result.to_dict())
    assert candidate_hash(replayed) == result.candidate_sha
    report = result.to_dict()
    report["candidate"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="binding mismatch"):
        pipeline.replay_raw_report(report)
