"""Isolate named-law JSON ordering from ordered scientific source fields.

These metadata controls execute no derivation, candidate, or numerical replay.
"""
from __future__ import annotations

import copy
import json
import runpy
from dataclasses import replace
from pathlib import Path

import pytest

from autoeif.bundle import spec_record
from autoeif.spec import ProblemSpec


def _canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _frozen_spec(case_id):
    protocol = runpy.run_path(str(Path(__file__).with_name(
        "test_matrix_oracle_cases.py")))
    return ProblemSpec.from_dict(protocol["frozen_input"](case_id))


@pytest.mark.parametrize("case_id", ("F01", "F03"))
def test_sorted_report_boundary_changes_only_named_law_tuple_order(case_id, record_property):
    original = _frozen_spec(case_id)
    # MatrixPipelineResult.to_dict detaches through sorted canonical JSON.
    restored = ProblemSpec.from_dict(json.loads(_canonical(spec_record(original))))
    before = original.estimand.params["program"]
    after = restored.estimand.params["program"]
    before_order = tuple(law.name for law in before.laws)
    after_order = tuple(law.name for law in after.laws)
    record_property("original_law_tuple_order", json.dumps(before_order))
    record_property("restored_law_tuple_order", json.dumps(after_order))
    assert before_order == ("Qx", "Qjoint")
    assert after_order == ("Qjoint", "Qx")
    assert original != restored
    assert replace(before, laws=after.laws) == after
    assert replace(original, estimand=restored.estimand) == restored
    assert {law.name: law for law in before.laws} == {law.name: law for law in after.laws}
    # Full canonical source comparison keeps every array and exact field value.
    assert _canonical(spec_record(original)) == _canonical(spec_record(restored))


@pytest.mark.parametrize("mutation", (
    "weights", "law_name", "law_reference", "coordinates", "support_rows", "observation",
))
def test_complete_source_comparison_rejects_scientific_field_changes(mutation):
    source = spec_record(_frozen_spec("F01"))
    changed = copy.deepcopy(source)
    program = changed["estimand"]["program"]
    if mutation == "weights":
        program["laws"]["Qx"]["weights"] = ["1/2", "1/2"]
    elif mutation == "law_name":
        program["laws"]["Rjoint"] = program["laws"].pop("Qjoint")
    elif mutation == "law_reference":
        program["body"]["law"] = "Qjoint"
    elif mutation == "coordinates":
        program["laws"]["Qjoint"]["coordinates"] = ["Y", "X"]
    elif mutation == "support_rows":
        # Even an equivalent measure retains its declared row-order identity.
        for field in ("support", "weights"):
            program["laws"]["Qjoint"][field].reverse()
    else:
        changed["model"]["observation"] = ["Y", "X"]
    parsed = ProblemSpec.from_dict(changed)
    parsed.validate()
    assert _canonical(spec_record(parsed)) != _canonical(source)


def test_complete_source_json_comparison_distinguishes_boolean_from_integer():
    source = spec_record(_frozen_spec("F01"))
    numeric = copy.deepcopy(source)
    boolean = copy.deepcopy(source)
    # These are comparison controls, not claimed valid matrix inputs.
    numeric["estimand"]["program"]["version"] = 1
    boolean["estimand"]["program"]["version"] = True
    assert numeric == boolean  # Python mapping equality conflates True and 1.
    assert _canonical(numeric) != _canonical(boolean)
