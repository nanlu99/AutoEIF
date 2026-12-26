"""Explicit counting-measure declarations, without inferring them from data."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from autoeif import nl
from autoeif.bundle import spec_record
from autoeif.spec import ModelSpec, ProblemSpec, SpecError

PROGRAM = {
    "version": 1,
    "definitions": {},
    "body": {
        "op": "expectation", "law": "P", "over": ["Y"],
        "body": {"op": "coord", "name": "Y"},
    },
}
DISCRETE_X = {"kind": "discrete", "of": "X"}


def _input(entries=None, *, estimand=None):
    data = {
        "estimand": deepcopy(estimand or {"kind": "expression", "program": PROGRAM}),
        "model": {"kind": "nonparametric", "observation": ["Y", "X"],
                  "assumptions": []},
    }
    if entries is not None:
        data["model"]["structured_assumptions"] = deepcopy(entries)
    return data


def _parse(data):
    spec = ProblemSpec.from_dict(data)
    spec.validate()
    return spec


def _record_hash(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest()


def test_discrete_declaration_is_explicit_single_coordinate_metadata():
    spec = _parse(_input([DISCRETE_X]))
    assert spec.model.discrete_coordinates == ("X",)
    assert isinstance(spec.model.discrete_coordinates, tuple)
    (assumption,) = spec.model.structured_assumptions
    assert assumption.kind == "discrete"
    assert assumption.get("of") == "X"
    assert assumption.to_dict() == DISCRETE_X
    # Y appearing in the target does not declare its reference measure.
    assert "Y" not in spec.model.discrete_coordinates


def test_separate_declarations_and_existing_assumptions_coexist():
    entries = [{"kind": "iid"}, DISCRETE_X, {"kind": "discrete", "of": "Y"}]
    spec = _parse(_input(entries))
    assert spec.model.discrete_coordinates == ("X", "Y")
    assert [a.to_dict() for a in spec.model.structured_assumptions] == entries


def test_spec_record_round_trip_keeps_the_declaration_and_target():
    spec = _parse(_input([DISCRETE_X]))
    record = spec_record(spec)
    expected = _input([DISCRETE_X])
    assert record == expected
    again = _parse(deepcopy(record))
    assert again == spec
    assert again.model.discrete_coordinates == ("X",)
    assert _record_hash(spec_record(again)) == _record_hash(expected)


@pytest.mark.parametrize("estimand", [
    {"kind": "mean", "of": "Y"},
    {"kind": "expression", "program": PROGRAM},
], ids=["named", "expression"])
def test_omitted_or_empty_declarations_preserve_record_and_hash(estimand):
    expected = _input(estimand=estimand)
    omitted = _parse(deepcopy(expected))
    empty = _parse(_input([], estimand=estimand))
    assert omitted == empty
    assert omitted.model.discrete_coordinates == empty.model.discrete_coordinates == ()
    assert spec_record(omitted) == spec_record(empty) == expected
    assert "structured_assumptions" not in spec_record(empty)["model"]
    assert _record_hash(spec_record(omitted)) == _record_hash(expected)
    assert omitted.model.describe() == (
        "nonparametric model on observation (Y, X); "
        "T = L²₀(P) (full; locally nonparametric model)"
    )


def test_explicit_declaration_changes_record_hash_without_rewriting_target():
    plain = _parse(_input())
    declared = _parse(_input([DISCRETE_X]))
    assert _record_hash(spec_record(plain)) != _record_hash(spec_record(declared))
    assert spec_record(plain)["estimand"] == spec_record(declared)["estimand"]
    assert spec_record(declared)["model"]["assumptions"] == []


def test_descriptions_identify_discrete_counting_semantics():
    spec = _parse(_input([DISCRETE_X]))
    for description in (spec.model.describe(), spec.model.structured_assumptions[0].describe()):
        assert "X" in description
        assert "discrete" in description.lower()
        assert "counting" in description.lower()


@pytest.mark.parametrize("entry,match", [
    ({"kind": "discrete"}, "requires 'of'"),
    ({"kind": "discrete", "of": "Z"}, "not among model.observation"),
    ({"kind": "discrete", "of": ["X"]}, "non-empty string"),
    ({"kind": "discrete", "of": ""}, "non-empty string"),
    ({"kind": "discrete", "of": 1}, "non-empty string"),
    ({"kind": "discrete", "of": True}, "non-empty string"),
    ({"kind": "discrete", "of": "X", "given": ["Y"]}, "unknown fields"),
    ({"kind": "discrete", "of": "X", "continuous": False}, "unknown fields"),
    ({"kind": "discrete", "of": "X", "reference_measure": "counting"}, "unknown fields"),
], ids=["missing", "undeclared", "list-not-single", "empty", "number", "boolean",
        "conditioning-field", "modality-field", "measure-field"])
def test_invalid_declarations_are_not_repaired(entry, match):
    with pytest.raises(SpecError, match=match):
        _parse(_input([entry]))


@pytest.mark.parametrize("entries", ["X", True, [None], ["X"]])
def test_malformed_structured_container_or_entry_is_rejected(entries):
    with pytest.raises(SpecError, match="must be a list|must be a mapping"):
        _parse(_input(entries))


@pytest.mark.parametrize("second", [DISCRETE_X, {**DISCRETE_X, "_comment": "same declaration"}])
def test_duplicate_declarations_are_rejected_even_with_distinct_comments(second):
    with pytest.raises(SpecError, match="repeats an earlier structured assumption"):
        _parse(_input([DISCRETE_X, second]))


@pytest.mark.parametrize("estimand", [
    {"kind": "mean", "of": "Y"},
    {"kind": "variance", "of": "Y"},
    {"kind": "constant", "value": 1},
], ids=["mean", "variance", "constant"])
def test_named_estimands_cannot_silently_ignore_discrete_declarations(estimand):
    _parse(_input(estimand=estimand))  # Named inputs without discrete declarations are accepted.
    spec = ProblemSpec.from_dict(_input([DISCRETE_X], estimand=estimand))
    assert spec.model.discrete_coordinates == ("X",)
    with pytest.raises(SpecError, match="discrete.*expression|expression.*discrete"):
        spec.validate()


def test_model_metadata_parses_independently_and_does_not_mutate_input():
    data = _input([{**DISCRETE_X, "_comment": "counting is an input choice"}])
    original = deepcopy(data)
    model = ModelSpec.from_dict(data["model"])
    assert model.discrete_coordinates == ("X",)
    spec = _parse(data)
    assert data == original
    record = spec_record(spec)
    assert record["model"]["structured_assumptions"] == [DISCRETE_X]
    record["model"]["structured_assumptions"][0]["of"] = "Y"
    assert model.discrete_coordinates == spec.model.discrete_coordinates == ("X",)


def test_the_discrete_vocabulary_is_advertised_with_expression_programs_only():
    without = nl.structured_assumptions_reference()
    with_discrete = nl.structured_assumptions_reference(include_discrete=True)
    assert '"kind": "discrete"' not in without
    assert '"kind": "discrete"' in with_discrete
    discrete_line = next(line for line in with_discrete.splitlines() if '"kind": "discrete"' in line)
    assert '"of":' in discrete_line and '"given"' not in discrete_line
    assert without in nl.translation_prompt("", version="v2")
    for version in ("v6", "v7", "v8"):
        assert with_discrete in nl.translation_prompt("", version=version)
    assert '"kind": "discrete"' not in nl.translation_prompt("", version="v1")
    assert '"kind": "discrete"' not in nl.translation_prompt("", version="v2")


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_recorded_prompt_template_bytes_and_digests_remain_exact(version):
    repo = Path(__file__).resolve().parents[1]
    hashes = json.loads((repo / "src/autoeif/translation_prompts/translation_prompt_hashes.json").read_text("utf-8"))
    record = hashes["versions"][version]
    prompt = nl.translation_prompt("", version=version)
    assert prompt == (repo / record["template_file"]).read_text("utf-8")
    assert hashlib.sha256(prompt.encode("utf-8")).hexdigest() == record["template_sha256"]
