"""Bundle source records preserve declared factor models without derivation."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from itertools import product

import pytest

from autoeif.bundle import spec_record
from autoeif.spec import ProblemSpec


def _input(statuses=("known", "unrestricted", "unrestricted")):
    return {
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {
            "kind": "factorized", "observation": ["Y", "A", "X"],
            "factors": [
                {"of": "X", "given": [], "status": statuses[0]},
                {"of": "A", "given": ["X"], "status": statuses[1]},
                {"of": "Y", "given": ["A", "X"], "status": statuses[2]},
            ],
        },
    }


def _parse(data):
    spec = ProblemSpec.from_dict(data)
    spec.validate()
    return spec


def _dump(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@pytest.mark.parametrize("statuses", tuple(product(("known", "unrestricted"), repeat=3)))
def test_factor_records_roundtrip_in_declared_order(statuses):
    data = _input(statuses)
    original = deepcopy(data)
    spec = _parse(data)
    record = spec_record(spec)
    assert record["model"]["factors"] == original["model"]["factors"]
    assert record["model"]["observation"] == ["Y", "A", "X"]
    assert "conditional_independence" not in record["model"]
    assert _parse(json.loads(_dump(record))) == spec
    assert spec.model.tangent.order == ("X", "A", "Y")
    assert data == original


def test_parametric_generator_names_monomials_and_order_roundtrip():
    data = _input()
    data["model"]["factors"][1].update({
        "status": "parametric", "generators": [
            {"name": "second_score", "monomial": {"X": 2, "A": 1}},
            {"name": "first_score", "monomial": {"A": 2}},
        ],
    })
    spec = _parse(data)
    record = spec_record(spec)
    assert record["model"]["factors"][1] == data["model"]["factors"][1]
    assert _parse(json.loads(_dump(record))) == spec


@pytest.mark.parametrize("dag", [False, True], ids=["redundant-chain-marker", "dag"])
def test_explicit_conditional_independence_marker_is_not_inferred_or_lost(dag):
    data = _input()
    data["model"]["conditional_independence"] = "declared"
    if dag:
        data["model"]["factors"][2]["given"] = ["A"]
    spec = _parse(data)
    record = spec_record(spec)
    assert record["model"]["conditional_independence"] == "declared"
    assert record["model"]["factors"] == data["model"]["factors"]
    assert spec.model.tangent.declares_independence == dag
    assert _parse(json.loads(_dump(record))) == spec


def test_expression_factor_record_keeps_typed_assumptions():
    data = _input()
    data["estimand"] = {"kind": "expression", "program": {
        "version": 1, "definitions": {}, "body": {
            "op": "expectation", "law": "P", "over": ["Y"],
            "body": {"op": "coord", "name": "Y"}},
    }}
    data["model"]["structured_assumptions"] = [
        {"kind": "iid"}, {"kind": "discrete", "of": "Y"},
        {"kind": "known_component", "of": "X", "given": []},
    ]
    spec = _parse(data)
    record = spec_record(spec)
    assert record["model"]["structured_assumptions"] == data["model"]["structured_assumptions"]
    assert _parse(json.loads(_dump(record))) == spec


def test_record_changes_do_not_mutate_the_declared_model():
    spec = _parse(_input())
    original = spec_record(spec)
    changed = spec_record(spec)
    changed["model"]["factors"][2]["given"].reverse()
    changed["model"]["factors"][0]["status"] = "unrestricted"
    assert spec_record(spec) == original
    assert hashlib.sha256(_dump(changed).encode()).hexdigest() != hashlib.sha256(
        _dump(original).encode()).hexdigest()
    assert _parse(changed) != spec


@pytest.mark.parametrize("estimand,expected", [
    ({"kind": "mean", "of": "Y"},
     '{"estimand":{"kind":"mean","of":"Y"},"model":{"assumptions":[],"kind":"nonparametric","observation":["Y"]}}'),
    ({"kind": "moment", "of": "Y", "power": 3},
     '{"estimand":{"kind":"moment","of":"Y","power":3},"model":{"assumptions":[],"kind":"nonparametric","observation":["Y"]}}'),
])
def test_nonparametric_named_record_bytes_are_unchanged(estimand, expected):
    spec = _parse({"estimand": estimand,
                   "model": {"kind": "nonparametric", "observation": ["Y"]}})
    assert _dump(spec_record(spec)) == expected
