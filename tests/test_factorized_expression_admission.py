"""Narrow expression/model admission, not evidence of successful EIF derivation.

Public projected-candidate correctness remains a separate integration gate.
These tests do not alter the frozen scientific cases or raw replay contract.
"""
from __future__ import annotations

from copy import deepcopy
from itertools import product

import pytest

from autoeif import pipeline
from autoeif.bundle import spec_record
from autoeif.model_compiler import FactorizedTangent
from autoeif.spec import ProblemSpec, SpecError


def _input(statuses=("known", "unrestricted"), *, coords=("X", "Y")):
    x, y = coords
    return {
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {},
            "body": {"op": "expectation", "law": "P", "over": [y],
                     "body": {"op": "coord", "name": y}},
        }},
        "model": {
            "kind": "factorized", "observation": [x, y],
            "factors": [
                {"of": x, "given": [], "status": statuses[0]},
                {"of": y, "given": [x], "status": statuses[1]},
            ],
            "structured_assumptions": [
                {"kind": "discrete", "of": x}, {"kind": "discrete", "of": y},
            ],
        },
    }


def _parse(data):
    spec = ProblemSpec.from_dict(data)
    spec.validate()
    return spec


def _root(body):
    return {"op": "root", "parameter": "theta", "law": "P",
            "bracket": ["-10", "10"],
            "equation": {"op": "sub", "args": [
                {"op": "parameter", "name": "theta"}, body]}}


@pytest.mark.parametrize("statuses", tuple(product(("known", "unrestricted"), repeat=2)))
@pytest.mark.parametrize("coords", [("X", "Y"), ("Baseline", "Response")])
def test_known_free_chains_use_existing_compiler_without_model_substitution(statuses, coords):
    data = _input(statuses, coords=coords)
    original = deepcopy(data)
    spec = _parse(data)
    tangent = spec.model.tangent
    assert isinstance(tangent, FactorizedTangent)
    assert spec.model.kind == "factorized"
    assert tangent.order == coords
    assert tuple(f.status for f in tangent.factors) == statuses
    assert not tangent.declares_independence
    assert tangent.is_full == (statuses == ("unrestricted", "unrestricted"))
    assert tangent.is_zero == (statuses == ("known", "known"))
    assert spec.model.discrete_coordinates == coords
    assert data == original
    assert _parse(spec_record(spec)) == spec


def test_observation_column_order_does_not_replace_factor_order():
    data = _input()
    data["model"]["observation"].reverse()
    spec = _parse(data)
    assert spec.model.observation == ("Y", "X")
    assert spec.model.tangent.order == ("X", "Y")


def test_full_chain_with_redundant_independence_marker_has_no_omitted_parents():
    data = _input()
    data["model"]["conditional_independence"] = "declared"
    assert not _parse(data).model.tangent.declares_independence


@pytest.mark.parametrize("declared", [False, True])
def test_nonchain_is_not_admitted_as_a_full_chain(declared):
    data = _input()
    data["model"]["factors"][1]["given"] = []
    if declared:
        # Rule: a DECLARED strict-subset factorisation is admitted on the
        # expression route -- as the DAG it declares, never as a full chain.
        data["model"]["conditional_independence"] = "declared"
        tangent = _parse(data).model.tangent
        assert isinstance(tangent, FactorizedTangent)
        assert tangent.declares_independence and not tangent.is_full
        assert tangent.independences == (("Y", ("X",), ()),)
        return
    with pytest.raises(SpecError, match="preceding coordinates"):
        _parse(data)


@pytest.mark.parametrize("index", [0, 1])
def test_parametric_factor_with_valid_generator_remains_unsupported(index):
    data = _input()
    factor = data["model"]["factors"][index]
    factor["status"] = "parametric"
    factor["generators"] = [{"name": "score", "monomial": {factor["of"]: 1}}]
    with pytest.raises(SpecError, match="'known' and 'unrestricted' factors.*'parametric' factor"):
        _parse(data)


@pytest.mark.parametrize("change,match", [
    ("unknown_factor", "not among model.observation"),
    ("missing_factor", "exactly one factor per observation"),
    ("duplicate_factor", "exactly one factor per observation"),
    ("forward_parent", "do not precede"),
    ("unknown_parent", "do not precede"),
    ("unknown_status", "status must be one of"),
    ("known_with_generator", "meaningful only for 'parametric'"),
    ("parametric_without_generator", "names no score generators"),
    ("generator_reads_unknown", "not in the observation"),
])
def test_compiler_domain_and_coverage_errors_are_not_bypassed(change, match):
    data = _input()
    factors = data["model"]["factors"]
    if change == "unknown_factor":
        factors[1]["of"] = "Z"
    elif change == "missing_factor":
        factors.pop()
    elif change == "duplicate_factor":
        factors.append(deepcopy(factors[1]))
    elif change == "forward_parent":
        factors[0]["given"] = ["Y"]
    elif change == "unknown_parent":
        factors[1]["given"] = ["Z"]
    elif change == "unknown_status":
        factors[1]["status"] = "unknown"
    else:
        factor = factors[0]
        if change != "known_with_generator":
            factor["status"] = "parametric"
        if change != "parametric_without_generator":
            factor["generators"] = [{
                "name": "score",
                "monomial": {"Z" if change == "generator_reads_unknown" else "X": 1},
            }]
    with pytest.raises(SpecError, match=match):
        _parse(data)


def test_target_read_domain_is_still_validated():
    data = _input()
    data["estimand"]["program"]["body"] = {
        "op": "expectation", "law": "P", "over": ["Z"],
        "body": {"op": "coord", "name": "Z"},
    }
    with pytest.raises(SpecError, match="estimand.program:.*undeclared observation"):
        _parse(data)


@pytest.mark.parametrize("placement", ["body", "referenced_definition", "unused_definition"])
def test_factorized_root_limitation_cannot_be_bypassed_by_definitions(placement):
    data = _input()
    program = data["estimand"]["program"]
    root = _root(deepcopy(program["body"]))
    if placement == "body":
        program["body"] = root
    else:
        program["definitions"]["selected"] = root
        if placement == "referenced_definition":
            program["body"] = {"op": "ref", "name": "selected"}
    with pytest.raises(SpecError, match="root requires a nonparametric model.*factorized model"):
        _parse(data)


def test_nonparametric_root_admission_is_unchanged():
    data = _input()
    data["model"] = {"kind": "nonparametric", "observation": ["X", "Y"]}
    program = data["estimand"]["program"]
    program["body"] = _root(program["body"])
    assert _parse(data).model.kind == "nonparametric"


def test_other_restricted_models_are_not_admitted():
    data = _input()
    data["model"] = {"kind": "score_span", "observation": ["X", "Y"],
                     "generator": {"of": "Y"}}
    with pytest.raises(SpecError, match="other restricted models are not supported"):
        _parse(data)


def test_public_auto_does_not_relabel_admitted_chain_as_nonparametric(tmp_path):
    spec = _parse(_input())
    result = pipeline.run(
        spec, derivation_path="auto", artifact_dir=tmp_path,
        skip_formal=True, skip_continuous=True,
    )
    assert result.spec.model.kind == "factorized"
    assert result.verdict == pipeline.Verdict.DERIVATION_FAILED
    assert result.candidate_node is None
    assert "automatic model-compatible path adapter" in result.error


def test_raw_projected_expression_replays_and_reaches_checks(tmp_path):
    """A factorized
    projection of a CLOSED raw counting candidate has a raw replay encoding
    (compact averages over a lexically closed raw body), so the run reaches the
    numerical checks and does not stop at DERIVATION_FAILED."""
    from test_finite_table_oracle_cases import _run

    from autoeif.ir import candidate_hash, raw_from_json

    result = _run("TF1", tmp_path, refold=False)
    assert result.spec.model.kind == "factorized"
    assert result.candidate_node is not None and result.derivative_node is not None
    assert result.contract_binding["candidate_ir_sha256"] == result.candidate_sha
    assert result.contract_binding["projected"] is True
    assert "replay representation unsupported" not in (result.error or "")
    assert result.raw_candidate_replay
    replayed = raw_from_json(result.raw_candidate_replay)
    assert replayed == result.candidate_node
    assert candidate_hash(replayed) == result.candidate_sha
    assert result.numerical is not None and result.numerical.status == "PASS", (
        result.numerical.to_dict() if result.numerical is not None else None)
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY, result.to_dict()
    assert result.formal is None and result.proof_scope is None
