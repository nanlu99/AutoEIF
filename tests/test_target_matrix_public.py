"""Scalar matrix composition through the real public production route."""
from __future__ import annotations

from copy import deepcopy

from autoeif.ir import Const
from autoeif.pipeline import Verdict, run
from autoeif.spec import ProblemSpec


def public_trace_input():
    def coord(name):
        return {"op": "coord", "name": name}

    matrix = {"op": "stack", "shape": [2, 2], "args": [
        coord("X"), coord("Y"),
        {"op": "mul", "args": [coord("X"), coord("Y")]},
        {"op": "pow", "base": coord("Y"), "power": 2},
    ]}
    return {"estimand": {"kind": "expression", "program": {
        "version": 2, "definitions": {}, "body": {"op": "trace", "args": [{
            "op": "expectation", "body": matrix, "over": ["X", "Y"], "law": "P"}]}}},
        "model": {"kind": "nonparametric", "observation": ["X", "Y"]}}


def test_public_matrix_trace_reaches_actual_derivation_and_independent_numerics(tmp_path):
    spec = ProblemSpec.from_dict(public_trace_input())
    result = run(spec, skip_formal=True, skip_continuous=True, artifact_dir=tmp_path)
    assert result.candidate_node is not None and result.candidate_ir
    assert result.numerical is not None and result.numerical.status == "PASS"
    assert result.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY
    assert result.contract_binding["candidate_ir_sha256"] == result.candidate_sha
    assert result.spec.estimand.params["program"].to_dict()["body"]["op"] == "trace"
    assert result.proof_scope is None  # no new matrix/target-to-derivative Lean claim


def test_public_matrix_trace_wrong_candidate_fails_independent_check(tmp_path):
    result = run(ProblemSpec.from_dict(public_trace_input()), skip_formal=True,
                 skip_continuous=True, candidate_override=Const(0), artifact_dir=tmp_path)
    assert result.numerical is not None and result.numerical.status == "FAIL"
    assert result.verdict != Verdict.NUMERICALLY_VERIFIED_ONLY
    assert result.verdict != Verdict.FORMALLY_VERIFIED


def test_public_trace_must_not_accept_undefined_ignored_matrix_entry(tmp_path):
    original = deepcopy(public_trace_input())
    entries = original["estimand"]["program"]["body"]["args"][0]["body"]["args"]
    entries[1] = {"op": "div", "args": [{"op": "const", "value": 1},
                                          {"op": "const", "value": 0}]}
    result = run(ProblemSpec.from_dict(original), skip_formal=True, skip_continuous=True,
                 artifact_dir=tmp_path)
    assert result.numerical is not None and result.numerical.status == "ERROR"
    assert "zero denominator" in str(result.numerical.to_dict()).lower()
    assert result.verdict not in (Verdict.NUMERICALLY_VERIFIED_ONLY, Verdict.FORMALLY_VERIFIED)
