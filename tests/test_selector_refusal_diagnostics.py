"""Selector refusals retain their cause without deciding target regularity."""
from fractions import Fraction as F

import pytest

from autoeif import pipeline
from autoeif.ir import Add, Const, Expectation, Mul, Obs, Pow
from autoeif.numeric import DiscreteLaw, verify_candidate
from autoeif.spec import ProblemSpec


def _specification(body):
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": body}},
        "model": {"kind": "nonparametric", "observation": ["Y"],
                  "structured_assumptions": [{"kind": "iid"},
                                             {"kind": "discrete", "of": "Y"}]}},
    )


def _law(label, weights=(F(1, 2), F(1, 2))):
    return DiscreteLaw(("Y",), ((F(-1),), (F(1),)), weights, label)


def _reciprocal_mean_specification():
    return _specification({
        "op": "div", "args": [{"op": "const", "value": "1"}, {
            "op": "expectation", "body": {"op": "coord", "name": "Y"},
            "over": ["Y"], "law": "P"}]})


@pytest.mark.parametrize("center", (F(0), F(1, 3)))
def test_repeated_root_preserves_selector_reason_in_public_result(center, tmp_path):
    # (tau-c)^2=0 identifies the constant c, whose law derivative is zero.
    # Failure of the simple-root method does not establish nonregularity.
    parameter = {"op": "parameter", "name": "tau"}
    base = parameter if center == 0 else {
        "op": "sub", "args": [parameter, {"op": "const", "value": str(center)}]}
    spec = _specification({
        "op": "root", "parameter": "tau", "law": "P", "bracket": [-1, 1],
        "equation": {"op": "pow", "base": base, "power": 2}})
    laws = [_law("first"), _law("changed", (F(1, 4), F(3, 4)))]
    result = pipeline.run(spec, laws=laws, artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True,
                          derivation_path="point_mass")
    assert result.numerical is not None, result.to_dict()
    numerical = result.numerical
    assert numerical.status == "ERROR" and numerical.n_directions == 0
    assert not numerical.failures
    assert result.verdict not in {pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY,
                                 pipeline.Verdict.FORMALLY_VERIFIED}
    assert result.formal is None and result.proof_scope is None
    primary_reason = result.error + " " + numerical.reason
    assert "repeated" in primary_reason and "nonzero Jacobian" in primary_reason
    assert "undefined" not in primary_reason and "not identified" not in primary_reason
    assert "nonregular" not in primary_reason
    diagnostics = result.to_dict()["numerical_verification"]["law_skips"]
    assert [item["law"] for item in diagnostics] == [law.label for law in laws]
    assert all(item["exception"] == "TargetUndefined" for item in diagnostics)
    assert all("repeated" in item["reason"] for item in diagnostics)


def test_zero_denominator_remains_a_skipped_law_and_never_a_pass():
    result = verify_candidate(_reciprocal_mean_specification(), Const(F(0)),
                              laws=[_law("zero-mean")])
    assert result.status == "ERROR" and result.n_directions == 0
    assert not result.failures
    assert "zero denominator" in result.reason
    assert "zero-mean" in result.reason
    assert result.to_dict()["law_skips"] == [{
        "law": "zero-mean", "exception": "TargetUndefined",
        "reason": "target arithmetic has a zero denominator"}]
    assert "repeated" not in result.reason and "Jacobian" not in result.reason


def test_unavailable_law_does_not_prevent_checking_a_valid_law():
    mean = Expectation(Obs("Y"))
    centered = Add((Obs("Y"), Mul((Const(F(-1)), mean))))
    candidate = Mul((Const(F(-1)), centered, Pow(mean, -2)))
    result = verify_candidate(_reciprocal_mean_specification(), candidate,
                              laws=[_law("zero-mean"),
                                    _law("nonzero-mean", (F(1, 4), F(3, 4)))])
    assert result.status == "PASS" and result.n_directions > 0, result.to_dict()
    assert result.reason == ""
    assert [item["law"] for item in result.to_dict()["law_skips"]] == ["zero-mean"]
    assert any("zero denominator" in warning for warning in result.warnings)


def test_success_without_skips_omits_law_skips_from_serialization():
    spec = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                  "model": {"kind": "nonparametric", "observation": ["Y"]}})
    candidate = Add((Obs("Y"), Mul((Const(F(-1)), Expectation(Obs("Y"))))))
    result = verify_candidate(spec, candidate, laws=[_law("mean")])
    assert result.status == "PASS" and result.n_directions > 0, result.to_dict()
    assert "law_skips" not in result.to_dict()
