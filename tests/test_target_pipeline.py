"""Primitive expression inputs must reach the real, independently checked pipeline."""
from fractions import Fraction

import pytest

from autoeif import pipeline
from autoeif.bundle import spec_record
from autoeif.ir import Const, Mul
from autoeif.numeric import psi_evaluator
from autoeif.spec import ProblemSpec, SpecError


def mean_node():
    return {"op": "expectation", "body": {"op": "coord", "name": "Y"},
            "over": ["Y"], "law": "P"}


def expression_spec(body=None, definitions=None):
    return {"estimand": {"kind": "expression", "program": {
        "version": 1, "definitions": definitions or {}, "body": body or mean_node()}},
        "model": {"kind": "nonparametric", "observation": ["Y"],
                  "assumptions": ["Observations are i.i.d. draws from P."]}}


def test_expression_mean_uses_same_derived_candidate_as_named_mean(tmp_path):
    spec = ProblemSpec.from_dict(expression_spec())
    named = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                   "model": expression_spec()["model"]})
    got = pipeline.run(spec, artifact_dir=tmp_path / "expression",
                       skip_formal=True, skip_continuous=True)
    reference = pipeline.run(named, artifact_dir=tmp_path / "named",
                             skip_formal=True, skip_continuous=True)
    assert got.numerical is not None, got.error
    assert got.numerical.status == "PASS"
    assert got.candidate_sha == reference.candidate_sha
    assert got.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY


def test_composed_arithmetic_is_derived_and_mutation_is_rejected(tmp_path):
    body = {"op": "add", "args": [
        {"op": "mul", "args": [{"op": "const", "value": "3/2"},
                                  {"op": "ref", "name": "m"}]},
        {"op": "const", "value": 2}]}
    spec = ProblemSpec.from_dict(expression_spec(body, {"m": mean_node()}))
    control = pipeline.run(spec, artifact_dir=tmp_path / "control",
                           skip_formal=True, skip_continuous=True)
    assert control.numerical is not None, control.error
    assert control.numerical.status == "PASS"
    bad = pipeline.run(spec, artifact_dir=tmp_path / "bad", skip_formal=True,
                       skip_continuous=True,
                       candidate_override=Mul((Const(Fraction(-1)), control.candidate_node)))
    assert bad.numerical.status != "PASS"
    assert bad.verdict != pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY


def test_program_survives_bundle_round_trip_without_stringification():
    spec = ProblemSpec.from_dict(expression_spec())
    record = spec_record(spec)
    assert isinstance(record["estimand"]["program"], dict)
    assert ProblemSpec.from_dict(record) == spec
    assert "E_P" in spec.estimand.describe()


def test_independent_expression_target_keeps_undefined_division():
    zero = {"op": "const", "value": 0}
    spec = ProblemSpec.from_dict(expression_spec({"op": "div", "args": [zero, zero]}))
    from autoeif.numeric import DiscreteLaw

    law = DiscreteLaw(("Y",), ((Fraction(1),),), (Fraction(1),))
    with pytest.raises(ZeroDivisionError):
        psi_evaluator(spec)(law)


def test_expression_requires_explicit_model_and_rejects_named_estimand_fields():
    data = expression_spec()
    del data["model"]
    with pytest.raises(SpecError, match="model"):
        ProblemSpec.from_dict(data)
    data = expression_spec()
    data["estimand"]["given"] = ["Z"]
    with pytest.raises(SpecError, match="given"):
        ProblemSpec.from_dict(data)


def test_nonlinear_mean_composition_has_chain_rule_candidate(tmp_path):
    from autoeif.numeric import DiscreteLaw, eval_ir

    spec = ProblemSpec.from_dict(expression_spec(
        {"op": "pow", "base": mean_node(), "power": 2}))
    law = DiscreteLaw(("Y",), ((Fraction(1),), (Fraction(3),)),
                      (Fraction(1, 4), Fraction(3, 4)))
    result = pipeline.run(spec, artifact_dir=tmp_path / "square-mean", laws=[law],
                          skip_formal=True, skip_continuous=True)
    assert result.numerical is not None, result.error
    assert result.numerical.status == "PASS", result.numerical.to_dict()
    mean = Fraction(5, 2)
    assert psi_evaluator(spec)(law) == mean**2
    for (y,) in law.support:
        assert eval_ir(result.candidate_node, {"Y": y}, law) == 2 * mean * (y - mean)


def test_nested_marginal_scope_reaches_the_compiler_without_becoming_conditional(tmp_path):
    from autoeif.numeric import DiscreteLaw, eval_ir

    x, y = {"op": "coord", "name": "X"}, {"op": "coord", "name": "Y"}
    inner = {"op": "expectation", "body": {"op": "mul", "args": [x, y]},
             "over": ["X"], "law": "P"}
    body = {"op": "expectation", "body": {"op": "mul", "args": [x, inner]},
            "over": ["X", "Y"], "law": "P"}
    data = expression_spec(body)
    data["model"]["observation"] = ["X", "Y"]
    spec = ProblemSpec.from_dict(data)
    law = DiscreteLaw(("X", "Y"), ((Fraction(1), Fraction(2)),
                      (Fraction(3), Fraction(5))), (Fraction(1, 4), Fraction(3, 4)))
    result = pipeline.run(spec, artifact_dir=tmp_path / "nested-marginal", laws=[law],
                          skip_formal=True, skip_continuous=True)
    assert result.numerical is not None, result.error
    assert result.numerical.status == "PASS", result.numerical.to_dict()
    mean_x, mean_xy = Fraction(5, 2), Fraction(47, 4)
    assert psi_evaluator(spec)(law) == mean_x * mean_xy
    for x_value, y_value in law.support:
        expected = mean_x * (x_value * y_value - mean_xy) + mean_xy * (x_value - mean_x)
        assert eval_ir(result.candidate_node, {"X": x_value, "Y": y_value}, law) == expected
