"""New bounded compositions through the public compiler and real Lean route.

The target fixtures are source programs.  Every positive obtains its candidate
and derivative from ``pipeline.run``; neither is supplied by this test.  The
REQUIRE_LEAN checks belong in a pinned environment.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from fractions import Fraction

import pytest
from test_joined_formal_integration import _check_artifact, _record_runner

from autoeif import pipeline
from autoeif.bundle import spec_record
from autoeif.formal import routes
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS
from autoeif.ir import Add, Const, Expectation, Mul, Obs, Pow, candidate_hash
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.spec import ProblemSpec


def _ref(name):
    return {"op": "ref", "name": name}


def _const(value):
    return {"op": "const", "value": value}


def _op(name, *args):
    return {"op": name, "args": list(args)}


def _pow(base, power):
    return {"op": "pow", "base": base, "power": power}


def _moment(power):
    coordinate = {"op": "coord", "name": "Y"}
    return {"op": "expectation", "law": "P", "over": ["Y"],
            "body": coordinate if power == 1 else _pow(coordinate, power)}


def _spec(case):
    if case == "product_variance":
        # (E[Y] + 2) (E[Y²] - E[Y]²): product, subtraction, and
        # a reusable law-dependent definition in both branches.
        definitions = {"mu": _moment(1), "second": _moment(2),
                       "variance": _op("sub", _ref("second"), _pow(_ref("mu"), 2))}
        body = _op("mul", _op("add", _ref("mu"), _const(2)), _ref("variance"))
    elif case == "nested_ratio":
        # (E[Y³] + E[Y] E[Y²]) / (2 + E[Y²])².  The denominator is
        # law-dependent and nonzero at every probability law here.
        definitions = {"mu": _moment(1), "second": _moment(2),
                       "third": _moment(3),
                       "scale": _op("add", _const(2), _ref("second"))}
        body = _op("div", _op("add", _ref("third"),
                                     _op("mul", _ref("mu"), _ref("second"))),
                   _pow(_ref("scale"), 2))
    else:
        raise ValueError(case)
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": definitions, "body": body}},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    })
    spec.validate()
    return spec


def _law():
    # Three support points make variance and the third moment nondegenerate.
    return DiscreteLaw(("Y",), ((Fraction(-1),), (Fraction(1),),
                                (Fraction(3),)),
                       (Fraction(1, 4), Fraction(1, 2), Fraction(1, 4)))


def _compile(case, path, *, formal):
    return pipeline.run(_spec(case), laws=[_law()], artifact_dir=path,
                        skip_continuous=True, skip_formal=not formal,
                        prove_target_derivative=formal)


def _freeze_mean(node):
    """Corrupt only E_P[Y] coefficients; preserve observation kernels."""
    if node == Expectation(Obs("Y")):
        return Const(Fraction(2))
    if isinstance(node, Add):
        return Add(tuple(_freeze_mean(child) for child in node.args))
    if isinstance(node, Mul):
        return Mul(tuple(_freeze_mean(child) for child in node.args))
    if isinstance(node, Pow):
        return Pow(_freeze_mean(node.base), node.exp)
    if isinstance(node, Expectation):
        return Expectation(_freeze_mean(node.body))
    assert isinstance(node, (Const, Obs)), node
    return node


def _exact_source_rate(case, law, scores):
    """Differentiate fixture source arithmetic from finite-law moments only."""
    moment = lambda power: sum((p * point[0] ** power
                                for point, p in zip(law.support, law.probs)), Fraction())
    delta = lambda power: sum((p * s * point[0] ** power
                               for point, p, s in zip(law.support, law.probs, scores)), Fraction())
    mu, second, third = moment(1), moment(2), moment(3)
    dmu, dsecond, dthird = delta(1), delta(2), delta(3)
    if case == "product_variance":
        return dmu * (second - mu ** 2) + (mu + 2) * (dsecond - 2 * mu * dmu)
    numerator = third + mu * second
    dnumerator = dthird + dmu * second + mu * dsecond
    scale = 2 + second
    return dnumerator / scale ** 2 - 2 * numerator * dsecond / scale ** 3


def _assert_centered_for_representer(candidate, representer):
    """Exact finite-law witness that the mutant candidate fits its mutant h."""
    law = _law()
    scores = (Fraction(-1), Fraction(0), Fraction(1))
    candidate_values = [eval_ir(candidate, {"Y": point[0]}, law)
                        for point in law.support]
    representer_values = [eval_ir(representer, {"Y": point[0]}, law)
                          for point in law.support]
    assert sum((p * value for p, value in zip(law.probs, candidate_values)),
               Fraction()) == 0
    assert sum((p * s * value for p, s, value in
                zip(law.probs, scores, candidate_values)), Fraction()) == sum(
                    (p * s * value for p, s, value in
                     zip(law.probs, scores, representer_values)), Fraction())


@pytest.mark.parametrize("case,expected", [
    ("product_variance", Fraction(2)), ("nested_ratio", Fraction(4, 25)),
])
def test_retained_derivative_matches_exact_source_rate(case, expected, tmp_path):
    law = _law()
    scores = (Fraction(-1), Fraction(0), Fraction(1))
    assert sum((p * s for p, s in zip(law.probs, scores)), Fraction()) == 0
    derived = _compile(case, tmp_path / case, formal=False)
    assert derived.numerical.status == "PASS", derived.to_dict()
    source_rate = _exact_source_rate(case, law, scores)
    assert source_rate == expected
    compiler_rate = sum((p * s * eval_ir(derived.derivative_node, {"Y": point[0]}, law)
                         for point, p, s in zip(law.support, law.probs, scores)), Fraction())
    assert compiler_rate == source_rate
    if case == "nested_ratio":
        wrong = _freeze_mean(derived.derivative_node)
        frozen_rate = sum((p * s * eval_ir(wrong, {"Y": point[0]}, law)
                           for point, p, s in zip(law.support, law.probs, scores)), Fraction())
        assert frozen_rate != source_rate


_LEAN = pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                           reason="REQUIRE_LEAN=1 not set: the kernel checks need the pinned Lean environment")


@_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("case", ["product_variance", "nested_ratio"])
def test_new_composition_public_certificate(case, monkeypatch, tmp_path):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs pinned Lean"
    evidence = tmp_path / case
    _record_runner(monkeypatch, evidence)
    result = _compile(case, tmp_path / "pipeline", formal=True)
    evidence.joinpath("inputs.json").write_text(json.dumps({
        "case": case, "source": spec_record(_spec(case)),
        "candidate_sha": candidate_hash(result.candidate_node),
        "derivative_sha": candidate_hash(result.derivative_node),
        "candidate": result.candidate_node.serialize(),
        "retained_derivative": result.derivative_node.serialize(),
    }, indent=2), encoding="utf-8")
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.route == "expression_target_derivative_full_tangent", result.to_dict()
    assert result.formal.status == "VERIFIED" and result.formal.type_checked, result.to_dict()
    assert result.formal.candidate_bound and result.formal.derivative_bound
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    assert result.proof_scope.functional_derivative_statement_bound
    assert result.proof_scope.symbolic_derivative == "TRUSTED_COMPILER"
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED


@_LEAN
@pytest.mark.slow
def test_wrong_sign_retained_derivative_fails_source_bridge(monkeypatch, tmp_path):
    result = _compile("product_variance", tmp_path / "derive", formal=False)
    wrong = Mul((Const(Fraction(-1)), result.derivative_node))
    wrong_candidate = routes.centred_representer(wrong)
    _assert_centered_for_representer(wrong_candidate, wrong)
    assert candidate_hash(wrong) != candidate_hash(result.derivative_node)
    artifact = routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
        _spec("product_variance"), wrong_candidate, wrong)
    check = _record_runner(monkeypatch, tmp_path / "wrong-sign")
    rejected = _check_artifact(check, artifact, tmp_path / "wrong-sign.lean")
    assert rejected.status == "PROOF_FAILED" and rejected.returncode != 0, rejected.to_dict()
    assert "unsolved goals" in rejected.stdout + rejected.stderr
    assert not rejected.type_checked


@_LEAN
@pytest.mark.slow
def test_altered_source_is_rejected_by_external_binding(monkeypatch, tmp_path):
    original = _spec("product_variance")
    result = _compile("product_variance", tmp_path / "derive", formal=False)
    record = spec_record(original)
    program = record["estimand"]["program"]
    program["body"] = _op("add", program["body"], _const(7))
    changed = ProblemSpec.from_dict(record)
    changed.validate()
    route = routes.ExpressionTargetDerivativeFullTangent()
    honest = route.generate_with_derivative(original, result.candidate_node,
                                            result.derivative_node)
    altered = route.generate_with_derivative(changed, result.candidate_node,
                                             result.derivative_node)
    assert honest.candidate_binding[3] != altered.candidate_binding[3]
    check = _record_runner(monkeypatch, tmp_path / "altered-source")
    # Preserve the original external specification while changing the source
    # declaration. A constant shift keeps the derivative mathematically valid,
    # so only the source binding should reject this substitution.
    attack = replace(altered, expected_type=honest.expected_type,
                     candidate_binding=honest.candidate_binding)
    rejected = _check_artifact(check, attack, tmp_path / "altered-source.lean")
    assert rejected.status in {"PROOF_FAILED", "REJECTED"}, rejected.to_dict()
    assert not rejected.type_checked


@_LEAN
@pytest.mark.slow
def test_changed_moment_fails_bridge_with_its_own_source_binding(monkeypatch, tmp_path):
    original = _spec("product_variance")
    derived = _compile("product_variance", tmp_path / "derive", formal=False)
    record = spec_record(original)
    # Replace a moving P-component of the source.  At the selected law and
    # score the true source rate changes from 2 to 21, while the retained
    # compiler derivative still has score action 2.
    record["estimand"]["program"]["definitions"]["second"] = _moment(3)
    changed = ProblemSpec.from_dict(record)
    changed.validate()
    law = _law()
    scores = (Fraction(-1), Fraction(0), Fraction(1))
    original_rate = _exact_source_rate("product_variance", law, scores)
    mu = sum((p * point[0] for point, p in zip(law.support, law.probs)), Fraction())
    third = sum((p * point[0] ** 3 for point, p in zip(law.support, law.probs)), Fraction())
    dmu = sum((p * s * point[0] for point, p, s in zip(law.support, law.probs, scores)), Fraction())
    dthird = sum((p * s * point[0] ** 3
                  for point, p, s in zip(law.support, law.probs, scores)), Fraction())
    changed_rate = dmu * (third - mu ** 2) + (mu + 2) * (dthird - 2 * mu * dmu)
    assert original_rate == 2 and changed_rate == 21
    artifact = routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
        changed, derived.candidate_node, derived.derivative_node)
    original_artifact = routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
        original, derived.candidate_node, derived.derivative_node)
    assert artifact.candidate_binding[3] != original_artifact.candidate_binding[3]
    assert artifact.candidate_binding[:3] == original_artifact.candidate_binding[:3]
    # Pass the changed source's own external type and all four own bindings.
    # Only a false source-to-retained-derivative bridge can reject this file.
    check = _record_runner(monkeypatch, tmp_path / "changed-moment")
    rejected = _check_artifact(check, artifact, tmp_path / "changed-moment.lean")
    assert rejected.status == "PROOF_FAILED" and rejected.returncode != 0, rejected.to_dict()
    assert not rejected.type_checked


@_LEAN
@pytest.mark.slow
def test_frozen_law_dependent_mean_fails_source_bridge(monkeypatch, tmp_path):
    result = _compile("nested_ratio", tmp_path / "derive", formal=False)
    wrong = _freeze_mean(result.derivative_node)
    wrong_candidate = routes.centred_representer(wrong)
    _assert_centered_for_representer(wrong_candidate, wrong)
    assert candidate_hash(wrong) != candidate_hash(result.derivative_node)
    assert "(E (obs Y))" in result.derivative_node.serialize()
    artifact = routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
        _spec("nested_ratio"), wrong_candidate, wrong)
    check = _record_runner(monkeypatch, tmp_path / "frozen-mean")
    rejected = _check_artifact(check, artifact, tmp_path / "frozen-mean.lean")
    assert rejected.status == "PROOF_FAILED" and rejected.returncode != 0, rejected.to_dict()
    assert "unsolved goals" in rejected.stdout + rejected.stderr
    assert not rejected.type_checked
