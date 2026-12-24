"""Expression certificates start at a frozen compiler derivative, not a candidate.

Only independent primitive programs are used here. The real-Lean controls are
separate from the ordinary wiring tests; no mocked kernel result is a proof.
"""
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction

import pytest
from _gate_access import checked_derivative_ir

from autoeif import pipeline
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.lean_codegen import lean_lambda
from autoeif.formal.routes import RepresenterFullTangent, select_route
from autoeif.formal.runner import STANDARD_AXIOMS, check_artifact
from autoeif.ir import Add, CondExp, Const, Expectation, Mul, Obs, Pow, candidate_hash
from autoeif.numeric import DiscreteLaw, eval_ir, psi_evaluator
from autoeif.spec import ProblemSpec


def _mean():
    return {"op": "expectation", "body": {"op": "coord", "name": "Y"},
            "over": ["Y"], "law": "P"}


def _spec(body=None, observation=("Y",)):
    if body is None:
        body = {"op": "add", "args": [
            {"op": "mul", "args": [{"op": "const", "value": "3/2"}, _mean()]},
            {"op": "const", "value": 2}]}
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": body}},
        "model": {"kind": "nonparametric", "observation": list(observation)}})


def _phi():
    # Handwritten independently of the DSL compiler: Ψ = 3 E[Y]/2 + 2.
    return Add((Mul((Const(Fraction(3, 2)), Obs("Y"))),
                Mul((Const(Fraction(-3, 2)), Expectation(Obs("Y"))))))


def _law():
    return DiscreteLaw(("Y",), ((Fraction(1),), (Fraction(3),)),
                       (Fraction(1, 4), Fraction(3, 4)))


def _route(spec=None, candidate=None):
    route = select_route(spec or _spec(), candidate or _phi())
    assert route is not None, "expression primitives have no compiled-representer adapter"
    assert route.name == "expression_representer_full_tangent"
    assert route.takes_compiled_derivative
    return route


def test_compiler_derivative_is_frozen_before_candidate_override(tmp_path):
    spec, law = _spec(), _law()
    good = pipeline.run(spec, artifact_dir=tmp_path / "good", laws=[law],
                        skip_formal=True, skip_continuous=True)
    assert good.numerical.status == "PASS", good.to_dict()
    assert psi_evaluator(spec)(law) == Fraction(23, 4)
    assert good.derivative_node is not None, "compiler derivative was not retained"
    assert good.derivative_sha == candidate_hash(good.derivative_node)
    assert good.to_dict()["compiled_derivative"]["sha256"] == good.derivative_sha
    for (y,), expected in zip(law.support, (Fraction(-9, 4), Fraction(3, 4))):
        assert eval_ir(good.derivative_node, {"Y": y}, law) == expected
    with pytest.raises((FrozenInstanceError, AttributeError)):
        good.derivative_node.args = ()

    bad = pipeline.run(spec, artifact_dir=tmp_path / "bad", laws=[law],
                       candidate_override=Mul((Const(Fraction(-1)), _phi())),
                       skip_formal=True, skip_continuous=True)
    assert bad.candidate_sha != good.candidate_sha
    assert bad.derivative_sha == good.derivative_sha
    # The refuted override is withheld; its retained derivative is unchanged.
    assert checked_derivative_ir(bad) == good.derivative_ir
    assert bad.numerical.status == "FAIL", bad.to_dict()
    assert bad.numerical.max_mean_zero_error == 0


def test_candidate_and_derivative_have_independent_external_bindings():
    spec, h = _spec(), _phi()
    route = _route(spec, h)
    good = route.generate_with_derivative(spec, h, h)
    mutant = Mul((Const(Fraction(-1)), h))
    bad = route.generate_with_derivative(spec, mutant, h)
    assert len(good.candidate_binding) == 3
    assert all(good.candidate_binding)
    assert lean_lambda(h) in good.candidate_binding[0]
    assert lean_lambda(mutant) in bad.candidate_binding[0]
    assert good.candidate_binding[0] != bad.candidate_binding[0]
    assert good.candidate_binding[1:] == bad.candidate_binding[1:]
    assert "_root_.innerSL" in good.candidate_binding[1]
    assert lean_lambda(h) in good.candidate_binding[2]
    assert good.scope.functional_derivative_lean == "NONE"
    assert good.scope.candidate_representation == "PROVED"
    assert good.scope.candidate_membership == "PROVED"
    assert "psiFun" not in good.source


def test_candidate_only_coordinate_uses_the_same_binding_layout():
    spec, h = _spec(observation=("Y", "Z")), _phi()
    candidate = Add((h, Obs("Z")))
    artifact = _route(spec, candidate).generate_with_derivative(spec, candidate, h)
    assert "(Y Z : Ω → ℝ)" in artifact.expected_type
    assert all("(Y Z : Ω → ℝ)" in equation for equation in artifact.candidate_binding)
    assert "hRepr P Y Z" in artifact.candidate_binding[2]


def test_missing_derivative_cannot_fall_back_to_candidate():
    spec, h = _spec(), _phi()
    route = _route(spec, h)
    with pytest.raises(ValueError, match="compiled derivative"):
        route.generate_with_derivative(spec, h, None)
    with pytest.raises(ValueError, match="compiled derivative"):
        route.generate(spec, h)


def test_pipeline_missing_derivative_is_an_honest_refusal(monkeypatch, tmp_path):
    build = pipeline._build_and_derive

    def missing(spec):
        raw, nuisances, params, result = build(spec)
        result.compiled_derivative = None
        return raw, nuisances, params, result

    monkeypatch.setattr(pipeline, "_build_and_derive", missing)
    result = pipeline.run(_spec(), artifact_dir=tmp_path, laws=[_law()],
                          skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.formal is None
    assert "compiled derivative" in result.route_unsupported_reason
    assert result.verdict is not pipeline.Verdict.FORMALLY_VERIFIED


@pytest.mark.parametrize("body, reason", [
    ({"op": "div", "args": [_mean(), _mean()]}, "division"),
    ({"op": "pow", "base": _mean(), "power": -1}, "negative"),
    ({"op": "expectation", "body": {
        "op": "conditional_expectation", "body": {"op": "coord", "name": "Y"},
        "given": ["Y"], "law": "P"}, "over": ["Y"], "law": "P"}, "conditional"),
])
def test_unsimplified_target_controls_formal_admission(body, reason):
    route = _route()
    spec = _spec(body)
    # In particular m/m may simplify away its domain; do not inspect only h.
    assert not route.applies(spec, Const(Fraction(0)))
    assert reason in route.why_not(spec, Const(Fraction(0))).lower()


@pytest.mark.parametrize("unsupported", [
    CondExp(Obs("Y"), ("Y",)), Pow(Expectation(Obs("Y")), -1),
])
def test_unsupported_compiled_ir_is_refused_before_rendering(unsupported):
    spec, h = _spec(), _phi()
    route = _route(spec, h)
    with pytest.raises(ValueError, match="compiled derivative"):
        route.generate_with_derivative(spec, h, unsupported)


def test_adapter_does_not_reclassify_named_mean_route():
    named = ProblemSpec.from_dict({"estimand": {"kind": "mean", "of": "Y"},
                                   "model": {"kind": "nonparametric", "observation": ["Y"]}})
    h = Obs("Y")
    candidate = Add((h, Mul((Const(Fraction(-1)), Expectation(h)))))
    route = select_route(named, candidate)
    assert type(route) is RepresenterFullTangent
    assert route.generate(named, candidate) == RepresenterFullTangent().generate(named, candidate)
    assert not _route().applies(named, candidate)


lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here")


@lean_available
def test_real_lean_arithmetic_and_sign_mutation(tmp_path):
    spec, law = _spec(), _law()
    good = pipeline.run(spec, artifact_dir=tmp_path / "good", laws=[law],
                        skip_continuous=True)
    assert good.verdict is pipeline.Verdict.FORMALLY_VERIFIED, good.to_dict()
    assert good.formal.candidate_bound and good.formal.derivative_bound
    assert set(good.formal.axioms) <= STANDARD_AXIOMS
    assert good.proof_scope.functional_derivative_lean == "NONE"
    bad = pipeline.run(spec, artifact_dir=tmp_path / "bad", laws=[law],
                       candidate_override=Mul((Const(Fraction(-1)), _phi())),
                       skip_continuous=True)
    assert bad.derivative_sha == good.derivative_sha
    assert bad.candidate_sha != good.candidate_sha
    assert bad.route == good.route
    assert bad.numerical.status == "FAIL"
    assert bad.formal is not None
    assert bad.formal.status == "PROOF_FAILED", bad.formal.to_dict()
    assert bad.formal.returncode != 0


def _check(artifact, path):
    return check_artifact(
        artifact.source, artifact.theorem_name, path,
        expected_type=artifact.expected_type, candidate_binding=artifact.candidate_binding,
        required_modules=("StatLean.AsymptoticStatistics.Core.EIF",),
        prelude_pins=artifact.prelude_pins)


@lean_available
def test_h_plus_seven_artifact_cannot_rebind_frozen_derivative(tmp_path):
    spec, h = _spec(), _phi()
    route = _route(spec, h)
    honest = route.generate_with_derivative(spec, h, h)
    shifted = route.generate_with_derivative(spec, h, Add((*h.args, Const(Fraction(7)))))
    # A shifted representer has the SAME centered candidate and score action.
    # Prove it really compiles before testing the external exact-IR binding.
    for label, artifact in (("honest", honest), ("shifted_control", shifted)):
        checked = _check(artifact, tmp_path / label / "certificate.lean")
        assert checked.status == "VERIFIED", checked.to_dict()
        assert checked.candidate_bound and checked.derivative_bound
    assert honest.source != shifted.source
    assert honest.candidate_sha == shifted.candidate_sha
    assert honest.candidate_binding[2] != shifted.candidate_binding[2]
    attack = replace(shifted, candidate_binding=(
        shifted.candidate_binding[0], shifted.candidate_binding[1], honest.candidate_binding[2]))
    rejected = _check(attack, tmp_path / "attack" / "certificate.lean")
    assert rejected.status == "REJECTED", rejected.to_dict()
    assert "BINDS-ERROR" in rejected.reason, rejected.to_dict()
