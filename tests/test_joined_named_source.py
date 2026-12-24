"""Original named sources, not candidate-to-target conversion.

Wiring tests deliberately return UNAVAILABLE. Only REQUIRE_LEAN=1 controls
exercise the real kernel; generating a stronger statement is not a proof.
"""
import json
import os
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import pytest

from autoeif import pipeline
from autoeif.formal import functional_codegen as FC
from autoeif.formal import routes
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.lean_codegen import lean_expr
from autoeif.formal.runner import STANDARD_AXIOMS, LeanResult
from autoeif.ir import Const, Mul, Obs, Pow, candidate_hash
from autoeif.numeric import DiscreteLaw
from autoeif.spec import ProblemSpec

REPO = Path(__file__).resolve().parents[1]
ORIGINALS = {
    "A02": "examples/specs/nonparametric_mean.json",
    "A03": "examples/specs/second_moment.json",
    "A04": "benchmarks/literature_eif/specs/json/third_moment.json",
    "A05": "examples/specs/variance.json",
    "A06": "examples/specs/covariance.json",
}


def _spec(case):
    return ProblemSpec.from_dict(json.loads((REPO / ORIGINALS[case]).read_text(encoding="utf-8")))


def _law(spec):
    points = tuple(product((F(0), F(1), F(3)), repeat=len(spec.model.observation)))
    total = sum(range(1, len(points) + 1))
    return DiscreteLaw(spec.model.observation, points,
                       tuple(F(i, total) for i in range(1, len(points) + 1)),
                       "named-source nonuniform control")


def _reversed_covariance_spec(first, second):
    """Independent named input whose source order opposes canonical IR order."""
    assert first > second
    return ProblemSpec.from_dict({
        "estimand": {"kind": "covariance", "of": first, "other": second},
        "model": {"kind": "nonparametric", "observation": [first, second]},
    })


def _original_term(spec, measure):
    """Independent literal source contract, including centered original forms.

    Fixed-kernel IR rendering supplies notation only. No proposed source block,
    compiler derivative, candidate or reference EIF is an input.
    """
    p = spec.estimand.params
    name = p["of"]
    if spec.estimand.kind in ("mean", "moment"):
        kernel = Obs(name)
        if spec.estimand.kind == "moment":
            kernel = Pow(kernel, p["power"])
        return f"(∫ ω, {lean_expr(kernel)} ∂({measure}))"
    left = f"({name} ω - (∫ ω', {name} ω' ∂({measure})))"
    if spec.estimand.kind == "variance":
        body = f"{left} ^ 2"
    else:
        assert spec.estimand.kind == "covariance"
        other = p["other"]
        body = f"{left} * ({other} ω - (∫ ω', {other} ω' ∂({measure})))"
    return f"(∫ ω, {body} ∂({measure}))"


def _capture_unavailable(monkeypatch):
    seen = {}

    def unavailable(source, theorem, path, **kwargs):
        seen.update(source=source, theorem=theorem, path=path, **kwargs)
        return LeanResult(status="UNAVAILABLE", theorem=theorem,
                          reason="named source wiring only; no kernel run")

    monkeypatch.setattr(pipeline, "check_artifact", unavailable)
    return seen


def _derive(case, tmp_path):
    spec = _spec(case)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.derivative_node is not None
    return spec, result


def _assert_original_contract(spec, expected, bindings):
    assert len(bindings) == 4
    assert ".raw =" in bindings[0]
    assert "_root_.innerSL" in bindings[1]
    assert "hRepr" in bindings[2]
    assert "psiFun" in bindings[3]
    assert _original_term(spec, "Q") in bindings[3]
    assert _original_term(spec, "AutoEIF.PsiDeriv.affinePath P s t") in expected
    assert "HasDerivAt" in expected and "IsEfficientInfluenceFunction" in expected
    assert "IsProbabilityMeasure" in expected and "AbsolutelyContinuous" in expected
    assert "psiFun" not in expected, "external headline must expand the ORIGINAL source"


@pytest.mark.parametrize("case", ORIGINALS)
def test_original_named_public_source_route_and_four_bindings(monkeypatch, tmp_path, case):
    seen = _capture_unavailable(monkeypatch)
    spec = _spec(case)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.spec == spec and result.spec.estimand.kind != "expression"
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.route == routes.ExpressionTargetDerivativeFullTangent.name, result.to_dict()
    assert result.derivative_sha == candidate_hash(result.derivative_node)
    assert result.candidate_sha == candidate_hash(result.candidate_node)
    contract = routes.target_derivative_contract(spec, result.candidate_node,
                                                 result.derivative_node)
    assert seen["expected_type"] == contract.expected_type
    assert tuple(seen["candidate_binding"]) == contract.bindings
    assert tuple(seen["statement_names"]) == contract.statement_names
    _assert_original_contract(spec, contract.expected_type, contract.bindings)
    assert result.formal.status == "UNAVAILABLE"
    assert result.proof_scope.functional_derivative_lean == "NONE"
    assert not result.proof_scope.functional_derivative_statement_bound
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED


@pytest.mark.parametrize("case", ORIGINALS)
def test_named_default_route_and_candidate_stay_unchanged(monkeypatch, tmp_path, case):
    spec, derived = _derive(case, tmp_path / "derive")
    expected_route = routes.select_route(spec, derived.candidate_node).name
    _capture_unavailable(monkeypatch)
    default = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path / "default",
                           skip_continuous=True)
    assert default.route == expected_route
    assert default.route != routes.ExpressionTargetDerivativeFullTangent.name
    assert default.candidate_sha == derived.candidate_sha
    assert default.derivative_sha == derived.derivative_sha
    assert not default.proof_scope.functional_derivative_statement_bound


@pytest.mark.parametrize("names", [("Z", "Y"), ("W", "A")])
def test_reversed_covariance_source_order_and_names_stay_bound(monkeypatch, tmp_path, names):
    spec = _reversed_covariance_spec(*names)
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.spec == spec and result.numerical.status == "PASS", result.to_dict()
    assert result.route == routes.ExpressionTargetDerivativeFullTangent.name, result.to_dict()
    contract = routes.target_derivative_contract(spec, result.candidate_node,
                                                 result.derivative_node)
    _assert_original_contract(spec, contract.expected_type, contract.bindings)
    assert tuple(seen["candidate_binding"]) == contract.bindings
    assert seen["expected_type"] == contract.expected_type
    assert result.formal.status == "UNAVAILABLE"
    assert not result.proof_scope.functional_derivative_statement_bound


@pytest.mark.parametrize("case", ["A02", "A05", "A06"])
def test_named_stronger_bridge_never_recovers_derivative_from_named_representer(
        monkeypatch, tmp_path, case):
    def forbidden(*args, **kwargs):
        raise AssertionError("named representer fallback replaced actual compiler derivative")

    monkeypatch.setattr(FC, "_representer_for", forbidden)
    monkeypatch.setattr(routes, "representer_for", forbidden)
    seen = _capture_unavailable(monkeypatch)
    spec = _spec(case)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.route == routes.ExpressionTargetDerivativeFullTangent.name, result.to_dict()
    assert result.formal.status == "UNAVAILABLE" and seen


def test_named_external_source_contract_does_not_read_proposed_source(monkeypatch, tmp_path):
    spec, derived = _derive("A05", tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("external source contract read the proof proposer")

    for name in ("functional_block_for", "_linear_source", "_polynomial_block"):
        monkeypatch.setattr(FC, name, forbidden)
    contract = routes.target_derivative_contract(spec, derived.candidate_node,
                                                 derived.derivative_node)
    _assert_original_contract(spec, contract.expected_type, contract.bindings)


def test_missing_compiled_derivative_refuses_without_named_fallback(monkeypatch, tmp_path):
    spec, derived = _derive("A05", tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("missing derivative was reconstructed from named representer")

    monkeypatch.setattr(FC, "_representer_for", forbidden)
    monkeypatch.setattr(routes, "representer_for", forbidden)
    with pytest.raises(ValueError, match="compiled derivative|derivative.*supplied|retained"):
        routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
            spec, derived.candidate_node, None)


@pytest.mark.parametrize("case", ["A05", "A06"])
def test_centered_source_and_moment_normalization_are_not_equal_for_arbitrary_measures(case):
    # This control distinguishes the exact centered source from its probability-
    # normalized moment polynomial. It does not prove the normalization lemma.
    points = ((F(0), F(1)), (F(2), F(3)))
    for mass in (F(1), F(2)):
        weights = (mass / 2, mass / 2)
        mu = sum(w * y for w, (y, _) in zip(weights, points))
        nu = sum(w * z for w, (_, z) in zip(weights, points))
        if case == "A05":
            original = sum(w * (y - mu) ** 2 for w, (y, _) in zip(weights, points))
            normalized = sum(w * y ** 2 for w, (y, _) in zip(weights, points)) - mu ** 2
        else:
            original = sum(w * (y - mu) * (z - nu) for w, (y, z) in zip(weights, points))
            normalized = sum(w * y * z for w, (y, z) in zip(weights, points)) - mu * nu
        assert (original == normalized) is (mass == 1)


def test_removed_stronger_source_clause_is_rejected_by_public_contract(monkeypatch, tmp_path):
    generate = routes.ExpressionTargetDerivativeFullTangent.generate_with_derivative

    def weakened(self, *args, **kwargs):
        artifact = generate(self, *args, **kwargs)
        assert " ∧\n" in artifact.expected_type
        return replace(artifact, expected_type=artifact.expected_type.split(" ∧\n", 1)[0],
                       candidate_binding=artifact.candidate_binding[:3], statement_names=())

    monkeypatch.setattr(routes.ExpressionTargetDerivativeFullTangent,
                        "generate_with_derivative", weakened)
    seen = _capture_unavailable(monkeypatch)
    spec = _spec("A05")
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.formal is not None, result.to_dict()
    assert result.formal.status == "REJECTED", result.to_dict()
    assert not seen, "weakened external statement reached the runner"
    assert not result.proof_scope.functional_derivative_statement_bound
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED


_REQUIRE_LEAN = pytest.mark.skipif(
    os.environ.get("REQUIRE_LEAN") != "1",
    reason="named source kernel checks require the pinned Lean environment",
)


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("case", ORIGINALS)
def test_real_lean_original_named_source_derivative_candidate(monkeypatch, tmp_path, case):
    from test_joined_formal_integration import _record_runner

    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    _record_runner(monkeypatch, tmp_path / "evidence")
    spec = _spec(case)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED, result.to_dict()
    assert result.formal.status == "VERIFIED" and result.formal.type_checked
    assert result.formal.candidate_bound and result.formal.derivative_bound
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    assert result.proof_scope.functional_derivative_lean == "PROVED_BOUNDED_SCORE_PATH_CLASS"
    assert result.proof_scope.functional_derivative_statement_bound
    contract = routes.target_derivative_contract(spec, result.candidate_node,
                                                 result.derivative_node)
    _assert_original_contract(spec, contract.expected_type, contract.bindings)


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("names", [("Z", "Y"), ("W", "A")])
def test_real_lean_reversed_covariance_source_order_and_names(monkeypatch, tmp_path, names):
    from test_joined_formal_integration import _record_runner

    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    _record_runner(monkeypatch, tmp_path / "evidence")
    spec = _reversed_covariance_spec(*names)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED, result.to_dict()
    assert result.formal.status == "VERIFIED" and result.formal.type_checked
    assert result.formal.candidate_bound and result.formal.derivative_bound
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    assert result.proof_scope.functional_derivative_lean == "PROVED_BOUNDED_SCORE_PATH_CLASS"
    assert result.proof_scope.functional_derivative_statement_bound
    contract = routes.target_derivative_contract(spec, result.candidate_node,
                                                 result.derivative_node)
    _assert_original_contract(spec, contract.expected_type, contract.bindings)


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("mutation", ["candidate", "derivative", "original_source"])
def test_real_lean_named_source_binding_mutations_reject(monkeypatch, tmp_path, mutation):
    from test_joined_formal_integration import _check_artifact, _record_runner

    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec, derived = _derive("A03", tmp_path / "derive")
    candidate, derivative = derived.candidate_node, derived.derivative_node
    if mutation == "candidate":
        candidate = Mul((Const(F(-1)), candidate))
    elif mutation == "derivative":
        derivative = Mul((Const(F(-1)), derivative))
    artifact = routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
        spec, candidate, derivative)
    if mutation == "original_source":
        other = _spec("A04")
        contract = routes.target_derivative_contract(other, candidate, derivative)
        assert artifact.candidate_binding[3] != contract.bindings[3]
        artifact = replace(artifact, candidate_binding=(
            *artifact.candidate_binding[:3], contract.bindings[3]))
    check = _record_runner(monkeypatch, tmp_path / "evidence")
    result = _check_artifact(check, artifact, tmp_path / f"wrong-{mutation}.lean")
    assert result.status in {"PROOF_FAILED", "REJECTED"}, result.to_dict()
