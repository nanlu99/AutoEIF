"""Original quotient source and load-bearing domain.

UNAVAILABLE wiring is not a proof. REQUIRE_LEAN=1 controls use the real kernel.
A zero-mean denominator law is unusable numerical evidence; this does not
invalidate a conditional theorem explicitly assuming a nonzero denominator.
"""
import json
import os
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

import pytest
from test_joined_formal_integration import _check_artifact, _record_runner
from test_joined_named_source import _capture_unavailable

from autoeif import pipeline
from autoeif.formal import functional_codegen as FC
from autoeif.formal import routes
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.lean_codegen import lean_expr
from autoeif.formal.runner import STANDARD_AXIOMS
from autoeif.ir import Const, Expectation, Mul, Obs, Pow, candidate_hash
from autoeif.numeric import DiscreteLaw, psi_evaluator
from autoeif.spec import ProblemSpec

ORIGINAL = Path(__file__).resolve().parents[1] / "examples/specs/ratio_of_means.json"
NAMES = [("Y", "Z"), ("W", "A")]


def _spec(names=("Y", "Z")):
    source = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    source["estimand"]["numerator"], source["estimand"]["denominator"] = names
    source["model"]["observation"] = list(names)
    source["model"]["assumptions"] = [
        assumption.replace("E_P[Z]", f"E_P[{names[1]}]")
        for assumption in source["model"]["assumptions"]
    ]
    return ProblemSpec.from_dict(source)


def _law(spec, *, denominator_sign=1):
    return DiscreteLaw(
        spec.model.observation,
        tuple((F(y), F(denominator_sign * z)) for y, z in ((0, 1), (1, 2), (3, 4))),
        (F(1, 6), F(1, 3), F(1, 2)), "ratio source nonuniform control")


def _source_term(spec, measure):
    """Independent original source, without derivative/candidate/proposer inputs."""
    p = spec.estimand.params
    numerator = f"(∫ ω, {lean_expr(Obs(p['numerator']))} ∂({measure}))"
    denominator = f"(∫ ω, {lean_expr(Obs(p['denominator']))} ∂({measure}))"
    return f"({numerator} / {denominator})"


def _nonzero_binder(spec):
    denominator = Expectation(Obs(spec.estimand.params["denominator"]))
    return f"(hden : {lean_expr(denominator)} ≠ 0)"


def _assert_original_contract(spec, contract):
    assert len(contract.bindings) == 4
    assert ".raw =" in contract.bindings[0]
    assert "_root_.innerSL" in contract.bindings[1]
    assert "hRepr" in contract.bindings[2]
    assert _source_term(spec, "Q") in contract.bindings[3]
    expected = contract.expected_type
    assert _source_term(spec, "AutoEIF.PsiDeriv.affinePath P s t") in expected
    assert "HasDerivAt" in expected and "IsEfficientInfluenceFunction" in expected
    assert "IsProbabilityMeasure" in expected and "AbsolutelyContinuous" in expected
    assert "psiFun" not in expected
    assert _nonzero_binder(spec) in expected
    assert expected.index(_nonzero_binder(spec)) < expected.index(
        "Pathwise.IsEfficientInfluenceFunction")
    assert "psiFun" in contract.statement_names


def _derive(spec, tmp_path):
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.derivative_node is not None
    return result


@pytest.mark.parametrize("names", NAMES)
def test_original_ratio_public_source_route_and_four_bindings(monkeypatch, tmp_path, names):
    spec = _spec(names)
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.spec == spec and result.spec.estimand.kind == "ratio_of_means"
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.route == routes.ExpressionTargetDerivativeFullTangent.name, result.to_dict()
    assert result.derivative_sha == candidate_hash(result.derivative_node)
    assert result.candidate_sha == candidate_hash(result.candidate_node)
    contract = routes.target_derivative_contract(spec, result.candidate_node,
                                                 result.derivative_node)
    _assert_original_contract(spec, contract)
    assert seen["expected_type"] == contract.expected_type
    assert tuple(seen["candidate_binding"]) == contract.bindings
    assert tuple(seen["statement_names"]) == contract.statement_names
    assert result.formal.status == "UNAVAILABLE"
    assert result.proof_scope.functional_derivative_lean == "NONE"
    assert not result.proof_scope.functional_derivative_statement_bound
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED


@pytest.mark.parametrize("names", NAMES)
def test_ratio_default_route_and_candidate_stay_unchanged(monkeypatch, tmp_path, names):
    spec = _spec(names)
    derived = _derive(spec, tmp_path / "derive")
    expected_route = routes.select_route(spec, derived.candidate_node).name
    _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path / "default",
                          skip_continuous=True)
    assert result.route == expected_route
    assert result.route != routes.ExpressionTargetDerivativeFullTangent.name
    assert result.derivative_sha == derived.derivative_sha
    assert result.candidate_sha == derived.candidate_sha
    assert not result.proof_scope.functional_derivative_statement_bound


@pytest.mark.parametrize("names", NAMES)
def test_ratio_bridge_never_recovers_a_named_representer(monkeypatch, tmp_path, names):
    def forbidden(*args, **kwargs):
        raise AssertionError("ratio source bridge replaced the frozen derivative")

    monkeypatch.setattr(FC, "_representer_for", forbidden)
    monkeypatch.setattr(routes, "representer_for", forbidden)
    seen = _capture_unavailable(monkeypatch)
    spec = _spec(names)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.route == routes.ExpressionTargetDerivativeFullTangent.name, result.to_dict()
    assert result.formal.status == "UNAVAILABLE" and seen


def test_ratio_missing_compiled_derivative_refuses_without_fallback(monkeypatch, tmp_path):
    spec = _spec()
    derived = _derive(spec, tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("missing ratio derivative was reconstructed")

    monkeypatch.setattr(FC, "_representer_for", forbidden)
    monkeypatch.setattr(routes, "representer_for", forbidden)
    with pytest.raises(ValueError, match="compiled derivative|derivative.*supplied|retained"):
        routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
            spec, derived.candidate_node, None)


def test_ratio_external_source_contract_does_not_read_proposed_source(monkeypatch, tmp_path):
    spec = _spec()
    derived = _derive(spec, tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("external ratio source contract read the proposer")

    for name in ("functional_block_for", "_named_source_block", "_ratio_block"):
        monkeypatch.setattr(FC, name, forbidden)
    contract = routes.target_derivative_contract(spec, derived.candidate_node,
                                                 derived.derivative_node)
    _assert_original_contract(spec, contract)


def test_ratio_zero_mean_denominator_law_is_unusable_not_numerical_evidence(tmp_path):
    spec = _spec()
    law = DiscreteLaw(spec.model.observation, ((F(0), F(-1)), (F(1), F(1))),
                      (F(1, 2), F(1, 2)), "ratio zero mean denominator")
    with pytest.raises(ZeroDivisionError, match=r"E\[denominator\] = 0"):
        psi_evaluator(spec)(law)
    result = pipeline.run(spec, laws=[law], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True, prove_target_derivative=True)
    assert result.numerical.status == "ERROR", result.to_dict()
    assert len(result.numerical.law_skips) == 1
    assert "E[denominator] = 0" in result.numerical.law_skips[0]["reason"]
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert (result.proof_scope is None
            or not result.proof_scope.functional_derivative_statement_bound)


def test_ratio_requires_nonzero_not_positive_denominator():
    spec = _spec()
    assert psi_evaluator(spec)(_law(spec)) == F(11, 17)
    assert psi_evaluator(spec)(_law(spec, denominator_sign=-1)) == F(-11, 17)


@pytest.mark.parametrize("changed_input", ["candidate", "derivative"])
def test_ratio_observation_dependent_inverse_kernel_is_refused(tmp_path, changed_input):
    spec = _spec()
    derived = _derive(spec, tmp_path)
    inverse = Pow(Obs(spec.estimand.params["denominator"]), -1)
    candidate = inverse if changed_input == "candidate" else derived.candidate_node
    derivative = inverse if changed_input == "derivative" else derived.derivative_node
    route = routes.ExpressionTargetDerivativeFullTangent()
    reason = route.compiled_derivative_unsupported_reason(spec, candidate, derivative)
    assert reason
    assert any(word in reason.lower() for word in ("kernel", "denominator", "domain", "negative"))
    with pytest.raises(ValueError):
        route.generate_with_derivative(spec, candidate, derivative)


def test_ratio_removed_nonzero_is_rejected_by_independent_public_contract(monkeypatch, tmp_path):
    generate = routes.ExpressionTargetDerivativeFullTangent.generate_with_derivative
    spec = _spec()

    def weakened(self, *args, **kwargs):
        artifact = generate(self, *args, **kwargs)
        binder = _nonzero_binder(spec)
        assert binder in artifact.expected_type
        return replace(artifact, expected_type=artifact.expected_type.replace(binder, "", 1))

    monkeypatch.setattr(routes.ExpressionTargetDerivativeFullTangent,
                        "generate_with_derivative", weakened)
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.formal is not None, result.to_dict()
    assert result.formal.status == "REJECTED", result.to_dict()
    assert not seen, "a removed source-domain condition reached the runner"
    assert not result.proof_scope.functional_derivative_statement_bound


_REQUIRE_LEAN = pytest.mark.skipif(
    os.environ.get("REQUIRE_LEAN") != "1",
    reason="ratio source kernel controls require the pinned Lean environment",
)


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("names", NAMES)
def test_real_lean_original_ratio_source_derivative_candidate(monkeypatch, tmp_path, names):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    _record_runner(monkeypatch, tmp_path / "evidence")
    spec = _spec(names)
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
    _assert_original_contract(spec, contract)


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("mutation", ["candidate", "derivative", "source_denominator", "nonzero"])
def test_real_lean_ratio_source_binding_mutations_reject(monkeypatch, tmp_path, mutation):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec = _spec()
    derived = _derive(spec, tmp_path / "derive")
    candidate, derivative = derived.candidate_node, derived.derivative_node
    if mutation == "candidate":
        candidate = Mul((Const(F(-1)), candidate))
    elif mutation == "derivative":
        derivative = Mul((Const(F(-1)), derivative))
    artifact = routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
        spec, candidate, derivative)
    if mutation == "source_denominator":
        other = replace(spec, estimand=replace(spec.estimand, params={
            **spec.estimand.params, "denominator": spec.estimand.params["numerator"]}))
        assert psi_evaluator(other)(_law(spec)) != psi_evaluator(spec)(_law(spec))
        wrong = routes.target_derivative_contract(other, candidate, derivative).bindings[3]
        assert wrong != artifact.candidate_binding[3]
        artifact = replace(artifact, candidate_binding=(*artifact.candidate_binding[:3], wrong))
    elif mutation == "nonzero":
        # Mutate the ACTUAL headline assumption, not merely expected metadata.
        # Retain its name so the kernel encounters True where the source
        # quotient/centering proof requires a proof of denominator != 0.
        marker = f"theorem {artifact.theorem_name.rsplit('.', 1)[-1]}"
        before, separator, headline = artifact.source.partition(marker)
        assert separator, "find the actual generated theorem before mutating"
        declaration, proof_marker, after = headline.partition(":= by")
        assert proof_marker and _nonzero_binder(spec) in declaration
        declaration = declaration.replace(_nonzero_binder(spec), "(hden : True)", 1)
        source = before + separator + declaration + proof_marker + after
        assert source != artifact.source
        artifact = replace(artifact, source=source)
    check = _record_runner(monkeypatch, tmp_path / "evidence")
    result = _check_artifact(check, artifact, tmp_path / f"wrong-{mutation}.lean")
    assert result.status in {"PROOF_FAILED", "REJECTED"}, result.to_dict()
