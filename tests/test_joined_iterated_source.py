"""Original nested source, without a mean substitution.

Exact finite-law controls recompute conditional means independently. Wiring
returns UNAVAILABLE; only REQUIRE_LEAN=1 controls exercise the real kernel.
Changing conditioning alone is not asserted to change the tower functional.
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
from autoeif.formal.runner import STANDARD_AXIOMS
from autoeif.ir import Const, Mul, candidate_hash
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.spec import ProblemSpec

ORIGINAL = Path(__file__).resolve().parents[1] / "examples/specs/iterated_mean.json"
NAMES = [("Y", "Z"), ("W", "A")]
POINTS = tuple((F(y), F(z)) for y, z in ((0, 0), (2, 0), (1, 1), (5, 1)))
WEIGHTS = (F(1, 4),) * 4
SCORES = (F(-1), F(1), F(-2), F(2))


def _spec(names=("Y", "Z")):
    source = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    source["estimand"]["of"], source["estimand"]["given"] = names
    source["model"]["observation"] = list(names)
    return ProblemSpec.from_dict(source)


def _law(spec):
    return DiscreteLaw(spec.model.observation, POINTS, WEIGHTS,
                       "iterated source with nonconstant conditional means")


def _conditional_means(points, weights):
    """Independent sums over atoms; no compiler, refolder, or candidate input."""
    masses, totals = {}, {}
    for (y, z), weight in zip(points, weights):
        masses[z] = masses.get(z, F(0)) + weight
        totals[z] = totals.get(z, F(0)) + weight * y
    assert all(mass > 0 for mass in masses.values())
    return {z: totals[z] / masses[z] for z in masses}


def _nested_value(points, weights):
    conditional = _conditional_means(points, weights)
    return sum((weight * conditional[z] for (_, z), weight in zip(points, weights)), F(0))


def _source_term(spec, measure, *, scale=1):
    """Original nested source, rendered independently of proposed proof strings.

    The scale option is a false-binding mutation of a Lean term, not a claim
    that the named input grammar has a scaled-outcome field.
    """
    outcome = spec.estimand.params["of"]
    (given,) = spec.estimand.params["given"]
    body = f"({outcome} ω')" if scale == 1 else f"(({scale} : ℝ) * ({outcome} ω'))"
    sigma = f"(MeasurableSpace.comap {given} (inferInstance : MeasurableSpace ℝ))"
    return f"(∫ ω, ((({measure})[fun ω' => {body} | {sigma}]) ω) ∂({measure}))"


def _assert_original_contract(spec, contract):
    assert len(contract.bindings) == 4
    assert ".raw =" in contract.bindings[0]
    assert "_root_.innerSL" in contract.bindings[1]
    assert "hRepr" in contract.bindings[2]
    assert _source_term(spec, "Q") in contract.bindings[3]
    expected = contract.expected_type
    assert _source_term(spec, "AutoEIF.PsiDeriv.affinePath P s t") in expected
    assert "psiFun" not in expected
    assert "HasDerivAt" in expected and "IsEfficientInfluenceFunction" in expected
    assert "IsProbabilityMeasure" in expected and "AbsolutelyContinuous" in expected
    (given,) = spec.estimand.params["given"]
    assert f"Measurable {given}" in expected
    outcome = spec.estimand.params["of"]
    assert f"Integrable (fun ω => ({outcome} ω)) P" in expected
    assert f"Integrable (fun ω => ({outcome} ω) * s ω) P" in expected
    assert "MemLp (hRepr" in expected and "∫ ω, s ω ∂P = 0" in expected
    assert "psiFun" in contract.statement_names


def _derive(spec, tmp_path):
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.derivative_node is not None
    return result


@pytest.mark.parametrize("names", NAMES)
def test_original_iterated_public_source_and_four_bindings(monkeypatch, tmp_path, names):
    spec = _spec(names)
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.spec == spec and result.spec.estimand.kind == "iterated_mean"
    assert result.spec.estimand.params["given"] == (names[1],)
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


def test_iterated_exact_recomputed_oracle_and_unchanged_default(monkeypatch, tmp_path):
    conditional = _conditional_means(POINTS, WEIGHTS)
    assert conditional == {F(0): F(1), F(1): F(3)}
    baseline = _nested_value(POINTS, WEIGHTS)
    assert baseline == F(2)
    assert sum((p * s for p, s in zip(WEIGHTS, SCORES)), F(0)) == 0
    step = F(1, 8)
    assert step < F(1, 2)  # scores bounded by 2: positive legal local tilts
    values, frozen = {}, {}
    for t in (-step, step):
        weights = tuple(p * (1 + t * s) for p, s in zip(WEIGHTS, SCORES))
        assert all(p > 0 for p in weights) and sum(weights) == 1
        values[t] = _nested_value(POINTS, weights)
        frozen[t] = sum((p * conditional[z] for (_, z), p in zip(POINTS, weights)), F(0))
    assert (values[step] - values[-step]) / (2 * step) == F(5, 2)
    assert (frozen[step] - frozen[-step]) / (2 * step) == 0
    spec = _spec()
    derived = _derive(spec, tmp_path / "derive")
    expected_route = routes.select_route(spec, derived.candidate_node).name
    _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path / "default",
                          skip_continuous=True)
    assert result.route == expected_route
    assert result.route != routes.ExpressionTargetDerivativeFullTangent.name
    assert result.candidate_sha == derived.candidate_sha
    assert result.derivative_sha == derived.derivative_sha
    assert not result.proof_scope.functional_derivative_statement_bound
    action = sum((p * s * eval_ir(result.candidate_node, {"Y": y, "Z": z}, _law(spec))
                  for (y, z), p, s in zip(POINTS, WEIGHTS, SCORES)), F(0))
    assert action == F(5, 2)  # candidate is checked against, never used as, the target oracle


def test_iterated_no_named_fallback_and_missing_derivative_refuses(monkeypatch, tmp_path):
    spec = _spec()
    derived = _derive(spec, tmp_path / "derive")

    def forbidden(*args, **kwargs):
        raise AssertionError("iterated source bridge replaced the retained compiler derivative")

    monkeypatch.setattr(FC, "_representer_for", forbidden)
    monkeypatch.setattr(routes, "representer_for", forbidden)
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path / "strong",
                          skip_continuous=True, prove_target_derivative=True)
    assert result.route == routes.ExpressionTargetDerivativeFullTangent.name, result.to_dict()
    assert result.formal.status == "UNAVAILABLE" and seen
    with pytest.raises(ValueError, match="compiled derivative|derivative.*supplied|retained"):
        routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
            spec, derived.candidate_node, None)


def test_iterated_independent_contract_and_removed_source_clause(monkeypatch, tmp_path):
    spec = _spec()
    derived = _derive(spec, tmp_path / "derive")

    def forbidden(*args, **kwargs):
        raise AssertionError("external iterated source statement read the proof proposer")

    with monkeypatch.context() as local:
        for name in ("functional_block_for", "_named_source_block", "_iterated_block"):
            local.setattr(FC, name, forbidden)
        contract = routes.target_derivative_contract(spec, derived.candidate_node,
                                                     derived.derivative_node)
        _assert_original_contract(spec, contract)
    generate = routes.ExpressionTargetDerivativeFullTangent.generate_with_derivative

    def weakened(self, *args, **kwargs):
        artifact = generate(self, *args, **kwargs)
        assert " ∧\n" in artifact.expected_type
        return replace(artifact, expected_type=artifact.expected_type.split(" ∧\n", 1)[0],
                       candidate_binding=artifact.candidate_binding[:3], statement_names=())

    monkeypatch.setattr(routes.ExpressionTargetDerivativeFullTangent,
                        "generate_with_derivative", weakened)
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path / "weakened",
                          skip_continuous=True, prove_target_derivative=True)
    assert result.formal is not None, result.to_dict()
    assert result.formal.status == "REJECTED", result.to_dict()
    assert not seen
    assert not result.proof_scope.functional_derivative_statement_bound


_REQUIRE_LEAN = pytest.mark.skipif(
    os.environ.get("REQUIRE_LEAN") != "1",
    reason="iterated source kernel controls require the pinned Lean environment",
)


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("names", NAMES)
def test_real_lean_original_iterated_source_derivative_candidate(monkeypatch, tmp_path, names):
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
@pytest.mark.parametrize("mutation", ["candidate", "derivative", "source_outcome"])
def test_real_lean_iterated_source_binding_mutations_reject(monkeypatch, tmp_path, mutation):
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
    if mutation == "source_outcome":
        # A genuinely different functional, not merely another conditioning
        # sigma-field with the same scalar tower value. The target oracle below
        # is still independent of the compiler/candidate/refolder.
        scaled = tuple((2 * y, z) for y, z in POINTS)
        assert _nested_value(scaled, WEIGHTS) == 2 * _nested_value(POINTS, WEIGHTS) != 0
        coord = " ".join(sorted(spec.model.observation))
        wrong = (f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (Q : Measure Ω) ({coord} : Ω → ℝ),\n"
                 f"  psiFun Q {coord} = {_source_term(spec, 'Q', scale=2)}")
        assert wrong != artifact.candidate_binding[3]
        artifact = replace(artifact, candidate_binding=(*artifact.candidate_binding[:3], wrong))
    check = _record_runner(monkeypatch, tmp_path / "evidence")
    result = _check_artifact(check, artifact, tmp_path / f"wrong-{mutation}.lean")
    assert result.status in {"PROOF_FAILED", "REJECTED"}, result.to_dict()
