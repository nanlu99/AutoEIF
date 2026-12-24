"""Original fixed-threshold CDF source through the public route.

Wiring controls return UNAVAILABLE, never a proof. Only REQUIRE_LEAN=1
controls call the real kernel. The atom control distinguishes closed, strict,
and half-valued thresholds without a continuity or density assumption.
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
from autoeif.ir import Add, Const, Mul, Obs, Step, StrictStep, candidate_hash
from autoeif.numeric import DiscreteLaw, eval_ir, psi_evaluator
from autoeif.spec import ProblemSpec

ORIGINAL = Path(__file__).resolve().parents[1] / "examples/specs/cdf_at_point.json"


def _spec(coord="Y"):
    source = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    source["estimand"]["of"] = coord
    source["model"]["observation"] = [coord]
    return ProblemSpec.from_dict(source)


def _law(spec):
    q = spec.estimand.params["at"]
    return DiscreteLaw(spec.model.observation, ((q - 1,), (q,), (q + 1,)),
                       (F(1, 6), F(1, 3), F(1, 2)), "CDF closed-threshold atom control")


def _source_term(spec, measure, *, closed=True):
    """Read only original named fields; arithmetic rendering supplies notation."""
    p = spec.estimand.params
    argument = Add((Const(p["at"]), Mul((Const(F(-1)), Obs(p["of"])))))
    kernel = Step(argument) if closed else StrictStep(argument)
    return f"(∫ ω, {lean_expr(kernel)} ∂({measure}))"


def _assert_original_contract(spec, contract):
    assert len(contract.bindings) == 4
    assert ".raw =" in contract.bindings[0]
    assert "_root_.innerSL" in contract.bindings[1]
    assert "hRepr" in contract.bindings[2]
    assert _source_term(spec, "Q") in contract.bindings[3]
    assert _source_term(spec, "Q", closed=False) not in contract.bindings[3]
    expected = contract.expected_type
    assert _source_term(spec, "AutoEIF.PsiDeriv.affinePath P s t") in expected
    assert "HasDerivAt" in expected and "IsEfficientInfluenceFunction" in expected
    assert "IsProbabilityMeasure" in expected and "AbsolutelyContinuous" in expected
    assert "psiFun" not in expected, "the external type must expand the original CDF"
    assert "psiFun" in contract.statement_names


def _derive(spec, tmp_path):
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.derivative_node is not None
    return result


@pytest.mark.parametrize("coord", ["Y", "W"])
def test_original_cdf_public_source_route_and_four_bindings(monkeypatch, tmp_path, coord):
    spec = _spec(coord)
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.spec == spec and result.spec.estimand.kind == "cdf"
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
    assert "density" not in " ".join(map(str, result.assumptions)).lower()


@pytest.mark.parametrize("coord", ["Y", "W"])
def test_cdf_default_route_and_candidate_stay_unchanged(monkeypatch, tmp_path, coord):
    spec = _spec(coord)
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


@pytest.mark.parametrize("coord", ["Y", "W"])
def test_cdf_source_bridge_never_recovers_a_named_representer(monkeypatch, tmp_path, coord):
    def forbidden(*args, **kwargs):
        raise AssertionError("CDF source bridge replaced the frozen derivative")

    monkeypatch.setattr(FC, "_representer_for", forbidden)
    monkeypatch.setattr(routes, "representer_for", forbidden)
    seen = _capture_unavailable(monkeypatch)
    spec = _spec(coord)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.route == routes.ExpressionTargetDerivativeFullTangent.name, result.to_dict()
    assert result.formal.status == "UNAVAILABLE" and seen


def test_cdf_missing_compiled_derivative_refuses_without_fallback(monkeypatch, tmp_path):
    spec = _spec()
    derived = _derive(spec, tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("missing CDF derivative was reconstructed")

    monkeypatch.setattr(FC, "_representer_for", forbidden)
    monkeypatch.setattr(routes, "representer_for", forbidden)
    with pytest.raises(ValueError, match="compiled derivative|derivative.*supplied|retained"):
        routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
            spec, derived.candidate_node, None)


def test_cdf_external_source_contract_does_not_read_proposed_source(monkeypatch, tmp_path):
    spec = _spec()
    derived = _derive(spec, tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("external CDF source contract read the proposer")

    for name in ("functional_block_for", "_named_source_block", "_linear_source"):
        monkeypatch.setattr(FC, name, forbidden)
    contract = routes.target_derivative_contract(spec, derived.candidate_node,
                                                 derived.derivative_node)
    _assert_original_contract(spec, contract)


def test_cdf_exact_atom_distinguishes_closed_strict_and_half_thresholds(tmp_path):
    spec = _spec()
    law = _law(spec)
    q = spec.estimand.params["at"]
    assert q == F(1, 2), "control must retain the original A08 exact threshold"
    closed = sum(p for (y,), p in zip(law.support, law.probs) if y <= q)
    strict = sum(p for (y,), p in zip(law.support, law.probs) if y < q)
    atom = sum(p for (y,), p in zip(law.support, law.probs) if y == q)
    assert (closed, strict, strict + atom / 2) == (F(1, 2), F(1, 6), F(1, 3))
    assert psi_evaluator(spec)(law) == closed
    result = _derive(spec, tmp_path)
    for (y,), _ in zip(law.support, law.probs):
        assert eval_ir(result.candidate_node, {"Y": y}, law) == F(y <= q) - closed


def test_cdf_removed_source_clause_is_rejected_before_runner(monkeypatch, tmp_path):
    generate = routes.ExpressionTargetDerivativeFullTangent.generate_with_derivative

    def weakened(self, *args, **kwargs):
        artifact = generate(self, *args, **kwargs)
        assert " ∧\n" in artifact.expected_type
        return replace(artifact, expected_type=artifact.expected_type.split(" ∧\n", 1)[0],
                       candidate_binding=artifact.candidate_binding[:3], statement_names=())

    monkeypatch.setattr(routes.ExpressionTargetDerivativeFullTangent,
                        "generate_with_derivative", weakened)
    seen = _capture_unavailable(monkeypatch)
    spec = _spec()
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.formal is not None, result.to_dict()
    assert result.formal.status == "REJECTED", result.to_dict()
    assert not seen, "an incomplete CDF source contract reached the runner"
    assert not result.proof_scope.functional_derivative_statement_bound
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED


_REQUIRE_LEAN = pytest.mark.skipif(
    os.environ.get("REQUIRE_LEAN") != "1",
    reason="CDF source kernel controls require the pinned Lean environment",
)


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("coord", ["Y", "W"])
def test_real_lean_original_cdf_source_derivative_candidate(monkeypatch, tmp_path, coord):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    _record_runner(monkeypatch, tmp_path / "evidence")
    spec = _spec(coord)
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
@pytest.mark.parametrize("mutation", ["candidate", "derivative", "threshold", "strict_source"])
def test_real_lean_cdf_source_binding_mutations_reject(monkeypatch, tmp_path, mutation):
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
    if mutation == "threshold":
        other = replace(spec, estimand=replace(
            spec.estimand, params={**spec.estimand.params, "at": F(3, 2)}))
        wrong = routes.target_derivative_contract(other, candidate, derivative).bindings[3]
        assert wrong != artifact.candidate_binding[3]
        artifact = replace(artifact, candidate_binding=(*artifact.candidate_binding[:3], wrong))
    elif mutation == "strict_source":
        original = _source_term(spec, "Q")
        wrong = artifact.candidate_binding[3].replace(
            original, _source_term(spec, "Q", closed=False))
        assert wrong != artifact.candidate_binding[3]
        artifact = replace(artifact, candidate_binding=(*artifact.candidate_binding[:3], wrong))
    check = _record_runner(monkeypatch, tmp_path / "evidence")
    result = _check_artifact(check, artifact, tmp_path / f"wrong-{mutation}.lean")
    assert result.status in {"PROOF_FAILED", "REJECTED"}, result.to_dict()
