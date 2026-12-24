"""Original MAR selected-arm source (examples/specs/mar_mean_aipw.json), not the
clipped fixed-IPW surrogate.

The exact oracle recomputes event-selected means and outer stratum masses.
Its derivative is the direct finite-sum quotient rule, never a central
difference, compiler/refolder expression or reference EIF. UNAVAILABLE wiring
is not a proof. The two explicit REQUIRE_LEAN positives run only with the
pinned Lean environment, which supplies the actual outer theorem.

The source is the original mar_mean input. It does not
claim the weaker overlap of the potential-outcome-mean input, fixed-Q integration, causal identification or
all-QMD coverage. Theorem-level regularity-removal mutations are not part of
this module: the certificate names no epsilon/L1 binders to mutate.
"""
import json
import os
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

import pytest
import sympy as sp
from test_joined_formal_integration import _record_runner
from test_joined_named_source import _capture_unavailable

from autoeif import pipeline
from autoeif.formal import functional_codegen as FC
from autoeif.formal import routes
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS
from autoeif.ir import Const, Mul, candidate_hash
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.spec import ProblemSpec

ORIGINAL = Path(__file__).resolve().parents[1] / "examples/specs/mar_mean_aipw.json"
NAMES = [("Y", "R", "Z"), ("W", "A", "B")]
POINTS = tuple(tuple(map(F, point)) for point in (
    (0, 0, 0), (2, 0, 0), (1, 1, 0), (5, 1, 0),
    (1, 0, 1), (3, 0, 1), (2, 1, 1), (8, 1, 1),
))
WEIGHTS = (F(1, 8),) * 8
SCORES = tuple(map(F, (-3, -1, -1, 1, 0, 0, 1, 3)))


def _spec(names=("Y", "R", "Z")):
    source = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    for role, name in zip(("outcome", "indicator", "covariate"), names):
        source["estimand"][role] = name
    source["model"]["observation"] = list(names)
    if names != NAMES[0]:
        source["model"]["assumptions"] = [
            assumption.replace("Y", names[0]).replace("R", names[1]).replace("Z", names[2])
            for assumption in source["model"]["assumptions"]
        ]
    return ProblemSpec.from_dict(source)


def _law(spec):
    return DiscreteLaw(spec.model.observation, POINTS, WEIGHTS,
                       "selected-arm observed-data source with moving propensity and margin")


def _parts(weights, *, event=1):
    """All target quantities come directly from original outcome/event atoms."""
    parts = {}
    for (y, r, z), weight in zip(POINTS, weights):
        mass, selected, total = parts.get(z, (F(0), F(0), F(0)))
        parts[z] = (mass + weight, selected + weight * (r == event),
                    total + weight * y * (r == event))
    return parts


def _selected_value(weights, *, event=1):
    parts = _parts(weights, event=event)
    assert all(mass > 0 and selected > 0 for mass, selected, _ in parts.values())
    return sum((mass * total / selected for mass, selected, total in parts.values()), F(0))


def _selected_derivative(weights, scores, *, event=1):
    """Exact derivative at zero of sum_z p_z(t) N_z(t)/D_z(t)."""
    baseline = _parts(weights, event=event)
    slopes = _parts(tuple(p * s for p, s in zip(weights, scores)), event=event)
    return sum((dm * total / selected
                + mass * (dn * selected - total * dd) / selected ** 2
                for z, (mass, selected, total) in baseline.items()
                for dm, dd, dn in (slopes[z],)), F(0))


def _source_term(spec, measure, *, event=1):
    """Original selected source; no candidate, derivative or proposer input.

    The event option mutates an external Lean binding, not the public mar_mean
    grammar (whose original event remains R=1).
    """
    params = spec.estimand.params
    outcome, indicator, given = (params[key] for key in ("outcome", "indicator", "covariate"))
    sigma = f"(MeasurableSpace.comap {given} (inferInstance : MeasurableSpace ℝ))"
    selected = f"(if ({indicator} ω') = ({event} : ℝ) then (1 : ℝ) else (0 : ℝ))"
    numerator = f"((({measure})[fun ω' => ({selected} * ({outcome} ω')) | {sigma}]) ω)"
    denominator = f"((({measure})[fun ω' => {selected} | {sigma}]) ω)"
    return f"(∫ ω, ({numerator} / {denominator}) ∂({measure}))"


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
    assert "MemLp" in expected and "Integrable" in expected
    assert "psiFun" not in expected
    assert "marMeanBounded" not in expected and "marMeanBounded" not in contract.bindings[3]
    assert "psiFun" in contract.statement_names
    # The exact overlap/L1 binder identities are not established here;
    # presence of these strings is not a proof of those mathematical premises.


def _derive(spec, tmp_path):
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_formal=True, skip_continuous=True)
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.derivative_node is not None
    return result


def test_mar_exact_selected_oracle_and_nonzero_frozen_terms():
    baseline = _parts(WEIGHTS)
    assert baseline == {F(0): (F(1, 2), F(1, 4), F(3, 4)),
                        F(1): (F(1, 2), F(1, 4), F(5, 4))}
    assert _selected_value(WEIGHTS) == 4
    assert _selected_value(WEIGHTS, event=0) == F(3, 2)
    assert sum((p * s for p, s in zip(WEIGHTS, SCORES)), F(0)) == 0
    assert max(map(abs, SCORES)) == 3
    # The finite control satisfies the mathematical regularity requirements:
    # integrable selected outcome, uniform overlap, and every finite candidate
    # value in L2. None of this claims bounded Y in the general theorem.
    assert all(selected / mass >= F(1, 2) for mass, selected, _ in baseline.values())
    assert sum((p * abs(y) for (y, _, _), p in zip(POINTS, WEIGHTS)), F(0)) < 8
    for step in (F(-1, 12), F(1, 12)):
        weights = tuple(p * (1 + step * s) for p, s in zip(WEIGHTS, SCORES))
        assert abs(step) < F(1, 3)
        assert all(weight > 0 for weight in weights) and sum(weights) == 1
        moved = _parts(weights)
        assert all(selected / mass >= F(1, 4) for mass, selected, _ in moved.values())
        assert _selected_value(weights) != _selected_value(WEIGHTS)
    derivative = _selected_derivative(WEIGHTS, SCORES)
    slopes = _parts(tuple(p * s for p, s in zip(WEIGHTS, SCORES)))
    # Freeze only pi_z=P(R=1|Z=z): the moving conditional numerator is
    # N_z(t)/p_z(t), so the moving outer mass cancels p_z(t).
    frozen_propensity = sum((slopes[z][2] / (selected / mass)
                             for z, (mass, selected, _) in baseline.items()), F(0))
    frozen_outer = sum((mass * (slopes[z][2] * selected - total * slopes[z][1])
                        / selected ** 2
                        for z, (mass, selected, total) in baseline.items()), F(0))
    assert derivative == F(7, 2)
    assert frozen_propensity == F(15, 2) and frozen_propensity - derivative == 4
    assert frozen_outer == F(5, 2) and derivative - frozen_outer == 1


@pytest.mark.parametrize("names", NAMES)
def test_original_mar_public_source_route_and_four_bindings(monkeypatch, tmp_path, names):
    spec = _spec(names)
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.spec == spec and result.spec.estimand.kind == "mar_mean"
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.route == routes.ExpressionTargetDerivativeFullTangent.name, result.to_dict()
    assert result.derivative_sha == candidate_hash(result.derivative_node)
    assert result.candidate_sha == candidate_hash(result.candidate_node)
    contract = routes.target_derivative_contract(spec, result.candidate_node,
                                                 result.derivative_node,
                                                 selected_bindings=result.formal_source_bindings)
    _assert_original_contract(spec, contract)
    assert seen["expected_type"] == contract.expected_type
    assert tuple(seen["candidate_binding"]) == contract.bindings
    assert tuple(seen["statement_names"]) == contract.statement_names
    assert result.formal.status == "UNAVAILABLE"
    assert result.proof_scope.functional_derivative_lean == "NONE"
    assert not result.proof_scope.functional_derivative_statement_bound
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED


def test_mar_default_candidate_and_derivative_stay_unchanged(monkeypatch, tmp_path):
    spec = _spec()
    derived = _derive(spec, tmp_path / "derive")
    _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path / "default",
                          skip_continuous=True)
    assert result.route == "mar_mean_library_adapter"
    assert result.candidate_sha == derived.candidate_sha
    assert result.derivative_sha == derived.derivative_sha
    assert not result.proof_scope.functional_derivative_statement_bound
    law = _law(spec)
    parts = _parts(WEIGHTS)
    nuisance_values = {
        "pi": lambda z, **kwargs: parts[z][1] / parts[z][0],
        "mu1": lambda z, **kwargs: parts[z][2] / parts[z][1],
        "fZ": lambda z, **kwargs: parts[z][0],
    }
    parameters = {spec.estimand.parameter_name: _selected_value(WEIGHTS)}
    candidate_values = tuple(eval_ir(result.candidate_node,
                                    dict(zip(spec.model.observation, point)), law,
                                    params=parameters, nuisances=nuisance_values)
                             for point in POINTS)
    assert sum((p * value for p, value in zip(WEIGHTS, candidate_values)), F(0)) == 0
    assert sum((p * value ** 2 for p, value in zip(WEIGHTS, candidate_values)), F(0)) >= 0
    action = sum((p * s * value for p, s, value in zip(WEIGHTS, SCORES, candidate_values)), F(0))
    assert action == _selected_derivative(WEIGHTS, SCORES) == F(7, 2)


def test_mar_no_named_fallback_and_missing_derivative_refuses(monkeypatch, tmp_path):
    spec = _spec()
    derived = _derive(spec, tmp_path / "derive")

    def forbidden(*args, **kwargs):
        raise AssertionError("MAR source bridge reconstructed a named representer")

    for owner, name in ((FC, "_representer_for"), (routes, "representer_for"),
                        (routes, "mar_representer_for"), (routes, "nuisance_representer_for")):
        monkeypatch.setattr(owner, name, forbidden)
    with pytest.raises(ValueError, match="compiled derivative|derivative.*supplied|retained"):
        routes.ExpressionTargetDerivativeFullTangent().generate_with_derivative(
            spec, derived.candidate_node, None)
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path / "strong",
                          skip_continuous=True, prove_target_derivative=True)
    assert result.route == routes.ExpressionTargetDerivativeFullTangent.name, result.to_dict()
    assert result.formal.status == "UNAVAILABLE" and seen


def test_mar_independent_contract_does_not_read_proposed_source(monkeypatch, tmp_path):
    spec = _spec()
    derived = _derive(spec, tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("external MAR source contract read the proof proposer")

    for name in ("functional_block_for", "_named_source_block"):
        monkeypatch.setattr(FC, name, forbidden)
    contract = routes.target_derivative_contract(spec, derived.candidate_node,
                                                 derived.derivative_node,
                                                 selected_bindings=derived.formal_source_bindings)
    _assert_original_contract(spec, contract)


@pytest.mark.parametrize("changed", ["candidate", "derivative"])
def test_mar_bindings_track_actual_candidate_and_derivative(tmp_path, changed):
    """Wiring sensitivity only; no failed-proof claim without a real kernel."""
    spec = _spec()
    derived = _derive(spec, tmp_path)
    candidate, derivative = derived.candidate_node, derived.derivative_node
    baseline = routes.target_derivative_contract(
        spec, candidate, derivative, selected_bindings=derived.formal_source_bindings)
    if changed == "candidate":
        candidate = Mul((Const(F(-1)), candidate))
    else:
        derivative = Mul((Const(F(-1)), derivative))
    altered = routes.target_derivative_contract(
        spec, candidate, derivative, selected_bindings=derived.formal_source_bindings)
    _assert_original_contract(spec, baseline)
    _assert_original_contract(spec, altered)
    index = 0 if changed == "candidate" else 2
    assert altered.bindings[index] != baseline.bindings[index]
    assert altered.bindings[3] == baseline.bindings[3]


@pytest.mark.parametrize("mutation", ["source_event", "removed_source_clause"])
def test_mar_source_contract_tampering_is_rejected_before_runner(monkeypatch, tmp_path, mutation):
    """Independent input/statement identity gate, not a kernel mutation result."""
    spec = _spec()
    generate = routes.ExpressionTargetDerivativeFullTangent.generate_with_derivative

    def tampered(self, *args, **kwargs):
        artifact = generate(self, *args, **kwargs)
        if mutation == "removed_source_clause":
            assert " ∧\n" in artifact.expected_type
            return replace(artifact, expected_type=artifact.expected_type.split(" ∧\n", 1)[0],
                           candidate_binding=artifact.candidate_binding[:3], statement_names=())
        assert _selected_value(WEIGHTS, event=0) != _selected_value(WEIGHTS)
        coord = " ".join(sorted(spec.model.observation))
        wrong = (f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (Q : Measure Ω) ({coord} : Ω → ℝ),\n"
                 f"  psiFun Q {coord} = {_source_term(spec, 'Q', event=0)}")
        assert wrong != artifact.candidate_binding[3]
        return replace(artifact, candidate_binding=(*artifact.candidate_binding[:3], wrong))

    monkeypatch.setattr(routes.ExpressionTargetDerivativeFullTangent,
                        "generate_with_derivative", tampered)
    seen = _capture_unavailable(monkeypatch)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          skip_continuous=True, prove_target_derivative=True)
    assert result.formal is not None, result.to_dict()
    assert result.formal.status == "REJECTED", result.to_dict()
    assert not seen
    assert not result.proof_scope.functional_derivative_statement_bound


_REQUIRE_LEAN = pytest.mark.skipif(
    os.environ.get("REQUIRE_LEAN") != "1",
    reason="MAR source kernel positives require the pinned Lean environment",
)


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("names", NAMES)
def test_real_lean_original_mar_source_derivative_candidate(monkeypatch, tmp_path, names):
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
                                                 result.derivative_node,
                                                 selected_bindings=result.formal_source_bindings)
    _assert_original_contract(spec, contract)


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("mutation", ["candidate_sign", "retained_constant", "joint_sign"])
def test_real_lean_selected_source_rejects_wrong_actual_objects(monkeypatch, tmp_path, mutation):
    """Real rejection, not unavailable-runner or binding-string sensitivity.

    A constant shift of the retained derivative leaves mean-zero score action
    unchanged, but cannot establish its required centered-source identity.
    Joint sign reversal tests the source clause, not only the EIF clause.
    """
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec = _spec()
    derived = _derive(spec, tmp_path / "control")
    real_build = pipeline._build_and_derive

    def mutated_build(*args, **kwargs):
        raw, nuisance_names, parameters, result = real_build(*args, **kwargs)
        if mutation == "retained_constant":
            result.compiled_derivative = result.compiled_derivative + sp.Integer(1)
        elif mutation == "joint_sign":
            result.compiled_derivative = -result.compiled_derivative
        return raw, nuisance_names, parameters, result

    monkeypatch.setattr(pipeline, "_build_and_derive", mutated_build)
    _record_runner(monkeypatch, tmp_path / "evidence")
    candidate = (Mul((Const(F(-1)), derived.candidate_node))
                 if mutation in {"candidate_sign", "joint_sign"} else None)
    result = pipeline.run(
        spec, laws=[_law(spec)], artifact_dir=tmp_path / "mutant",
        candidate_override=candidate, skip_continuous=True, prove_target_derivative=True)
    assert result.formal is not None, result.to_dict()
    assert result.formal.status in {"PROOF_FAILED", "REJECTED"}, result.to_dict()
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert not result.proof_scope.functional_derivative_statement_bound
