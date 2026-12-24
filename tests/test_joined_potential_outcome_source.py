"""Independent source controls for the potential-outcome-mean input; no causal identification or all-QMD claim.

The unchanged input declares only almost-sure positivity. The requested
certificate is conditional on stronger explicit uniform epsilon overlap,
selected-outcome L1, combined-representer L2 and bounded-affine premises.
The oracle differentiates finite cell quotients without a reference EIF or
compiler answer. REQUIRE_LEAN=1 is necessary for actual proof evidence.
"""
import hashlib
import json
import os
import re
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

import pytest
from _artifact_dir import artifact_dir
from test_joined_formal_integration import _record_runner
from test_joined_named_source import _capture_unavailable

from autoeif import pipeline
from autoeif.formal import functional_codegen as FC
from autoeif.formal import routes
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS
from autoeif.ir import Const, Mul, candidate_hash
from autoeif.numeric import DiscreteLaw, eval_ir, psi_evaluator
from autoeif.spec import ProblemSpec

ORIGINAL = Path(__file__).resolve().parents[1] / "examples/specs/potential_outcome_mean.json"
# The committed input declares its binary treatment (`estimand.treatment_levels:
# [0, 1]`, so the exact numerical laws have X in {0, 1}; tests/test_declared_support.py)
# and, as assumptions, only almost-sure positivity.
ORIGINAL_SHA = "c8a04e231edf0c4e28d34d0e8306a250d72c286a62320fbbef562a93aea7b4d6"
NAMES = (("Y", "X", "Z"), ("Outcome", "Treatment", "Baseline"))
# Eight-atom MAR/composition design in outcome/treatment/covariate
# ROLE order, independently interpreted below, not generator coordinate order.
POINTS = tuple(tuple(map(F, row)) for row in (
    (0, 0, 0), (2, 0, 0), (1, 1, 0), (5, 1, 0),
    (1, 0, 1), (3, 0, 1), (2, 1, 1), (8, 1, 1),
))
WEIGHTS = (F(1, 8),) * 8
SCORES = tuple(map(F, (-3, -1, -1, 1, 0, 0, 1, 3)))


@pytest.fixture
def artifacts(tmp_path, request):
    root = artifact_dir(__file__)
    if not root:
        return tmp_path
    parent = Path(root)
    assert parent.is_absolute()
    path = parent / re.sub(r"[^A-Za-z0-9_.-]", "_", request.node.name)
    path.mkdir(parents=True, exist_ok=False)
    return path


def _spec(names=NAMES[0]):
    raw = ORIGINAL.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == ORIGINAL_SHA
    data = json.loads(raw)
    roles = ("outcome", "treatment", "covariate")
    original_names = tuple(data["estimand"][role] for role in roles)
    assert original_names == NAMES[0]
    assert data["estimand"]["kind"] == "potential_outcome_mean"
    assert data["estimand"]["level"] == 1
    if names != original_names:
        mapping = dict(zip(original_names, names))
        for role, name in zip(roles, names):
            data["estimand"][role] = name
        data["model"]["observation"] = [mapping[name] for name in data["model"]["observation"]]
        data["model"]["assumptions"] = [
            re.sub(r"\b(?:Y|X|Z)\b", lambda match: mapping[match.group()], text)
            for text in data["model"]["assumptions"]
        ]
    return ProblemSpec.from_dict(data)


def _law(spec, weights=WEIGHTS):
    p = spec.estimand.params
    names = tuple(p[role] for role in ("outcome", "treatment", "covariate"))
    points = tuple(tuple(dict(zip(names, row))[name] for name in spec.model.observation)
                   for row in POINTS)
    return DiscreteLaw(spec.model.observation, points, tuple(weights),
                       "A11 independent exact selected-cell control")


def _cells(weights, event=1):
    cells = {}
    for (y, x, z), weight in zip(POINTS, weights):
        mass, selected, numerator = cells.get(z, (F(0), F(0), F(0)))
        cells[z] = (mass + weight, selected + weight * (x == event),
                    numerator + weight * (x == event) * y)
    return cells


def _value(weights=WEIGHTS, event=1):
    cells = _cells(weights, event)
    assert all(mass > 0 and selected > 0 for mass, selected, _ in cells.values())
    return sum((mass * numerator / selected
                for mass, selected, numerator in cells.values()), F(0))


def _rate(scores=SCORES, weights=WEIGHTS, event=1):
    cells = _cells(weights, event)
    slopes = _cells(tuple(p * s for p, s in zip(weights, scores)), event)
    return sum((dm * numerator / selected
                + mass * (dn * selected - numerator * dd) / selected**2
                for z, (mass, selected, numerator) in cells.items()
                for dm, dd, dn in (slopes[z],)), F(0))


def _gradient():
    # All atom-mixture score derivatives; no imported influence-function formula.
    return tuple(_rate(tuple((F(1) / p if i == j else F(0)) - 1
                             for j, p in enumerate(WEIGHTS)))
                 for i in range(len(POINTS)))


def _source_term(spec, measure, *, event=None):
    p = spec.estimand.params
    outcome, treatment, covariate = (p[key] for key in ("outcome", "treatment", "covariate"))
    level = p["level"] if event is None else F(event)
    assert level.denominator == 1  # original/renaming and opposite-event control
    sigma = f"(MeasurableSpace.comap {covariate} (inferInstance : MeasurableSpace ℝ))"
    selected = f"(if ({treatment} ω') = ({level.numerator} : ℝ) then (1 : ℝ) else (0 : ℝ))"
    numerator = f"((({measure})[fun ω' => ({selected} * ({outcome} ω')) | {sigma}]) ω)"
    denominator = f"((({measure})[fun ω' => {selected} | {sigma}]) ω)"
    return f"(∫ ω, ({numerator} / {denominator}) ∂({measure}))"


def _assert_contract(spec, contract):
    assert len(contract.bindings) == 4
    assert ".raw =" in contract.bindings[0]
    assert "_root_.innerSL" in contract.bindings[1]
    assert "hRepr" in contract.bindings[2]
    coord = " ".join(sorted(spec.model.observation))
    assert contract.bindings[3] == (
        f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (Q : Measure Ω) ({coord} : Ω → ℝ),\n"
        f"  psiFun Q {coord} = {_source_term(spec, 'Q')}")
    expected = contract.expected_type
    assert _source_term(spec, "AutoEIF.PsiDeriv.affinePath P s t") in expected
    assert "psiFun" not in expected and "marMeanBounded" not in expected
    assert "HasDerivAt" in expected and "IsEfficientInfluenceFunction" in expected
    assert "IsProbabilityMeasure" in expected and "AbsolutelyContinuous" in expected
    # The shared SelectedProgram emitter indexes even the sole arm of the potential-outcome mean.
    # Positivity and overlap must reference that same, unique epsilon binder.
    assert re.findall(r"\((ε(?:_\d+)?) : ℝ\)", expected) == ["ε_0"]
    assert "(ε_0 : ℝ) (hε_0 : 0 < ε_0)" in expected
    assert re.findall(r"\((hD(?:_\d+)?) : ∀ᵐ ω ∂P, (ε(?:_\d+)?) ≤", expected) == [
        ("hD_0", "ε_0")]
    assert f"MemLp (hRepr P {coord}) 2 P" in expected
    treatment = spec.estimand.params["treatment"]
    outcome = spec.estimand.params["outcome"]
    event = f"(if ({treatment} ω) = (1 : ℝ) then (1 : ℝ) else (0 : ℝ))"
    assert f"Integrable (fun ω => {event} * {outcome} ω) P" in expected
    assert "(hbound : ∀ ω, |s ω| ≤ cM)" in expected
    assert "(hzero : ∫ ω, s ω ∂P = 0)" in expected
    assert contract.statement_names == ("psiFun",)


def _contract(spec, result):
    return routes.target_derivative_contract(
        spec, result.candidate_node, result.derivative_node,
        selected_bindings=result.formal_source_bindings)


def _run(spec, destination, **kwargs):
    return pipeline.run(spec, laws=[_law(spec)], artifact_dir=destination,
                        skip_continuous=True, **kwargs)


def _candidate_values(spec, result):
    # Only the declared nuisance leaves are valued here. The comparison oracle
    # _gradient differentiates the source cell sums and never reads these calls.
    cells = _cells(WEIGHTS)
    nuisances = {
        "pi1": lambda z, **kwargs: cells[z][1] / cells[z][0],
        "m1": lambda z, **kwargs: cells[z][2] / cells[z][1],
        "fZ": lambda z, **kwargs: cells[z][0],
    }
    params = {spec.estimand.parameter_name: _value(), "psi_1": _value()}
    law = _law(spec)
    return tuple(eval_ir(result.candidate_node, dict(zip(law.coords, point)), law,
                         params=params, nuisances=nuisances) for point in law.support)


def test_a11_exact_original_cell_quotient_oracle():
    spec = _spec()
    assert "Positivity: P(X = 1 | Z) > 0 almost surely." in spec.model.assumptions
    assert _cells(WEIGHTS) == {F(0): (F(1, 2), F(1, 4), F(3, 4)),
                               F(1): (F(1, 2), F(1, 4), F(5, 4))}
    assert _value() == 4 and _rate() == F(7, 2)
    assert _value(event=0) == F(3, 2) and _rate(event=0) == 1
    assert sum((p * s for p, s in zip(WEIGHTS, SCORES)), F(0)) == 0
    assert max(map(abs, SCORES)) == 3
    assert all(selected / mass == F(1, 2) for mass, selected, _ in _cells(WEIGHTS).values())
    for step in (F(-1, 12), F(1, 12)):
        moved = tuple(p * (1 + step * s) for p, s in zip(WEIGHTS, SCORES))
        assert all(p > 0 for p in moved) and sum(moved) == 1
        assert all(selected / mass >= F(1, 4) for mass, selected, _ in _cells(moved).values())
        assert psi_evaluator(spec)(_law(spec, moved)) == _value(moved)
        assert _value(moved) != _value()
    slopes = _cells(tuple(p * s for p, s in zip(WEIGHTS, SCORES)))
    frozen_outer = sum((mass * (slopes[z][2] * selected - numerator * slopes[z][1])
                        / selected**2 for z, (mass, selected, numerator)
                        in _cells(WEIGHTS).items()), F(0))
    frozen_propensity = sum((slopes[z][2] / (selected / mass)
                             for z, (mass, selected, _) in _cells(WEIGHTS).items()), F(0))
    assert frozen_outer == F(5, 2) != _rate()
    assert frozen_propensity == F(15, 2) != _rate()
    gradient = _gradient()
    assert sum((p * g for p, g in zip(WEIGHTS, gradient)), F(0)) == 0
    assert sum((p * s * g for p, s, g in zip(WEIGHTS, SCORES, gradient)), F(0)) == _rate()


@pytest.mark.parametrize("names", NAMES)
def test_a11_public_original_source_four_bindings_and_default_identity(monkeypatch, artifacts, names):
    spec = _spec(names)
    seen = _capture_unavailable(monkeypatch)
    default = _run(spec, artifacts / "default")
    seen.clear()
    result = _run(spec, artifacts / "source", prove_target_derivative=True)
    assert result.spec == spec and result.spec.estimand.kind == "potential_outcome_mean"
    assert default.numerical.status == result.numerical.status == "PASS", result.to_dict()
    assert default.route == "mar_mean_library_adapter"
    assert result.route == routes.ExpressionTargetDerivativeFullTangent.name, result.to_dict()
    assert result.candidate_sha == default.candidate_sha == candidate_hash(result.candidate_node)
    assert result.derivative_sha == default.derivative_sha == candidate_hash(result.derivative_node)
    assert _candidate_values(spec, result) == _gradient()
    assert psi_evaluator(spec)(_law(spec)) == _value()
    contract = _contract(spec, result)
    _assert_contract(spec, contract)
    assert seen["expected_type"] == contract.expected_type
    assert tuple(seen["candidate_binding"]) == contract.bindings
    assert tuple(seen["statement_names"]) == contract.statement_names
    assert result.formal.status == "UNAVAILABLE"
    assert result.proof_scope.functional_derivative_lean == "NONE"
    assert not result.proof_scope.functional_derivative_statement_bound
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED

    def forbidden(*args, **kwargs):
        raise AssertionError("independent A11 contract consulted a proposed proof/source")

    monkeypatch.setattr(FC, "functional_block_for", forbidden)
    monkeypatch.setattr(FC, "_named_source_block", forbidden)
    assert _contract(spec, result) == contract
    for changed in ("candidate", "derivative"):
        candidate, derivative = result.candidate_node, result.derivative_node
        if changed == "candidate":
            candidate = Mul((Const(F(-1)), candidate))
        else:
            derivative = Mul((Const(F(-1)), derivative))
        altered = routes.target_derivative_contract(
            spec, candidate, derivative, selected_bindings=result.formal_source_bindings)
        index = 0 if changed == "candidate" else 2
        assert altered.bindings[index] != contract.bindings[index]
        assert altered.bindings[3] == contract.bindings[3]


def test_a11_source_event_tampering_rejected_before_runner(monkeypatch, artifacts):
    spec = _spec()
    seen = _capture_unavailable(monkeypatch)
    positive = _run(spec, artifacts / "positive", prove_target_derivative=True)
    assert positive.formal.status == "UNAVAILABLE" and seen
    _assert_contract(spec, _contract(spec, positive))
    seen.clear()
    generate = routes.ExpressionTargetDerivativeFullTangent.generate_with_derivative

    def tampered(self, *args, **kwargs):
        artifact = generate(self, *args, **kwargs)
        fourth = artifact.candidate_binding[3]
        wrong = fourth.replace(_source_term(spec, "Q"), _source_term(spec, "Q", event=0))
        assert wrong != fourth
        return replace(artifact, candidate_binding=(*artifact.candidate_binding[:3], wrong))

    monkeypatch.setattr(routes.ExpressionTargetDerivativeFullTangent, "generate_with_derivative", tampered)
    result = _run(spec, artifacts / "mutant", prove_target_derivative=True)
    assert result.formal.status == "REJECTED", result.to_dict()
    assert not seen and not result.proof_scope.functional_derivative_statement_bound


_REQUIRE_LEAN = pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                                  reason="REQUIRE_LEAN=1 not set: the proof evidence needs the pinned Lean environment")


def _assert_verified(spec, result):
    assert result.numerical.status == "PASS", result.to_dict()
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED, result.to_dict()
    assert result.formal.status == "VERIFIED" and result.formal.type_checked
    assert result.formal.candidate_bound and result.formal.derivative_bound
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    assert result.proof_scope.functional_derivative_lean == "PROVED_BOUNDED_SCORE_PATH_CLASS"
    assert result.proof_scope.functional_derivative_statement_bound
    _assert_contract(spec, _contract(spec, result))


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("names", NAMES)
def test_real_lean_a11_original_and_renamed_source(monkeypatch, artifacts, names):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec = _spec(names)
    _record_runner(monkeypatch, artifacts / "evidence")
    result = _run(spec, artifacts / "positive", prove_target_derivative=True)
    _assert_verified(spec, result)
    assert _candidate_values(spec, result) == _gradient()


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.parametrize("mutation", ("candidate_sign", "joint_sign"))
def test_real_lean_a11_sign_mutation_positive_first(monkeypatch, artifacts, mutation):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec = _spec()
    # Separate contexts prevent the second recorder from overwriting the first
    # audit receipt through a nested monkeypatched audit callback.
    with monkeypatch.context() as positive_patch:
        _record_runner(positive_patch, artifacts / "positive-evidence")
        positive = _run(spec, artifacts / "positive", prove_target_derivative=True)
        _assert_verified(spec, positive)
    real_build = pipeline._build_and_derive

    def mutated_build(*args, **kwargs):
        raw, nuisances, parameters, result = real_build(*args, **kwargs)
        if mutation == "joint_sign":
            result.compiled_derivative = -result.compiled_derivative
        return raw, nuisances, parameters, result

    monkeypatch.setattr(pipeline, "_build_and_derive", mutated_build)
    _record_runner(monkeypatch, artifacts / "mutant-evidence")
    wrong = Mul((Const(F(-1)), positive.candidate_node))
    assert -_rate() != _rate()
    result = _run(spec, artifacts / "mutant", candidate_override=wrong, prove_target_derivative=True)
    assert result.formal is not None and result.formal.status == "PROOF_FAILED", result.to_dict()
    assert result.formal.returncode == 1 and not result.formal.missing_modules
    assert "unsolved goals" in result.formal.stdout
    assert "simp made no progress" not in result.formal.stdout
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert not result.proof_scope.functional_derivative_statement_bound


@_REQUIRE_LEAN
@pytest.mark.slow
def test_real_lean_a11_external_source_event_binding_positive_first(monkeypatch, artifacts):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    spec = _spec()
    with monkeypatch.context() as positive_patch:
        _record_runner(positive_patch, artifacts / "positive-evidence")
        positive = _run(spec, artifacts / "positive", prove_target_derivative=True)
        _assert_verified(spec, positive)
    check = _record_runner(monkeypatch, artifacts / "mutant-evidence")
    contract = _contract(spec, positive)

    def wrong_external_binding(source, theorem, path, **kwargs):
        # Bypass ONLY Python's identity comparison to test the real trusted
        # Lean binding audit. Proof/headline/first three bindings stay unchanged.
        bindings = tuple(kwargs["candidate_binding"])
        assert bindings == contract.bindings
        wrong = bindings[3].replace(_source_term(spec, "Q"), _source_term(spec, "Q", event=0))
        assert wrong != bindings[3]
        kwargs["candidate_binding"] = (*bindings[:3], wrong)
        return check(source, theorem, path, **kwargs)

    monkeypatch.setattr(pipeline, "check_artifact", wrong_external_binding)
    result = _run(spec, artifacts / "mutant", prove_target_derivative=True)
    assert result.formal is not None and result.formal.status == "REJECTED", result.to_dict()
    assert result.formal.returncode == 0 and not result.formal.missing_modules
    audit = (artifacts / "mutant-evidence" / "audit.txt").read_text(encoding="utf-8")
    diagnostic = result.formal.reason + "\n" + audit
    assert "BINDS-ERROR" in diagnostic or "REFCHECK-ERROR" in diagnostic
    assert (artifacts / "positive-evidence" / "source.lean").read_bytes() == (
        artifacts / "mutant-evidence" / "source.lean").read_bytes()
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert not result.proof_scope.functional_derivative_statement_bound
