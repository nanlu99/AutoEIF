"""Original-source composition controls for the selected product.

The finite oracle reads only atom probabilities and source operations. The
original weak positivity prose of the ATE input is untouched: the requested Lean
statement is conditional on explicit per-leaf uniform overlap/L1 and combined L2
premises.
No all-QMD, causal-identification or fixed-Q transport claim.

The core certificate starts at the compiled derivative. The four-binding
source-derivative route exercised here (``prove_target_derivative=True``,
``functional_derivative_lean=PROVED_NAMED_PATH_CLASS``) is the
target-derivative certificate; its tests carry the ``optional_stronger`` marker. The
mandatory core acceptance for the selected product (EIF relative to the
retained compiled derivative, raw counting IR via the selected-product
normalization) is ``tests/test_selected_product_core.py``.
"""
import copy
import json
import os
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

import pytest
from test_joined_formal_integration import _record_runner
from test_joined_named_source import _capture_unavailable

from autoeif import pipeline
from autoeif.formal import routes
from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import STANDARD_AXIOMS
from autoeif.ir import Const, Mul, candidate_hash
from autoeif.numeric import DiscreteLaw, psi_evaluator
from autoeif.spec import ProblemSpec

ORIGINAL = Path(__file__).resolve().parents[1] / "examples/specs/ate_aipw.json"
CASES = ("ate", "product")
POINTS = tuple(tuple(map(F, row)) for row in (
    (0, 0, 0), (2, 0, 0), (1, 1, 0), (5, 1, 0),
    (1, 0, 1), (3, 0, 1), (2, 1, 1), (8, 1, 1),
))
WEIGHTS = (F(1, 8),) * 8
SCORES = tuple(map(F, (-3, -1, -1, 1, 0, 0, 1, 3)))
EXPECTED = {"ate": (F(5, 2), F(5, 2)), "product": (F(6), F(37, 4))}


def _average(body, coordinate, law="P"):
    return {"op": "expectation", "body": body, "over": [coordinate], "law": law}


def _product_data():
    # Singleton laws bind X for an existing conditional node. They do NOT
    # replace the outer Z margin with a fixed reference distribution.
    definitions = {"m": {"op": "conditional_expectation", "law": "P",
                         "body": {"op": "coord", "name": "Y"}, "given": ["X", "Z"]}}
    for level in (1, 0):
        definitions[f"arm{level}"] = _average(
            _average({"op": "ref", "name": "m"}, "X", f"at{level}"), "Z")
    return {
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": definitions,
            "laws": {f"at{a}": {"kind": "fixed_finite", "coordinates": ["X"],
                                "support": [[a]], "weights": [1]} for a in (1, 0)},
            "body": {"op": "mul", "args": [{"op": "ref", "name": "arm1"},
                                            {"op": "ref", "name": "arm0"}]}}},
        "model": {"kind": "nonparametric", "observation": ["Y", "X", "Z"],
                  "structured_assumptions": [{"kind": "iid"}, {"kind": "discrete", "of": "Y"},
                                             {"kind": "discrete", "of": "X"},
                                             {"kind": "discrete", "of": "Z"}]},
    }


def _spec(case):
    data = (json.loads(ORIGINAL.read_text(encoding="utf-8")) if case == "ate"
            else _product_data())
    return ProblemSpec.from_dict(data)


def _law(spec, weights=WEIGHTS):
    return DiscreteLaw(spec.model.observation, POINTS, tuple(weights),
                       "frozen selected-composition exact eight-atom law")


def _cells(weights, level):
    cells = {}
    for (y, x, z), weight in zip(POINTS, weights):
        mass, selected, numerator = cells.get(z, (F(0), F(0), F(0)))
        cells[z] = (mass + weight, selected + weight * (x == level),
                    numerator + weight * (x == level) * y)
    return cells


def _leaf_value(weights, level):
    return sum((mass * numerator / selected
                for mass, selected, numerator in _cells(weights, level).values()), F(0))


def _leaf_rate(weights, scores, level):
    cells = _cells(weights, level)
    slopes = _cells(tuple(p * s for p, s in zip(weights, scores)), level)
    return sum((dm * numerator / selected
                + mass * (dn * selected - numerator * dd) / selected**2
                for z, (mass, selected, numerator) in cells.items()
                for dm, dd, dn in (slopes[z],)), F(0))


def _value(case, weights=WEIGHTS):
    one, zero = (_leaf_value(weights, a) for a in (1, 0))
    return one - zero if case == "ate" else one * zero


def _rate(case, scores=SCORES):
    one, zero = (_leaf_value(WEIGHTS, a) for a in (1, 0))
    done, dzero = (_leaf_rate(WEIGHTS, scores, a) for a in (1, 0))
    return done - dzero if case == "ate" else done * zero + one * dzero


def _gradient(case):
    # The i-th value is the original target's quotient/product derivative for
    # score 1{atom=i}/p_i - 1; no reference EIF or compiler is consulted.
    return tuple(_rate(case, tuple((F(1) / p if i == j else F(0)) - 1
                                   for j, p in enumerate(WEIGHTS)))
                 for i in range(len(POINTS)))


def _leaf_term(measure, level):
    sigma = "(MeasurableSpace.comap Z (inferInstance : MeasurableSpace ℝ))"
    event = f"(if (X ω') = ({level} : ℝ) then (1 : ℝ) else (0 : ℝ))"
    numerator = f"((({measure})[fun ω' => ({event} * (Y ω')) | {sigma}]) ω)"
    denominator = f"((({measure})[fun ω' => {event} | {sigma}]) ω)"
    return f"(∫ ω, ({numerator} / {denominator}) ∂({measure}))"


def _source_term(case, measure):
    operation = "-" if case == "ate" else "*"
    return f"({_leaf_term(measure, 1)} {operation} {_leaf_term(measure, 0)})"


def _assert_contract(case, contract):
    assert len(contract.bindings) == 4
    assert ".raw =" in contract.bindings[0]
    assert "_root_.innerSL" in contract.bindings[1]
    assert "hRepr" in contract.bindings[2]
    assert _source_term(case, "Q") in contract.bindings[3]
    expected = contract.expected_type
    assert _source_term(case, "AutoEIF.PsiDeriv.affinePath P s t") in expected
    assert "psiFun" not in expected
    assert "HasDerivAt" in expected and "IsEfficientInfluenceFunction" in expected
    assert "IsProbabilityMeasure" in expected and "AbsolutelyContinuous" in expected
    assert "MemLp (hRepr P X Y Z) 2 P" in expected
    assert expected.count("Integrable (fun ω =>") >= 2
    for level in (1, 0):
        event = f"(if (X ω) = ({level} : ℝ) then (1 : ℝ) else (0 : ℝ))"
        assert f"Integrable (fun ω => {event} * Y ω) P" in expected
        assert f"(if (X ω') = ({level} : ℝ)" in expected
    assert expected.count("0 <") >= 3  # two overlap bounds and score-radius bound
    assert expected.count("≤ (((P)[") >= 2
    assert "psiFun" in contract.statement_names


def _contract(spec, result):
    return routes.target_derivative_contract(
        spec, result.candidate_node, result.derivative_node,
        selected_bindings=result.formal_source_bindings)


def _run(spec, destination, **kwargs):
    return pipeline.run(spec, laws=[_law(spec)], artifact_dir=destination,
                        skip_continuous=True, **kwargs)


@pytest.mark.parametrize("case", CASES)
def test_composition_exact_source_oracle_and_mutation_separation(case):
    assert _value(case) == EXPECTED[case][0]
    assert _rate(case) == EXPECTED[case][1]
    assert (_leaf_value(WEIGHTS, 1), _leaf_value(WEIGHTS, 0)) == (4, F(3, 2))
    assert (_leaf_rate(WEIGHTS, SCORES, 1), _leaf_rate(WEIGHTS, SCORES, 0)) == (F(7, 2), 1)
    assert sum((p * s for p, s in zip(WEIGHTS, SCORES)), F(0)) == 0
    for step in (F(-1, 12), F(1, 12)):
        moved = tuple(p * (1 + step * s) for p, s in zip(WEIGHTS, SCORES))
        assert all(p > 0 for p in moved) and sum(moved) == 1
        assert _value(case, moved) != _value(case)
        for level in (1, 0):
            assert all(selected / mass >= F(1, 4)
                       for mass, selected, _ in _cells(moved, level).values())
    gradient = _gradient(case)
    assert sum((p * g for p, g in zip(WEIGHTS, gradient)), F(0)) == 0
    assert sum((p * s * g for p, s, g in zip(WEIGHTS, SCORES, gradient)), F(0)) == _rate(case)
    # Wrong-arm/sign action fails. Collapsed ATE centers require the mean-zero
    # check: a constant error is invisible to a mean-zero score-action test.
    assert -_rate(case) != _rate(case)
    collapsed_centers = tuple(g + _value("ate") for g in _gradient("ate"))
    assert sum((p * g for p, g in zip(WEIGHTS, collapsed_centers)), F(0)) == F(5, 2)
    assert F(4) != _rate("product") and F(21, 4) != _rate("product")


def test_product_counting_numeric_positive_and_missing_term_mutant(tmp_path):
    spec = _spec("product")
    positive = _run(spec, tmp_path / "positive", skip_formal=True)
    assert positive.numerical is not None and positive.numerical.status == "PASS"
    assert positive.numerical.n_directions > 0
    assert positive.raw_candidate_replay
    assert psi_evaluator(spec)(_law(spec)) == _value("product") == F(6)
    assert _rate("product") == F(37, 4)

    # Delete the first product-rule term, retaining only four times the
    # second leaf's actual compiled candidate. Its independent score action
    # is 4, not 37/4. This is numerical counterevidence, not kernel evidence.
    leaf = _product_data()
    leaf["estimand"]["program"]["body"] = {"op": "ref", "name": "arm0"}
    second = _run(ProblemSpec.from_dict(leaf), tmp_path / "leaf", skip_formal=True)
    assert second.numerical is not None and second.numerical.status == "PASS"
    wrong = Mul((Const(_leaf_value(WEIGHTS, 1)), second.candidate_node))
    mutant = _run(spec, tmp_path / "mutant", candidate_override=wrong, skip_formal=True)
    assert mutant.numerical is not None and mutant.numerical.status == "FAIL"
    assert mutant.numerical.n_directions > 0 and not mutant.numerical.law_skips
    assert any("derivative" in failure.lower() or "phi" in failure.lower()
               for failure in mutant.numerical.failures)


@pytest.mark.optional_stronger
@pytest.mark.parametrize("case", CASES)
def test_composition_source_route_four_bindings_and_default_compatibility(monkeypatch, tmp_path, case):
    spec = _spec(case)
    seen = _capture_unavailable(monkeypatch)
    default = _run(spec, tmp_path / "default")
    seen.clear()
    result = _run(spec, tmp_path / "source", prove_target_derivative=True)
    assert result.spec == spec
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
    assert result.route == routes.ExpressionTargetDerivativeFullTangent.name, result.to_dict()
    assert result.candidate_sha == default.candidate_sha == candidate_hash(result.candidate_node)
    assert result.derivative_sha == default.derivative_sha == candidate_hash(result.derivative_node)
    assert psi_evaluator(spec)(_law(spec)) == _value(case)
    contract = _contract(spec, result)
    _assert_contract(case, contract)
    assert seen["expected_type"] == contract.expected_type
    assert tuple(seen["candidate_binding"]) == contract.bindings
    assert tuple(seen["statement_names"]) == contract.statement_names
    assert result.formal.status == "UNAVAILABLE"
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert not result.proof_scope.functional_derivative_statement_bound
    for changed in ("candidate", "derivative"):
        candidate, derivative = result.candidate_node, result.derivative_node
        if changed == "candidate":
            candidate = Mul((Const(F(-1)), candidate))
        else:
            derivative = Mul((Const(F(-1)), derivative))
        mutated = routes.target_derivative_contract(
            spec, candidate, derivative, selected_bindings=result.formal_source_bindings)
        assert mutated.bindings[0 if changed == "candidate" else 2] != contract.bindings[
            0 if changed == "candidate" else 2]
        assert mutated.bindings[3] == contract.bindings[3]


@pytest.mark.optional_stronger
@pytest.mark.parametrize("case", CASES)
def test_composition_wrong_fourth_binding_rejected_before_runner(monkeypatch, tmp_path, case):
    generate = routes.ExpressionTargetDerivativeFullTangent.generate_with_derivative

    def tampered(self, *args, **kwargs):
        artifact = generate(self, *args, **kwargs)
        assert len(artifact.candidate_binding) == 4
        fourth = artifact.candidate_binding[3]
        wrong = fourth.replace(_source_term(case, "Q"), _leaf_term("Q", 1))
        assert wrong != fourth
        return replace(artifact, candidate_binding=(*artifact.candidate_binding[:3], wrong))

    monkeypatch.setattr(routes.ExpressionTargetDerivativeFullTangent, "generate_with_derivative", tampered)
    seen = _capture_unavailable(monkeypatch)
    result = _run(_spec(case), tmp_path, prove_target_derivative=True)
    assert result.formal is not None and result.formal.status == "REJECTED", result.to_dict()
    assert not seen
    assert not result.proof_scope.functional_derivative_statement_bound


@pytest.mark.parametrize("change", ("fixed_q", "continuous_atom", "nested_child"))
def test_composition_unsupported_source_does_not_gain_a_proof(monkeypatch, tmp_path, change):
    data = copy.deepcopy(_product_data())
    if change == "fixed_q":
        data["estimand"]["program"]["laws"]["at0"].update(
            support=[[0], [1]], weights=["1/2", "1/2"])
    elif change == "continuous_atom":
        data["model"]["structured_assumptions"] = [{"kind": "iid"}]
    else:
        data["estimand"]["program"]["definitions"]["m"]["body"] = {
            "op": "conditional_expectation", "body": {"op": "coord", "name": "Y"},
            "given": ["Z"], "law": "P"}
    seen = _capture_unavailable(monkeypatch)
    result = _run(ProblemSpec.from_dict(data), tmp_path, prove_target_derivative=True)
    assert not seen, "unsupported source reached the proof runner"
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    # An early refusal need not create a scope; any present scope must still
    # make neither an original-derivative proof claim nor a bound statement.
    scope = result.proof_scope
    assert scope is None or (scope.functional_derivative_lean == "NONE"
                             and not scope.functional_derivative_statement_bound)


_REQUIRE_LEAN = pytest.mark.skipif(os.environ.get("REQUIRE_LEAN") != "1",
                                  reason="pinned Lean environment required")


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.optional_stronger
@pytest.mark.parametrize("case", CASES)
def test_real_lean_composition_source_candidate(monkeypatch, tmp_path, case):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    _record_runner(monkeypatch, tmp_path / "evidence")
    spec = _spec(case)
    result = _run(spec, tmp_path / "positive", prove_target_derivative=True)
    assert result.verdict == pipeline.Verdict.FORMALLY_VERIFIED, result.to_dict()
    assert result.formal.status == "VERIFIED" and result.formal.type_checked
    assert result.formal.candidate_bound and result.formal.derivative_bound
    assert set(result.formal.axioms) <= STANDARD_AXIOMS
    assert result.proof_scope.functional_derivative_lean == "PROVED_BOUNDED_SCORE_PATH_CLASS"
    assert result.proof_scope.functional_derivative_statement_bound
    _assert_contract(case, _contract(spec, result))


@_REQUIRE_LEAN
@pytest.mark.slow
@pytest.mark.optional_stronger
@pytest.mark.parametrize("mutation", ("ate_sign", "product_missing_term"))
def test_real_lean_composition_wrong_actual_candidate(monkeypatch, tmp_path, mutation):
    assert DEFAULT_CONFIG.available(), "REQUIRE_LEAN=1 needs the pinned environment"
    case = "ate" if mutation == "ate_sign" else "product"
    spec = _spec(case)
    if mutation == "ate_sign":
        derived = _run(spec, tmp_path / "derive", skip_formal=True)
        wrong = Mul((Const(F(-1)), derived.candidate_node))
        expected_wrong_action = -_rate(case)
    else:
        # Freeze the first product factor at its true baseline value 4 and
        # retain only the second leaf's actual compiled derivative candidate.
        data = _product_data()
        data["estimand"]["program"]["body"] = {"op": "ref", "name": "arm0"}
        derived = _run(ProblemSpec.from_dict(data), tmp_path / "derive", skip_formal=True)
        wrong = Mul((Const(_leaf_value(WEIGHTS, 1)), derived.candidate_node))
        expected_wrong_action = F(4)
    assert derived.numerical is not None and derived.numerical.status == "PASS", derived.to_dict()
    assert expected_wrong_action != _rate(case)
    _record_runner(monkeypatch, tmp_path / "evidence")
    result = _run(spec, tmp_path / "mutant", candidate_override=wrong, prove_target_derivative=True)
    assert result.formal is not None and result.formal.status == "PROOF_FAILED", result.to_dict()
    assert result.formal.returncode == 1 and not result.formal.missing_modules
    assert "unsolved goals" in result.formal.stdout
    assert "simp made no progress" not in result.formal.stdout
    assert result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert not result.proof_scope.functional_derivative_statement_bound
