"""Independent reference coverage and scoring controls on new finite problems."""
from __future__ import annotations

import importlib.util
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace

import pytest
import sympy as sp

from benchmarks.literature_eif.harness import runner as harness_runner
from benchmarks.literature_eif.harness.case import (
    CaseDefinition,
    ContinuousNumericPlan,
    NumericPlan,
    SymbolicPlan,
)
from benchmarks.literature_eif.harness.dgp import FiniteLaw
from benchmarks.literature_eif.harness.runner import _continuous_numeric_layer, _numeric_layer
from benchmarks.literature_eif.harness.status import (
    EntrySurface,
    EquivalenceLevel,
    ExpectedBehavior,
    Severity,
)


@pytest.fixture(params=["squared_mean", "covariance"])
def reference_plan(request):
    if request.param == "squared_mean":
        law = FiniteLaw.from_mapping(("dose",),
                                    {(-2,): F(1, 7), (1,): F(2, 7), (4,): F(4, 7)})

        def psi(L):
            return L.expect(lambda o: o["dose"]) ** 2

        def phi(L, o):
            mean = L.expect(lambda p: p["dose"])
            return 2 * mean * (o["dose"] - mean)
    else:
        law = FiniteLaw.from_mapping(("left", "right"), {
            (-1, 2): F(1, 10), (-1, 5): F(3, 10),
            (3, 2): F(4, 10), (3, 5): F(2, 10)})

        def psi(L):
            return (L.expect(lambda o: o["left"] * o["right"])
                    - L.expect(lambda o: o["left"]) * L.expect(lambda o: o["right"]))

        def phi(L, o):
            a = L.expect(lambda p: p["left"])
            b = L.expect(lambda p: p["right"])
            return (o["left"] - a) * (o["right"] - b) - psi(L)

    def scores(L):
        return [lambda o, atom=atom, mass=mass:
                F(tuple(o[c] for c in L.coords) == atom) - mass
                for atom, mass in zip(L.atoms, L.masses)]

    return NumericPlan([law], psi, phi, tangent_scores=scores)


def test_new_reference_examples_pass_both_legal_path_methods(reference_plan):
    for point_mass in (True, False):
        result = _numeric_layer(replace(reference_plan, point_mass_path_legal=point_mass), None)
        assert result["reference_selfcheck"] == "PASS", result
        assert result["laws"][0]["reference_path_coverage"] == "CHECKED"
        assert result["laws"][0]["reference_von_mises_affine"]["exact"]


@pytest.mark.parametrize("scores", [None, lambda L: []])
def test_missing_restricted_paths_never_pass(reference_plan, scores):
    result = _numeric_layer(replace(reference_plan, point_mass_path_legal=False,
                                    tangent_scores=scores), None)
    assert result["reference_selfcheck"] == "ERROR: no legal reference directions"
    assert result["laws"][0]["reference_path_coverage"] == "MISSING_LEGAL_DIRECTIONS"


def test_no_laws_is_an_error_instead_of_vacuous_pass(reference_plan):
    result = _numeric_layer(replace(reference_plan, laws=[]), None)
    assert result["reference_selfcheck"] == "ERROR: no reference laws"
    assert result["status"] == "ERROR"


@pytest.mark.parametrize("laws,domain,reason", [
    ([], None, "no reference laws"),
    ([SimpleNamespace(label="outside")], (2.0, 3.0), "no in-domain reference laws"),
])
def test_continuous_plan_requires_in_domain_reference_laws(laws, domain, reason):
    plan = ContinuousNumericPlan(laws, lambda L: 1.0, lambda L, y: 0.0,
                                 lambda L, y: {}, lambda y: y)
    result = _continuous_numeric_layer(plan, None, domain)
    assert result["reference_selfcheck"] == "ERROR: " + reason
    assert result["status"] == "ERROR"


def test_mean_zero_wrong_reference_is_rejected(reference_plan):
    wrong = lambda L, o: 2 * reference_plan.phi_ref(L, o)
    law = reference_plan.laws[0]
    assert law.expect(lambda o: wrong(law, o)) == 0
    result = _numeric_layer(replace(reference_plan, phi_ref=wrong), None)
    assert result["reference_selfcheck"].startswith("FAIL_VON_MISES")


def test_duplicate_coordinate_mutation_is_rejected(reference_plan):
    law = reference_plan.laws[0]
    atoms = tuple((*a, a[0]) for a in law.atoms)
    with pytest.raises(ValueError, match="coordinate names must be unique"):
        FiniteLaw((*law.coords, law.coords[0]), atoms, law.masses)


def test_duplicate_support_mutation_is_rejected(reference_plan):
    law = reference_plan.laws[0]
    with pytest.raises(ValueError, match="support atoms must be unique"):
        FiniteLaw(law.coords, (*law.atoms, law.atoms[0]), (*law.masses, F(0)))


@pytest.fixture
def dev_runner():
    path = Path(__file__).resolve().parents[2] / "scripts/run_generalisation_dev.py"
    spec = importlib.util.spec_from_file_location("harness_dev_scoring", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("verdict", ["", "NUMERICALLY_VERIFIED_ONLY", "FORMALLY_VERIFIED"])
@pytest.mark.parametrize("selfcheck,numeric", [
    ("FAIL_VON_MISES", "PASS"), ("PASS", "ATOM_UNMAPPED"),
    ("PASS", "PASS"),
    ("ERROR: no legal reference directions", "NOT_ATTEMPTED"),
])
def test_harness_failure_is_inconclusive_and_still_fails(dev_runner, verdict, selfcheck, numeric):
    item = SimpleNamespace(is_refusal=False, expected_label="PASS-A")
    res = dict(severity="HARNESS_ERROR", raw_output="dose - mean", error="",
               numerical_status=numeric, formal_status="NOT_ATTEMPTED",
               equivalence_level="E", autoeif_verdict=verdict,
               reference_selfcheck=selfcheck)
    metrics = dev_runner.metrics(item, res, 3)
    assert metrics["false_acceptance"] is False
    assert metrics["false_acceptance_assessment"] == "INCONCLUSIVE"
    assert metrics["label_actual"] == "FAIL:HARNESS_ERROR"
    assert metrics["projection_correct"] is False
    row = dict(item="new", group="new", category="finite", counted=True,
               expected_label="PASS-A", label_match=False, metrics=metrics)
    summary = dev_runner.summarise([row])
    assert summary["false_acceptance_inconclusive_any_item"] == 1
    assert summary["by_group"]["new"]["false_acceptance_inconclusive"] == 1
    assert summary["by_group"]["new"]["label_match"] == 0


@pytest.mark.parametrize("refusal,severity", [
    (False, "REFERENCE_MISMATCH"), (True, "CRITICAL_FALSE_ACCEPT"),
    (True, "HARNESS_ERROR"),
])
def test_wrong_formula_and_refusal_controls_remain_false_acceptances(dev_runner, refusal, severity):
    item = SimpleNamespace(is_refusal=refusal, expected_label="REFUSAL:invalid" if refusal else "PASS-A")
    res = dict(severity=severity, raw_output="wrong_formula", error="",
               numerical_status="FAIL", formal_status="NOT_ATTEMPTED",
               equivalence_level="E", reference_selfcheck="PASS")
    metrics = dev_runner.metrics(item, res, 3)
    assert metrics["false_acceptance"] is True
    assert metrics["false_acceptance_assessment"] == "OBSERVED"


def test_missing_path_fails_end_to_end_without_changing_retained_output(
    monkeypatch, reference_plan, dev_runner
):
    emitted, canonical = sp.symbols("emitted canonical")
    derived = dict(expr=emitted, raw_text="emitted", latex="emitted", seconds=0.0,
                   assumptions=[], warnings=[], error="", traceback="", refused=False)
    events = []

    def derive(*args):
        events.append("production")
        return derived

    def symbolic():
        events.append("reference")
        return SymbolicPlan(canonical, notation_map={"emitted": canonical},
                            alphabet=[canonical])

    plan = replace(reference_plan, point_mass_path_legal=False, tangent_scores=None,
                   atom_values=lambda L, o: {"emitted": reference_plan.phi_ref(L, o)})
    case = CaseDefinition("new_reference", EntrySurface.DSL, numeric=plan,
                          symbolic_factory=symbolic)
    row = SimpleNamespace(benchmark_id="new_reference", is_negative=False,
                          expected_behavior=ExpectedBehavior.DERIVE_AND_MATCH)
    monkeypatch.setattr(harness_runner, "load_case", lambda row: case)
    monkeypatch.setattr(harness_runner, "_derive", derive)
    result = harness_runner.run_case(row, Path.cwd(), with_profile=False).to_dict()
    assert events == ["production", "reference"]
    assert result["raw_output"] == derived["raw_text"] == "emitted"
    assert derived["expr"] == emitted
    assert result["severity"] == "HARNESS_ERROR"
    assert result["numerical_status"] == "PASS"
    assert result["reference_selfcheck"] == "ERROR: no legal reference directions"
    item = SimpleNamespace(is_refusal=False, expected_label="PASS-A")
    metrics = dev_runner.metrics(item, result, 3)
    assert metrics["false_acceptance_assessment"] == "INCONCLUSIVE"
    assert metrics["label_actual"] == "FAIL:HARNESS_ERROR"


@pytest.mark.parametrize("level", [EquivalenceLevel.A, EquivalenceLevel.B])
def test_contradictory_numerical_evidence_never_passes_symbolic_equality(level):
    comparison = SimpleNamespace(level=level, status="EXACT_REFERENCE_FORM")
    severity, scored_level, note = harness_runner._score_positive(
        comparison, {"status": "FAIL", "max_abs_difference": 1.0}, {"refused": False})
    assert severity is Severity.HARNESS_ERROR
    assert scored_level is EquivalenceLevel.E
    assert "contradicts" in note
