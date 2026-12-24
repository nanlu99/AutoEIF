"""Reference validation for existing factorized restricted-equivalence scoring."""
from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from types import SimpleNamespace

import pytest

from benchmarks.literature_eif.harness import runner
from benchmarks.literature_eif.harness.case import NumericPlan, case
from benchmarks.literature_eif.harness.dgp import FiniteLaw
from benchmarks.literature_eif.harness.restricted import ESTABLISHED, score_restricted
from benchmarks.literature_eif.harness.status import EquivalenceLevel, ExpectedBehavior, Severity
from benchmarks.literature_eif.harness.typed_atoms import typed_atom_values


@pytest.fixture(params=["quadratic_two_coordinates", "product_three_coordinates"])
def restricted_case(request, tmp_path):
    if request.param == "quadratic_two_coordinates":
        coordinates = ("Dose", "Amplitude")
        values = ((F(0), F(3)), (F(-2), F(1), F(4)))
        powers = ("Amplitude", "Dose", "Dose")
        probabilities = [
            ((F(2, 7), F(5, 7)), (F(1, 6), F(1, 3), F(1, 2))),
            ((F(3, 5), F(2, 5)), (F(3, 8), F(1, 4), F(3, 8)))]
    else:
        coordinates = ("Right", "Auxiliary", "Left")
        values = ((F(-3), F(2)), (F(1), F(4)), (F(-1), F(2)))
        powers = ("Left", "Auxiliary", "Right")
        probabilities = [
            ((F(1, 5), F(4, 5)), (F(3, 7), F(4, 7)), (F(2, 3), F(1, 3))),
            ((F(3, 4), F(1, 4)), (F(1, 6), F(5, 6)), (F(2, 5), F(3, 5)))]
    indices = tuple(product(*(range(len(v)) for v in values)))
    laws = []
    for j, probabilities_by_coordinate in enumerate(probabilities):
        support = {}
        for index in indices:
            point = tuple(values[k][i] for k, i in enumerate(index))
            mass = F(1)
            for k, i in enumerate(index):
                mass *= probabilities_by_coordinate[k][i]
            support[point] = mass
        laws.append(FiniteLaw.from_mapping(coordinates, support, f"nonuniform-{j}"))
    assert all(mass > 0 for law in laws for mass in law.masses)

    def functional_value(observation):
        value = F(1)
        for coordinate in powers:
            value *= observation[coordinate]
        return value

    def psi(law):
        return law.expect(functional_value)

    def reference(law, observation):
        return functional_value(observation) - psi(law)

    spec = {"estimand": {"kind": "expression", "program": {
        "version": 1, "definitions": {}, "body": {"op": "expectation",
            "law": "P", "over": list(coordinates),
            "body": {"op": "mul", "args": [{"op": "coord", "name": name} for name in powers]}}}},
        "model": {"kind": "factorized", "observation": list(coordinates),
            "conditional_independence": "declared",
            "factors": [{"of": name, "given": [], "status": "unrestricted"} for name in coordinates]}}
    path = tmp_path / "novel_restricted.json"
    path.write_text(json.dumps(spec))
    plan = NumericPlan(laws, psi, reference, atom_values=typed_atom_values,
                       point_mass_path_legal=False, rational_model_evaluation=True)
    definition = case(benchmark_id="novel_restricted", surface="typed_spec",
                      spec_path=path.name, numeric=plan, restricted_model="typed_spec")
    return definition, plan, tmp_path


def check(monkeypatch, restricted_case, plan=None, mutation=None):
    definition, original_plan, directory = restricted_case
    definition = replace(definition, numeric=plan or original_plan)
    monkeypatch.setattr(runner, "load_case", lambda row: definition)
    if mutation is not None:
        original = runner._derive
        def changed(*args, **kwargs):
            actual = dict(original(*args, **kwargs))
            actual["expr"] = mutation(actual["expr"])
            return actual
        monkeypatch.setattr(runner, "_derive", changed)
    row = SimpleNamespace(benchmark_id=definition.benchmark_id, is_negative=False,
                          expected_behavior=ExpectedBehavior.DERIVE_AND_MATCH)
    return runner.run_case(row, directory, with_profile=False).to_dict()


def test_novel_restricted_pipeline_reference_is_validated_on_its_model(monkeypatch, restricted_case):
    result = check(monkeypatch, restricted_case)
    assert result["severity"] == "PASS_RESTRICTED_TANGENT_EQUIVALENT", result
    assert result["equivalence_level"] == "B"
    assert result["reference_selfcheck"] == "PASS"
    assert result["numerical_status"] == "FAIL"  # ordinary unprojected pointwise comparison
    assert result["numerical"]["ordinary_reference_selfcheck"] == "ERROR: no legal reference directions"
    assert result["numerical"]["reference_validation_scope"] == "DECLARED_TANGENT"
    record = result["restricted_comparison"]
    assert record["status"] == ESTABLISHED and not record["full_model_claim"]
    assert record["generic_law"]["reference_mean_zero"]
    assert record["generic_law"]["reference_derivative_identity"]
    assert all(law["reference_mean_zero"] and law["reference_derivative_identity"]
               for law in record["finite_laws"]["per_law"])


@pytest.mark.parametrize("fault", ["reference_constant", "reference_scale", "wrong_functional",
                                  "incomplete", "explicit_empty_scores", "invalid_scores", "unmapped"])
def test_invalid_reference_or_incomplete_plan_is_not_upgraded(monkeypatch, restricted_case, fault):
    _, plan, _ = restricted_case
    if fault == "reference_constant":
        changed = replace(plan, phi_ref=lambda law, observation: plan.phi_ref(law, observation) + 1)
    elif fault == "reference_scale":
        changed = replace(plan, phi_ref=lambda law, observation: 2 * plan.phi_ref(law, observation))
    elif fault == "wrong_functional":
        changed = replace(plan, psi=lambda law: 2 * plan.psi(law))
    elif fault == "incomplete":
        changed = replace(plan, rational_model_evaluation=False)
    elif fault == "invalid_scores":
        changed = replace(plan, tangent_scores=lambda law: [lambda observation: F(1)])
    elif fault == "explicit_empty_scores":
        changed = replace(plan, tangent_scores=lambda law: [])
    else:
        changed = replace(plan, atom_values=lambda law, observation, atoms: {})
    result = check(monkeypatch, restricted_case, plan=changed)
    assert result["severity"] == "HARNESS_ERROR", result
    assert result["reference_selfcheck"] != "PASS"


def test_off_model_law_is_not_upgraded(monkeypatch, restricted_case):
    _, plan, _ = restricted_case
    law = plan.laws[0]
    masses = list(law.masses)
    transfer = min(masses[0], masses[1]) / 2
    masses[0] += transfer
    masses[1] -= transfer
    broken = FiniteLaw(law.coords, law.atoms, tuple(masses), "outside_product_model")
    result = check(monkeypatch, restricted_case, plan=replace(plan, laws=[broken]))
    assert result["severity"] == "HARNESS_ERROR", result
    assert result["restricted_comparison"]["status"] != ESTABLISHED
    assert result["reference_selfcheck"] != "PASS"


@pytest.mark.parametrize("amount", [F(1), F(-2, 3)])
def test_wrong_projection_is_not_upgraded(monkeypatch, restricted_case, amount):
    result = check(monkeypatch, restricted_case, mutation=lambda expression: expression + amount)
    assert result["severity"] == "HARNESS_ERROR", result
    assert result["restricted_comparison"]["status"] != ESTABLISHED
    assert result["reference_selfcheck"] != "PASS"


@pytest.mark.parametrize("level", [EquivalenceLevel.A, EquivalenceLevel.B])
def test_established_projection_never_overrides_ordinary_symbolic_numeric_contradiction(
    monkeypatch, restricted_case, level
):
    result = check(monkeypatch, restricted_case)
    assert result["restricted_comparison"]["status"] == ESTABLISHED
    comparison = SimpleNamespace(level=level, status="EXACT_REFERENCE_FORM")
    severity, scored_level, note = runner._score_positive(
        comparison, result["numerical"], {"refused": False})
    assert severity is Severity.HARNESS_ERROR and "contradicts" in note
    actual = score_restricted(result["restricted_comparison"], severity, scored_level, note)
    assert actual[:2] == (Severity.HARNESS_ERROR, EquivalenceLevel.E)


@pytest.mark.parametrize("removed", ["finite_laws", "generic_law", "finite_reference",
                                   "generic_reference"])
def test_established_label_without_actual_reference_evidence_is_insufficient(
    monkeypatch, restricted_case, removed
):
    from copy import deepcopy

    from benchmarks.literature_eif.harness.restricted import restricted_reference_validated

    result = check(monkeypatch, restricted_case)
    actual = result["restricted_comparison"]
    assert restricted_reference_validated(actual)
    record = deepcopy(actual)
    if removed in ("finite_laws", "generic_law"):
        record.pop(removed)
    elif removed == "finite_reference":
        record["finite_laws"]["per_law"][0].pop("reference_derivative_identity")
    else:
        record["generic_law"].pop("reference_mean_zero")
    assert record["status"] == ESTABLISHED
    assert not restricted_reference_validated(record)
