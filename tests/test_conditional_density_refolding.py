"""Bounded conditional-density pullout without guessing a density's meaning."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product

import pytest
import sympy as sp

from autoeif import RV, density_binding, pipeline
from autoeif.identities.expectation_recognition import normalise_conditional_density_ratios
from autoeif.ir import Const, Density, Mul
from autoeif.numeric import DiscreteLaw, eval_ir
from autoeif.spec import ProblemSpec
from autoeif.symbols import (
    JOINT_DENSITY,
    MARGINAL_DENSITY,
    Expectation,
    Held,
    get_star,
    reset_registry,
)
from autoeif.target import parse_program


def _case(given=("X",), outcome="Y"):
    reset_registry()
    symbols = tuple(RV(name, continuous=False).symbol() for name in (*given, outcome))
    conditioning, response = symbols[:-1], symbols[-1]
    program = parse_program({
        "version": 1,
        "definitions": {},
        "body": {
            "op": "expectation", "over": list(given), "law": "P",
            "body": {"op": "pow", "power": 2, "base": {
                "op": "conditional_expectation", "given": list(given), "law": "P",
                "body": {"op": "add", "args": [
                    {"op": "pow", "power": 2,
                     "base": {"op": "coord", "name": outcome}},
                    {"op": "coord", "name": outcome},
                ]},
            }},
        },
    })
    if len(conditioning) == 1:
        head = MARGINAL_DENSITY[conditioning[0]]
        role = density_binding.RV_MARGINAL
    else:
        head = sp.Function("f_" + "_".join(given))
        role = density_binding.PARTIAL_MARGINAL
    density = head(*conditioning)
    with density_binding.binding_scope() as bindings:
        density_binding.record(
            head.__name__, coordinates=conditioning, integrated_out=(response,),
            role=role, base=JOINT_DENSITY.__name__, perturbed=True,
            definition=sp.Integral(JOINT_DENSITY(*symbols),
                                   (response, -sp.oo, sp.oo)),
        )
    return program, conditioning, response, density, dict(bindings)


def test_additive_kernel_uses_creation_time_marginal_for_one_or_two_given():
    for given, outcome in (("X",), "Y"), (("U", "W"), "V"):
        program, conditioning, response, density, bindings = _case(given, outcome)
        term = (Expectation(response**2 / density, *conditioning)
                + Expectation(response / density, *conditioning))
        expression = density * term
        result, used = normalise_conditional_density_ratios(
            expression, bindings=bindings, source_program=program)
        assert result == (Expectation(response**2, *conditioning)
                          + Expectation(response, *conditioning))
        assert len(used) == 2
        assert {record.binding for record in used} == {bindings[density.func.__name__]}
        assert {record.density_call for record in used} == {density}
        assert {record.original_body for record in used} == {
            response**2 / density, response / density}
        assert {record.rewritten_body for record in used} == {response**2, response}
        assert all(record.given == conditioning for record in used)


def test_own_observation_event_scope_uses_the_same_validated_marginal():
    for given, outcome in (("X",), "Y"), (("U", "W"), "V"):
        program, conditioning, response, density, bindings = _case(given, outcome)
        conditions = tuple(sp.Eq(rv, get_star(rv)) for rv in conditioning)
        density_at_obs = density.func(*tuple(get_star(rv) for rv in conditioning))
        expression = density_at_obs * (
            Expectation(response**2 / density_at_obs, *conditions)
            + Expectation(response / density_at_obs, *conditions))
        result, used = normalise_conditional_density_ratios(
            expression, bindings=bindings, source_program=program)
        assert result == (Expectation(response**2, *conditions)
                          + Expectation(response, *conditions))
        assert len(used) == 2
        assert all(record.density_call == density_at_obs for record in used)
        assert all(record.given == conditions for record in used)


def test_missing_or_conflicting_source_binding_cannot_remove_density():
    program, conditioning, response, density, bindings = _case()
    expression = density * Expectation(response / density, *conditioning)
    binding = next(iter(bindings.values()))
    invalid = (
        {},
        {binding.name: replace(binding, definition_srepr=sp.srepr(sp.Integer(1)))},
        {binding.name: replace(binding, modality=("continuous",))},
        {binding.name: replace(binding, base="fixed_Q")},
        {binding.name: replace(binding, integrated_out=())},
    )
    for table in invalid:
        result, used = normalise_conditional_density_ratios(
            expression, bindings=table, source_program=program)
        assert result == expression and not used


def test_reordered_partial_marginal_binding_is_not_a_new_measure():
    program, conditioning, response, density, bindings = _case(("U", "W"), "V")
    binding = next(iter(bindings.values()))
    backwards = density.func(*reversed(conditioning))
    expression = backwards * Expectation(response / backwards, *conditioning)
    result, used = normalise_conditional_density_ratios(
        expression,
        bindings={binding.name: replace(binding, coordinates=("W", "U"),
                                        modality=tuple(reversed(binding.modality)))},
        source_program=program)
    assert result == expression and not used


def test_split_marginals_cannot_transfer_joint_p_almost_sure_equality():
    _, conditioning, response, density, bindings = _case(("X", "Z"), "Y")
    source = parse_program({
        "version": 1, "definitions": {},
        "body": {"op": "expectation", "law": "P", "over": ["Z"],
                 "body": {"op": "expectation", "law": "P", "over": ["X"],
                          "body": {"op": "conditional_expectation", "law": "P",
                                   "given": ["X", "Z"],
                                   "body": {"op": "coord", "name": "Y"}}}},
    })
    law = DiscreteLaw(("X", "Z", "Y"),
                      ((F(0), F(0), F(0)), (F(0), F(0), F(3)),
                       (F(1), F(1), F(0)), (F(1), F(1), F(3))),
                      (F(1, 8), F(1, 8), F(1, 4), F(1, 2)))
    assert sum((p for row, p in zip(law.support, law.probs)
                if row[0] == 0 and row[1] == 1), F(0)) == 0
    assert (sum((p for row, p in zip(law.support, law.probs) if row[0] == 0), F(0))
            * sum((p for row, p in zip(law.support, law.probs) if row[1] == 1), F(0))) > 0
    expression = density * Expectation(response / density, *conditioning)
    result, used = normalise_conditional_density_ratios(
        expression, bindings=bindings, source_program=source)
    assert result == expression and not used


def test_wrong_point_scope_and_raw_integral_remain_unmodified():
    program, conditioning, response, density, bindings = _case()
    coordinate = conditioning[0]
    alternatives = (
        Expectation(response / density.func(get_star(coordinate)), coordinate),
        Expectation(response / sp.Function(density.func.__name__, real=True)(coordinate),
                    coordinate),
        Expectation(response / density, response),
        Expectation(response / density, sp.Eq(coordinate, sp.Integer(0))),
        Expectation(response / density.func(get_star(response)),
                    sp.Eq(coordinate, get_star(response))),
        Expectation(response / density, Held(coordinate)),
        sp.Integral(response * JOINT_DENSITY(coordinate, response),
                    (response, -sp.oo, sp.oo)),
    )
    for expression in alternatives:
        result, used = normalise_conditional_density_ratios(
            expression, bindings=bindings, source_program=program)
        assert result == expression and not used


def test_fixed_law_program_does_not_admit_current_law_pullout():
    program, conditioning, response, density, bindings = _case()
    fixed_program = parse_program({
        "version": 1, "definitions": {},
        "laws": {"Q": {"kind": "fixed_finite", "coordinates": ["X"],
                       "support": [["0"], ["1"]], "weights": ["1/2", "1/2"]}},
        "body": program.body.to_dict(),
    })
    expression = density * Expectation(response / density, *conditioning)
    result, used = normalise_conditional_density_ratios(
        expression, bindings=bindings, source_program=fixed_program)
    assert result == expression and not used


def _public_spec(given=("X",), outcome="Y"):
    program, *_ = _case(given, outcome)
    coordinates = (*given, outcome)
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": program.to_dict()},
        "model": {"kind": "nonparametric", "observation": list(coordinates),
                  "structured_assumptions": [{"kind": "iid"}, *[
                      {"kind": "discrete", "of": name} for name in coordinates]]},
    })


def _nonuniform_laws(coordinates):
    support = tuple(tuple(map(F, row)) for row in product(
        *((0, 1) for _ in coordinates[:-1]), (0, 3)))
    patterns = (tuple(i + 1 for i in range(len(support))),
                tuple((i * 3) % 7 + 1 for i in range(len(support))))
    return tuple(DiscreteLaw(tuple(coordinates), support,
                             tuple(F(weight, sum(weights)) for weight in weights))
                 for weights in patterns)


def _direct_gradient(law, observation, given):
    """Independent finite-cell arithmetic for E[(E[Y²+Y|given])²]."""
    outcome = law.coords[-1]
    masses = {}
    numerators = {}
    for row, probability in zip(law.support, law.probs):
        point = dict(zip(law.coords, row))
        cell = tuple(point[name] for name in given)
        masses[cell] = masses.get(cell, F(0)) + probability
        numerators[cell] = numerators.get(cell, F(0)) + probability * (
            point[outcome] ** 2 + point[outcome])
    means = {cell: numerators[cell] / mass for cell, mass in masses.items()}
    target = sum((masses[cell] * mean**2 for cell, mean in means.items()), F(0))
    cell = tuple(observation[name] for name in given)
    h = observation[outcome] ** 2 + observation[outcome]
    return 2 * means[cell] * (h - means[cell]) + means[cell] ** 2 - target


def _contains_density(node):
    return isinstance(node, Density) or any(_contains_density(child)
                                            for child in node.children())


@pytest.mark.parametrize("given,outcome", [(("X",), "Y"), (("U", "W"), "V")])
def test_public_additive_conditional_square_uses_actual_source_and_candidate(
        given, outcome, monkeypatch, tmp_path):
    from autoeif.identities import expectation_recognition as recognition

    observed_pullouts = []
    original_normalise = recognition.normalise_conditional_density_ratios

    def record_pullouts(*args, **kwargs):
        expression, pullouts = original_normalise(*args, **kwargs)
        observed_pullouts.extend(pullouts)
        return expression, pullouts

    monkeypatch.setattr(recognition, "normalise_conditional_density_ratios", record_pullouts)
    spec = _public_spec(given, outcome)
    laws = _nonuniform_laws(spec.model.observation)
    result = pipeline.run(spec, laws=laws, skip_formal=True,
                          skip_continuous=True, artifact_dir=tmp_path / "good")
    if result.numerical is None or result.numerical.status != "PASS":
        print("additive candidate:", result.candidate_sympy)
        print("additive density contract:", result.dependency_contract.get("density_bindings"))
        print("additive assumptions:", result.assumptions)
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
    assert result.derivative_node is not None
    assert result.derivative_sha == result.candidate_sha
    assert not _contains_density(result.candidate_node)
    for law in laws:
        for row in law.support:
            observation = dict(zip(law.coords, row))
            assert eval_ir(result.candidate_node, observation, law) == _direct_gradient(
                law, observation, given)
    assumptions = " ".join(result.assumptions).lower()
    assert "conditional" in assumptions and "integrab" in assumptions
    assert "positive" in assumptions and "p-marginal-almost everywhere" in assumptions
    assert observed_pullouts
    expected_subjects = {
        sp.srepr(sp.Tuple(subject, *pullout.given)): str(sp.Tuple(subject, *pullout.given))
        for pullout in observed_pullouts
        for subject in (pullout.density_call, pullout.original_body,
                        pullout.rewritten_body)
    }
    conditions = [condition for condition in result.dependency_contract["conditions"]
                  if condition["origin"] == "conditional_density_pullout"]
    assert {condition["target_srepr"]: condition["target_display"]
            for condition in conditions} == expected_subjects
    assert all(condition["kind"] == "open_condition" and not condition["discharged"]
               for condition in conditions)

    # The derived representer is retained before a candidate override.  A
    # sign mutation is rejected by the independent finite-law checker.
    bad = pipeline.run(spec, laws=laws, candidate_override=Mul((Const(F(-1)),
                       result.candidate_node)), skip_formal=True,
                       skip_continuous=True, artifact_dir=tmp_path / "bad")
    assert bad.derivative_sha == result.derivative_sha
    assert bad.candidate_sha != result.candidate_sha
    assert bad.numerical is not None and bad.numerical.status == "FAIL", bad.to_dict()


def test_public_raw_and_named_routes_never_use_pullout(monkeypatch, tmp_path):
    from autoeif.identities import expectation_recognition as recognition

    def forbidden(*args, **kwargs):
        raise AssertionError("raw or named route called conditional-density pullout")

    monkeypatch.setattr(recognition, "normalise_conditional_density_ratios", forbidden)
    monkeypatch.setattr(pipeline, "normalise_conditional_density_ratios", forbidden,
                        raising=False)
    spec = _public_spec()
    laws = _nonuniform_laws(spec.model.observation)
    raw = pipeline.run(spec, laws=laws, refold=False, skip_formal=True,
                       skip_continuous=True, artifact_dir=tmp_path / "raw")
    assert raw.numerical is not None and raw.numerical.status == "PASS", raw.to_dict()
    for law in laws:
        for row in law.support:
            observation = dict(zip(law.coords, row))
            assert eval_ir(raw.candidate_node, observation, law) == _direct_gradient(
                law, observation, ("X",))
    named = ProblemSpec.from_dict({
        "estimand": {"kind": "mean", "of": "Y"},
        "model": {"kind": "nonparametric", "observation": ["Y"],
                  "structured_assumptions": [{"kind": "iid"}]},
    })
    mean_law = DiscreteLaw(("Y",), ((F(0),), (F(3),)), (F(1, 3), F(2, 3)))
    result = pipeline.run(named, laws=[mean_law], skip_formal=True,
                          skip_continuous=True, artifact_dir=tmp_path / "named")
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
