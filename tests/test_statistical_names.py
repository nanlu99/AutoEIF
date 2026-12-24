"""Typed, reference-free discovery of optional statistical display names."""
from __future__ import annotations

from dataclasses import replace

import sympy as sp

from autoeif import RV, E, pipeline
from autoeif._pipeline import compiler
from autoeif._pipeline.compiler import lower
from autoeif.spec import ProblemSpec
from autoeif.statistical_names import (
    discover_statistical_definitions,
    name_statistical_quantities,
)
from autoeif.symbols import reset_registry
from autoeif.target import parse_program


def coord(name):
    return {"op": "coord", "name": name}


def expect(body, over, law="P"):
    return {"op": "expectation", "body": body, "over": over, "law": law}


def conditional_mean():
    return {"op": "conditional_expectation", "law": "P", "body": coord("Y"),
            "given": ["A", "X"]}


def fixed_arms_program():
    arms = {f"Q{arm}": {"kind": "fixed_finite", "coordinates": ["A"],
                         "support": [[arm]], "weights": [1]} for arm in (0, 1)}
    return parse_program({"version": 1, "definitions": {}, "laws": arms,
                          "body": expect({"op": "sub", "args": [
                              expect(conditional_mean(), ["A"], "Q1"),
                              expect(conditional_mean(), ["A"], "Q0")]}, ["X"])})


def test_conditional_square_definition_is_discovered_once_from_repeated_ref():
    conditional = {"op": "conditional_expectation", "law": "P",
                   "body": coord("Y"), "given": ["X"]}
    program = parse_program({"version": 1, "definitions": {"m": conditional},
                             "body": expect({"op": "mul", "args": [
                                 {"op": "ref", "name": "m"},
                                 {"op": "ref", "name": "m"}]}, ["X"])})
    definitions = discover_statistical_definitions(program, ("X", "Y"))
    assert len(definitions) == 1
    definition = definitions[0]
    assert definition.kind == "conditional_mean"
    assert definition.free_args == ("X",)
    assert definition.depends_on_p and definition.law == "P"
    assert definition.to_dict()["definition"]["body"] == coord("Y")
    assert len(definition.source_scopes) >= 2
    assert discover_statistical_definitions(program, ("X", "Y")) == definitions


def test_fixed_q_arms_expose_distinct_p_means_and_event_probabilities():
    program = fixed_arms_program()
    definitions = discover_statistical_definitions(
        program, ("X", "A", "Y"), discrete_coordinates=("X", "A", "Y"))
    means = [definition for definition in definitions if definition.kind == "conditional_mean"]
    probabilities = [definition for definition in definitions
                     if definition.kind == "event_probability"]
    assert len(means) == len(probabilities) == 2
    assert {definition.fixed for definition in means} == {
        (("A", 0),), (("A", 1),)}
    assert {definition.fixed for definition in probabilities} == {
        (("A", 0),), (("A", 1),)}
    assert len({definition.name for definition in definitions}) == 4
    for definition in definitions:
        record = definition.to_dict()["definition"]
        assert definition.free_args == ("X",)
        assert record["law"] == "P" and record["fixed"]["A"] in {"0", "1"}
        assert record["depends_on_p"]
        assert record["free_args"] == ["X"]
        if definition.kind == "conditional_mean":
            assert record["body"] == coord("Y")
        else:
            assert record["body"] is None
            assert record["given"] == ["X"]


def test_p_redraw_shadows_fixed_scope_and_does_not_invent_an_event():
    program = parse_program({"version": 1, "definitions": {},
                             "body": expect(conditional_mean(), ["A", "X"])})
    definitions = discover_statistical_definitions(
        program, ("X", "A", "Y"), discrete_coordinates=("A",))
    assert len(definitions) == 1
    assert definitions[0].kind == "conditional_mean"
    assert definitions[0].fixed == ()
    assert definitions[0].free_args == ("A", "X")


def test_same_p_conditional_reused_under_two_fixed_laws_shares_one_definition():
    arms = {name: {"kind": "fixed_finite", "coordinates": ["A"],
                   "support": [[1]], "weights": [1]} for name in ("Qfirst", "Qsecond")}
    program = parse_program({"version": 1, "definitions": {}, "laws": arms,
                             "body": expect({"op": "add", "args": [
                                 expect(conditional_mean(), ["A"], "Qfirst"),
                                 expect(conditional_mean(), ["A"], "Qsecond")]}, ["X"])})
    definitions = discover_statistical_definitions(
        program, ("X", "A", "Y"), discrete_coordinates=("A",))
    assert len(definitions) == 2  # one P mean and its P event probability
    for definition in definitions:
        assert definition.law == "P" and definition.fixed == (("A", 1),)
        assert any("Qfirst" in scope for scope in definition.source_scopes)
        assert any("Qsecond" in scope for scope in definition.source_scopes)


def test_generated_names_extend_deterministically_on_a_namespace_collision():
    program = fixed_arms_program()
    first = discover_statistical_definitions(
        program, ("X", "A", "Y"), discrete_coordinates=("A",))
    victim = first[0]
    second = discover_statistical_definitions(
        program, ("X", "A", "Y"), discrete_coordinates=("A",),
        reserved_names=(victim.name,))
    replacement = next(definition for definition in second
                       if definition.semantic_sha256 == victim.semantic_sha256)
    assert replacement.name != victim.name
    assert replacement.name.startswith(victim.name)
    assert replacement.to_dict()["definition"] == victim.to_dict()["definition"]


def test_existing_refolder_names_only_the_matching_conditional_mean():
    reset_registry()
    X, Y = RV("X", continuous=False), RV("Y", continuous=False)
    program = parse_program({"version": 1, "definitions": {},
                             "body": expect({"op": "conditional_expectation", "law": "P",
                                             "body": coord("Y"), "given": ["X"]}, ["X"])})
    definitions = discover_statistical_definitions(
        program, ("X", "Y"), discrete_coordinates=("X", "Y"))
    raw = lower(E(Y.symbol(), given=(X.symbol(),)))
    named = name_statistical_quantities(
        raw, definitions, ("X", "Y"), discrete_coordinates=("X", "Y"))
    assert named.status == "NAMED"
    assert named.used == definitions
    assert named.expression == sp.Function(definitions[0].name)(X.symbol())
    assert raw != named.expression


def test_production_candidate_exposes_a_typed_event_probability():
    program = fixed_arms_program()
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": program.to_dict()},
        "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"],
                  "structured_assumptions": [{"kind": "iid"}, *[
                      {"kind": "discrete", "of": name}
                      for name in ("X", "A", "Y")]]}})
    # The production adapter resets the registry, lowers the typed target and
    # runs the real derive/differentiate/sift path with refolding disabled.
    raw, _, _, _ = pipeline._build_and_derive(spec, refold=False)
    definitions = discover_statistical_definitions(
        program, spec.model.observation,
        discrete_coordinates=spec.model.discrete_coordinates)
    probability = next(definition for definition in definitions
                       if definition.kind == "event_probability"
                       and definition.fixed == (("A", 1),))
    named = name_statistical_quantities(
        raw, definitions, ("X", "A", "Y"),
        discrete_coordinates=("X", "A", "Y"))
    assert named.status == "NAMED"
    assert probability in named.used
    assert any(isinstance(node, sp.Function) and type(node).__name__ == probability.name
               for node in sp.preorder_traversal(named.expression))
    assert probability.to_dict()["definition"]["fixed"] == {"A": "1"}
    assert probability.to_dict()["definition"]["given"] == ["X"]
    assert raw != named.expression

    # This is the post-event-evaluation marginal ratio the refolder
    # matches. A different exact event must not acquire the A=1 definition.
    A, X = sp.Symbol("A", real=True), sp.Symbol("X", real=True)
    wrong_event = (compiler._marginal((X,), subs={A: sp.Integer(2)})
                   / compiler._marginal((X,), subs={}))
    refused = name_statistical_quantities(
        wrong_event, (probability,), ("X", "A", "Y"),
        discrete_coordinates=("X", "A", "Y"))
    assert refused.status == "REFOLDING_INCOMPLETE"
    assert refused.expression is wrong_event


def test_no_match_preserves_raw_expression_without_claiming_named_equality():
    definitions = discover_statistical_definitions(
        fixed_arms_program(), ("X", "A", "Y"), discrete_coordinates=("A",))
    raw = sp.Integer(7)
    named = name_statistical_quantities(raw, definitions, ("X", "A", "Y"),
                                        discrete_coordinates=("A",))
    assert named.status == "REFOLDING_INCOMPLETE"
    assert named.expression is raw
    assert named.used == ()


def test_compact_event_probability_needs_exact_density_bindings():
    program = fixed_arms_program()
    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": program.to_dict()},
        "model": {"kind": "nonparametric", "observation": ["X", "A", "Y"],
                  "structured_assumptions": [{"kind": "iid"}, *[
                      {"kind": "discrete", "of": name} for name in ("X", "A", "Y")]]},
    })
    compact, _, _, derived = pipeline._build_and_derive(spec)
    definitions = discover_statistical_definitions(
        program, spec.model.observation,
        discrete_coordinates=spec.model.discrete_coordinates)
    probability = next(definition for definition in definitions
                       if definition.kind == "event_probability"
                       and definition.fixed == (("A", 1),))
    bindings = derived.density_bindings
    numerator = next(binding for binding in bindings.values()
                     if binding.coordinates == ("X", "A"))
    assert numerator.integrated_out == ("Y",)
    valid = name_statistical_quantities(
        compact, definitions, spec.model.observation,
        discrete_coordinates=spec.model.discrete_coordinates,
        density_bindings=bindings)
    assert probability in valid.used

    absent = name_statistical_quantities(
        compact, definitions, spec.model.observation,
        discrete_coordinates=spec.model.discrete_coordinates,
        density_bindings={})
    assert probability not in absent.used
    for mutant in (
        replace(numerator, base="fixed_Q"),
        replace(numerator, integrated_out=("A",)),
        replace(numerator, modality=("continuous", "discrete")),
        replace(numerator, definition_srepr="unrelated definition"),
    ):
        changed = dict(bindings)
        changed[numerator.name] = mutant
        refused = name_statistical_quantities(
            compact, definitions, spec.model.observation,
            discrete_coordinates=spec.model.discrete_coordinates,
            density_bindings=changed)
        assert probability not in refused.used
