"""Pure definition/scope controls, not source differentiation or Lean acceptance."""
import json
import os
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction as F
from pathlib import Path

import pytest
import sympy as sp

from autoeif import RV, E, Fixed, Prob, pipeline
from autoeif.dsl import Nuisance as Declaration
from autoeif.formal.lean_names import naming_scope
from autoeif.formal.selected_target_codegen import (
    SelectedSource,
    SelectedSourceUnsupported,
    bind_selected_source,
    render_selected_ir,
    selected_requires_binary,
    selected_source_for,
    selected_source_term,
    selected_target_derivative_contract,
)
from autoeif.ir import (
    Add,
    Const,
    Density,
    EventCondExp,
    Exp,
    Expectation,
    Mul,
    Nuisance,
    Obs,
    Pow,
    ScalarParam,
    from_sympy,
)
from autoeif.spec import ProblemSpec
from autoeif.symbols import reset_registry

ORIGINAL = Path(__file__).resolve().parents[1] / "examples/specs/mar_mean_aipw.json"


def _spec(names=("Y", "R", "Z")):
    data = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    for role, name in zip(("outcome", "indicator", "covariate"), names):
        data["estimand"][role] = name
    data["model"]["observation"] = list(names)
    return ProblemSpec.from_dict(data)


def _declarations(source, names=("probability", "regression"), *, marginal=False):
    outcome = RV(source.outcome)
    indicator = RV(source.indicator, continuous=False)
    given = tuple(RV(name) for name in source.given)
    event = sp.Eq(indicator.symbol(), sp.Rational(source.level.numerator, source.level.denominator))
    conditions = tuple(value.symbol() for value in given)
    probability = Declaration(names[0], Prob(event, given=conditions))
    regression = Declaration(names[1], E(outcome, given=(event, *conditions)))
    declared = (probability, regression)
    if marginal:
        declared += (Declaration("density_alias", ("marginal", given)),)
    return declared


@pytest.mark.parametrize("names", [("Y", "R", "Z"), ("W", "A", "B")])
def test_actual_named_constructor_declarations_and_retained_ir_render(names):
    spec = _spec(names)
    raw, nuisance_names, parameters, derived = pipeline._build_and_derive(spec)
    source = selected_source_for(spec)
    view = bind_selected_source(source, tuple(derived.nuisances))
    candidate = from_sympy(raw, nuisance_names=nuisance_names, param_names=parameters,
                          density_bindings=derived.density_bindings)
    derivative = from_sympy(derived.compiled_derivative, nuisance_names=nuisance_names,
                           param_names=parameters, density_bindings=derived.density_bindings)
    for actual in (candidate, derivative):
        rendered = render_selected_ir(view, actual)
        assert names[0] in rendered and names[1] in rendered and names[2] in rendered
        assert "MeasurableSpace.comap" in rendered and "∂" in rendered
        assert "mu1 " not in rendered and "pi " not in rendered
    contract = selected_target_derivative_contract(spec, candidate, derivative, view)
    assert len(contract.bindings) == 4
    assert contract.bindings[0].endswith(f"= (fun ω => {render_selected_ir(view, candidate)})")
    assert contract.bindings[2].endswith(f"= (fun ω => {render_selected_ir(view, derivative)})")
    assert selected_source_term(source, "Q") in contract.bindings[3]
    assert selected_source_term(source, "AutoEIF.PsiDeriv.affinePath P s t") in contract.expected_type
    configured = os.environ.get("AUTOEIF_SELECTED_IR_CAPTURE")
    if configured:
        destination = Path(configured)
        assert destination.is_absolute() and destination.is_dir()
        assert not destination.is_symlink()
        payload = {"original_fixture": str(ORIGINAL.relative_to(ORIGINAL.parents[2])),
                   "source_roles": {"outcome": source.outcome, "indicator": source.indicator,
                                    "given": list(source.given), "law": source.law},
                   "coordinates": list(names), "candidate_ir": candidate.serialize(),
                   "derivative_ir": derivative.serialize(),
                   "candidate_lean": render_selected_ir(view, candidate),
                   "derivative_lean": render_selected_ir(view, derivative),
                   "original_source_lean": selected_source_term(source, "Q"),
                   "scope": "actual_builder_diagnostic_only_not_a_certificate"}
        # Exclusive named text artifact; never overwrite an earlier diagnostic.
        with (destination / f"selected-{names[0]}.json").open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")


def test_alias_definitions_not_familiar_names_determine_meanings_and_inverse_domain():
    source = selected_source_for(_spec())
    # Deliberately reverse the usual names. The source meanings must not swap.
    declarations = _declarations(source, ("mu1", "pi"))
    view = bind_selected_source(source, declarations)
    probability, regression = Nuisance("mu1", (Obs("Z"),)), Nuisance("pi", (Obs("Z"),))
    assert render_selected_ir(view, probability) == render_selected_ir(view, source.propensity)
    assert render_selected_ir(view, regression) == render_selected_ir(view, source.regression)
    assert "⁻¹" in render_selected_ir(view, Pow(probability, -1))
    with pytest.raises(SelectedSourceUnsupported, match="propensity-domain"):
        render_selected_ir(view, Pow(regression, -1))


def test_actual_ir_scalar_and_expectation_render_without_answer_substitution():
    source = selected_source_for(_spec())
    view = bind_selected_source(source, _declarations(source))
    actual = Add((Mul((Const(F(7)), Nuisance("regression", (Obs("Z"),)))),
                  Pow(Nuisance("probability", (Obs("Z"),)), -2), ScalarParam(source.scalar)))
    rendered = render_selected_ir(view, actual)
    assert "(7 : ℝ)" in rendered and "-2 : ℤ" in rendered
    assert selected_source_term(source, "P") in rendered
    assert render_selected_ir(view, ScalarParam(source.scalar)) == selected_source_term(source, "P")
    assert "∫" in render_selected_ir(view, Expectation(Nuisance("regression", (Obs("Z"),))))
    assert not hasattr(view, "formal_status") and not hasattr(view, "candidate")


def test_source_is_independent_of_aliases_and_all_law_occurrences_move():
    source = selected_source_for(_spec())
    before = selected_source_term(source, "Q")
    view = bind_selected_source(source, _declarations(source))
    render_selected_ir(view, Const(F(13)))
    assert selected_source_term(source, "Q") == before
    assert before.count("(Q)") == 3 and "∂(Q)" in before
    assert "R" in before and "Y" in before and "comap Z" in before
    assert "regression" not in before and "probability" not in before
    assert selected_source_term(source, "AutoEIF.PsiDeriv.affinePath P s t").count(
        "AutoEIF.PsiDeriv.affinePath P s t") == 3


@pytest.mark.parametrize("change", ["outcome", "event", "given", "over", "parameter"])
def test_wrong_actual_regression_definition_refuses(change):
    source = selected_source_for(_spec())
    y, r, z = RV("Y"), RV("R", continuous=False), RV("Z")
    event = sp.Eq(r.symbol(), 0 if change == "event" else 1)
    target = r if change == "outcome" else y
    given = (event, y.symbol() if change == "given" else z.symbol())
    expression = E(target, given=given, over=(z,) if change == "over" else ())
    parameters = (sp.Symbol("a", real=True),) if change == "parameter" else ()
    declaration = Declaration("regression", expression, params=parameters)
    with pytest.raises(SelectedSourceUnsupported, match="definition|scope|parameterized"):
        bind_selected_source(source, (declaration,))


@pytest.mark.parametrize("change", ["event", "given", "extra_given"])
def test_constant_level_probability_validates_actual_event_and_conditioning(change):
    source = selected_source_for(_spec())
    y, r, z = RV("Y"), RV("R", continuous=False), RV("Z")
    event = sp.Eq(r.symbol(), 0 if change == "event" else 1)
    given = (y.symbol(),) if change == "given" else (z.symbol(),)
    if change == "extra_given":
        given += (y.symbol(),)
    declaration = Declaration("probability", Prob(event, given=given))
    with pytest.raises(SelectedSourceUnsupported, match="event/given"):
        bind_selected_source(source, (declaration,))


def test_fixed_law_and_non_discrete_profiles_do_not_become_current_p_aliases():
    source = selected_source_for(_spec())
    fixed = Fixed("external_probability")
    with pytest.raises(SelectedSourceUnsupported, match="actual current-P"):
        bind_selected_source(source, (fixed,))
    with pytest.raises(SelectedSourceUnsupported, match="current-P typed source"):
        bind_selected_source(source, (Declaration("probability", fixed),))
    for change in ({"law": "Q"}, {"event_measure": "Lebesgue"}):
        with pytest.raises(SelectedSourceUnsupported, match="current-P fixed discrete"):
            replace(source, **change)


def test_argument_order_is_validated_and_scope_is_not_inferred_from_head_name():
    source = SelectedSource("Y", "R", ("W", "Z"), ("Y", "R", "W", "Z"))
    view = bind_selected_source(source, _declarations(source))
    valid = Nuisance("probability", (Obs("W"), Obs("Z")))
    assert "comap" in render_selected_ir(view, valid)
    for arguments in ((Obs("Z"), Obs("W")), (Obs("Y"),), (), (Const(F(1)),)):
        with pytest.raises(SelectedSourceUnsupported, match="argument scope/order"):
            render_selected_ir(view, Nuisance("probability", arguments))


def test_noncanonical_declared_condition_order_is_not_silently_rebound():
    source = SelectedSource("Y", "R", ("W", "Z"), ("Y", "R", "W", "Z"))
    y, r, w, z = RV("Y"), RV("R", continuous=False), RV("W"), RV("Z")
    event = sp.Eq(r.symbol(), 1)
    probability = Declaration("probability", Prob(event, given=(z.symbol(), w.symbol())))
    regression = Declaration("regression", E(y, given=(event, z.symbol(), w.symbol())))
    for declaration in (probability, regression):
        with pytest.raises(SelectedSourceUnsupported, match="given"):
            bind_selected_source(source, (declaration,))


def test_conflicting_definitions_refuse_even_after_global_registry_changes():
    source = selected_source_for(_spec())
    first = _declarations(source, ("shared", "original_mean"))[0]
    reset_registry()
    second = _declarations(source, ("other_probability", "shared"))[1]
    with pytest.raises(SelectedSourceUnsupported, match="conflicting actual definitions"):
        bind_selected_source(source, (first, second))


def test_snapshot_is_immutable_and_does_not_read_a_later_registry():
    source = selected_source_for(_spec())
    declarations = _declarations(source)
    view = bind_selected_source(source, declarations)
    actual = Nuisance("regression", (Obs("Z"),))
    before = render_selected_ir(view, actual)
    reset_registry()
    Declaration("regression", E(RV("different_outcome"), given=(RV("different_given"),)))
    assert render_selected_ir(view, actual) == before
    with pytest.raises(FrozenInstanceError):
        view.source = source
    with pytest.raises(SelectedSourceUnsupported, match="frozen tuple"):
        bind_selected_source(source, list(declarations))


@pytest.mark.parametrize("node", [
    Nuisance("pi", (Obs("Z"),)), Nuisance("unknown", (Obs("Z"),)),
    Nuisance("probability", (Obs("Y"),)), Nuisance("density_alias", (Obs("Z"),)),
    ScalarParam("other_scalar"), Obs("undeclared"), Density("Z", Obs("Z")),
    Exp(Obs("Y")), Pow(Obs("Y"), -1),
    EventCondExp(Obs("Y"), (("R", Const(F(0))),), ("Z",)),
])
def test_unknown_misscoped_or_unsupported_ir_never_reaches_opaque_fallback(node):
    source = selected_source_for(_spec())
    view = bind_selected_source(source, _declarations(source, marginal=True))
    with pytest.raises(SelectedSourceUnsupported):
        render_selected_ir(view, node)


def _contract_inputs(names=("Y", "R", "Z")):
    spec = _spec(names)
    source = selected_source_for(spec)
    view = bind_selected_source(source, _declarations(source))
    probability = Nuisance("probability", tuple(Obs(name) for name in source.given))
    regression = Nuisance("regression", tuple(Obs(name) for name in source.given))
    residual = Add((Obs(source.outcome), Mul((Const(F(-1)), regression))))
    uncentered = Add((regression, Mul((source.event, Pow(probability, -1), residual))))
    candidate = Add((uncentered, Mul((Const(F(-1)), ScalarParam(source.scalar)))))
    derivative = Add((uncentered, Mul((Const(F(-1)), Expectation(uncentered)))))
    return spec, view, candidate, derivative


@pytest.mark.parametrize("names", [("Y", "R", "Z"), ("W", "A", "B")])
def test_binary_support_tracks_raw_ir_not_source_event_or_alias_internals(names):
    _, view, candidate, derivative = _contract_inputs(names)
    source = view.source
    assert not selected_requires_binary(view, candidate, derivative)
    for node in (source.event, source.propensity, source.numerator, source.regression,
                 Nuisance("probability", tuple(Obs(name) for name in source.given)),
                 Expectation(source.event)):
        assert not selected_requires_binary(view, node)
    raw = Obs(source.indicator)
    assert selected_requires_binary(view, raw)
    assert selected_requires_binary(view, candidate, Expectation(Mul((Const(F(2)), raw))))
    assert selected_requires_binary(view, Add((candidate, raw)), derivative)


def test_binary_support_validation_does_not_short_circuit_unsupported_actual_ir():
    _, view, _, _ = _contract_inputs()
    with pytest.raises(SelectedSourceUnsupported, match="unbound or unsupported"):
        selected_requires_binary(view, Obs("R"), Nuisance("unknown", (Obs("Z"),)))
    for nodes in ((), (None,)):
        with pytest.raises(SelectedSourceUnsupported, match="actual selected-source IR"):
            selected_requires_binary(view, *nodes)


@pytest.mark.parametrize("names", [("Y", "R", "Z"), ("W", "A", "B")])
def test_selected_contract_binds_actual_ir_and_original_moving_law_with_open_premises(names):
    spec, view, candidate, derivative = _contract_inputs(names)
    contract = selected_target_derivative_contract(spec, candidate, derivative, view)
    source = view.source
    expected = contract.expected_type
    curve = selected_source_term(source, "AutoEIF.PsiDeriv.affinePath P s t")
    assert curve in expected and curve.count("AutoEIF.PsiDeriv.affinePath P s t") == 3
    assert "HasDerivAt" in expected and "IsEfficientInfluenceFunction" in expected
    assert "affinePath P s 0 = P" in expected and "AbsolutelyContinuous" in expected
    assert "hIg : Integrable" in expected and "hD : ∀ᵐ ω ∂P, ε ≤" in expected
    assert "hε : 0 < ε" in expected and "hh : MemLp (hRepr P" in expected
    assert f"hR : Measurable {source.indicator}" in expected
    assert f"hZ : Measurable {source.given[0]}" in expected
    assert "hbinary" not in expected and "psiFun" not in expected
    assert len(contract.bindings) == 4 and contract.statement_names == ("psiFun",)
    assert contract.bindings[0].endswith(f"= (fun ω => {render_selected_ir(view, candidate)})")
    assert "_root_.innerSL" in contract.bindings[1] and "hh.toLp (hRepr P" in contract.bindings[1]
    assert contract.bindings[2].endswith(f"= (fun ω => {render_selected_ir(view, derivative)})")
    assert contract.bindings[3].endswith(selected_source_term(source, "Q"))
    assert contract.bindings[3].count("(Q)") == 3


@pytest.mark.parametrize("changed,index", [("candidate", 0), ("derivative", 2)])
def test_selected_contract_is_sensitive_to_each_actual_ir_object(changed, index):
    spec, view, candidate, derivative = _contract_inputs()
    baseline = selected_target_derivative_contract(spec, candidate, derivative, view)
    if changed == "candidate":
        candidate = Mul((Const(F(-1)), candidate))
    else:
        derivative = Mul((Const(F(-1)), derivative))
    altered = selected_target_derivative_contract(spec, candidate, derivative, view)
    assert altered.bindings[index] != baseline.bindings[index]
    assert altered.bindings[3] == baseline.bindings[3]
    assert altered.expected_type == baseline.expected_type


@pytest.mark.parametrize("changed", ["candidate", "derivative"])
def test_selected_contract_adds_binary_support_only_for_raw_coordinate(changed):
    spec, view, candidate, derivative = _contract_inputs()
    if changed == "candidate":
        candidate = Add((candidate, Obs("R")))
    else:
        derivative = Add((derivative, Obs("R")))
    contract = selected_target_derivative_contract(spec, candidate, derivative, view)
    binary = "(hbinary : ∀ ω, R ω = 0 ∨ R ω = 1)"
    assert binary in contract.expected_type
    assert binary in contract.bindings[0] and binary in contract.bindings[1]
    assert "hbinary" not in contract.bindings[2] and "hbinary" not in contract.bindings[3]


def test_selected_contract_uses_snapshot_without_generator_registry_or_rederivation(monkeypatch):
    from autoeif.formal import selected_certificate_codegen

    spec, view, candidate, derivative = _contract_inputs()
    baseline = selected_target_derivative_contract(spec, candidate, derivative, view)

    def forbidden(*args, **kwargs):
        raise AssertionError("independent selected contract consulted a proof proposer or rederived")

    monkeypatch.setattr(selected_certificate_codegen, "generate_selected_artifact", forbidden)
    monkeypatch.setattr(pipeline, "_build_and_derive", forbidden)
    reset_registry()
    Declaration("regression", E(RV("different_outcome"), given=(RV("different_given"),)))
    assert selected_target_derivative_contract(spec, candidate, derivative, view) == baseline
    with pytest.raises(FrozenInstanceError):
        view.aliases = ()


def test_selected_contract_refuses_absent_or_mismatched_frozen_inputs():
    spec, view, candidate, derivative = _contract_inputs()
    with pytest.raises(SelectedSourceUnsupported, match="retained compiled derivative"):
        selected_target_derivative_contract(spec, candidate, None, view)
    with pytest.raises(SelectedSourceUnsupported, match="immutable selected bindings"):
        selected_target_derivative_contract(spec, candidate, derivative, None)
    other = selected_source_for(_spec(("W", "A", "B")))
    wrong = bind_selected_source(
        other, _declarations(other, ("other_probability", "other_regression")))
    with pytest.raises(SelectedSourceUnsupported, match="supplied source"):
        selected_target_derivative_contract(spec, candidate, derivative, wrong)
    mutable = replace(view, aliases=list(view.aliases))
    with pytest.raises(SelectedSourceUnsupported, match="immutable selected bindings"):
        selected_target_derivative_contract(spec, candidate, derivative, mutable)
    forged = replace(view, aliases=(replace(view.aliases[0], definition=Const(F(13))),))
    with pytest.raises(SelectedSourceUnsupported, match="original source definition"):
        selected_target_derivative_contract(spec, candidate, derivative, forged)


@pytest.mark.parametrize("changed", ["candidate", "derivative"])
@pytest.mark.parametrize("node", [Nuisance("unknown", (Obs("Z"),)),
                                 Nuisance("regression", (Obs("Y"),)),
                                 Pow(Obs("Y"), -1), ScalarParam("other_scalar")])
def test_selected_contract_refuses_unsupported_ir_in_either_independent_input(changed, node):
    spec, view, candidate, derivative = _contract_inputs()
    if changed == "candidate":
        candidate = node
    else:
        derivative = node
    with pytest.raises(SelectedSourceUnsupported):
        selected_target_derivative_contract(spec, candidate, derivative, view)


@pytest.mark.parametrize("coordinate", ["hRepr", "candidate", "g", "by"])
def test_selected_contract_spells_names_the_certificate_uses(coordinate):
    spec, view, candidate, derivative = _contract_inputs(("Y", "R", coordinate))
    with naming_scope("expression_target_derivative_full_tangent"):
        contract = selected_target_derivative_contract(spec, candidate, derivative, view)
    spelled = coordinate + "_c"
    expected = contract.expected_type
    assert f"{spelled} : Ω → ℝ" in expected and f"hZ : Measurable {spelled}" in expected
    assert f"Measurable {coordinate} " not in expected + " "
