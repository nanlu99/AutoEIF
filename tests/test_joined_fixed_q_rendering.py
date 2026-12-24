"""Source/cell rendering of fixed-Q sources; it adds no formal route and no certificate."""
from dataclasses import replace
from fractions import Fraction as F

import pytest
from test_joined_conditional_integration import _law, _source

from autoeif import pipeline
from autoeif.bundle import spec_record
from autoeif.formal import routes
from autoeif.formal.conditional_target_codegen import fixed_q_source_shape, render_fixed_q_ir
from autoeif.formal.lean_codegen import CoordMap
from autoeif.ir import (
    Add,
    CondExp,
    Const,
    Density,
    EventCondExp,
    Expectation,
    Indicator,
    Mul,
    Nuisance,
    Obs,
    Pow,
    RawBound,
    candidate_hash,
)
from autoeif.spec import ProblemSpec


def _renamed_source():
    record = spec_record(_source(given=("z",), outcome="response", fixed_outer=True))
    program = record["estimand"]["program"]
    program["laws"] = {"Reference": {
        "kind": "fixed_finite", "coordinates": ["z"],
        "support": [["2"], ["-1"], ["7/2"]], "weights": ["1/3", "0", "2/3"],
    }}
    program["body"]["law"] = "Reference"
    program["definitions"]["regression"]["body"] = {
        "op": "add", "args": [{"op": "coord", "name": "z"},
                                 {"op": "coord", "name": "response"}],
    }
    return ProblemSpec.from_dict(record)


def test_descriptor_preserves_literal_rows_order_weights_and_original_kernel():
    shape = fixed_q_source_shape(_renamed_source())
    assert shape.coordinate == "z"
    assert shape.observation == ("z", "response")
    assert shape.law.name == "Reference"
    assert shape.law.support == ((F(2),), (F(-1),), (F(7, 2),))
    assert shape.law.probs == (F(1, 3), F(0), F(2, 3))
    assert shape.kernel == Add((Obs("z"), Obs("response")))


@pytest.mark.parametrize("options", [
    {}, {"fixed_outer": True, "given": ("X", "W")},
    {"fixed_outer": True, "nested": True},
])
def test_unsupported_source_shapes_are_not_prepared(options):
    with pytest.raises(ValueError):
        fixed_q_source_shape(_source(**options))


def test_missing_domain_metadata_is_not_inferred_from_literal_or_numerical_support():
    spec = _source(fixed_outer=True)
    spec = replace(spec, model=replace(spec.model, structured_assumptions=()))
    assert _law(spec).support  # Finite test support is not a domain declaration.
    with pytest.raises(ValueError, match="explicitly discrete"):
        render_fixed_q_ir(spec, Const(F(0)))


@pytest.mark.parametrize("change", ["extra-law", "current-P-outer", "cube", "moving-kernel"])
def test_other_source_contexts_refuse(change):
    record = spec_record(_source(fixed_outer=True))
    program = record["estimand"]["program"]
    if change == "extra-law":
        program["laws"]["Unused"] = dict(program["laws"]["Q"])
    elif change == "current-P-outer":
        program["body"]["law"] = "P"
    elif change == "cube":
        program["body"]["body"]["power"] = 3
    else:
        program["definitions"]["regression"]["body"] = {
            "op": "expectation", "law": "P", "over": ["Y"],
            "body": {"op": "coord", "name": "Y"},
        }
    with pytest.raises(ValueError):
        fixed_q_source_shape(ProblemSpec.from_dict(record))


def test_event_is_literal_set_integral_with_original_kernel_and_fresh_binder():
    spec = _renamed_source()
    shape = fixed_q_source_shape(spec)
    event = EventCondExp(shape.kernel, (("z", Const(F(2))),))
    rendered = render_fixed_q_ir(spec, event,
                                 coords=CoordMap(obs={"response": "(responseMap {o})"}))
    assert rendered.expression == (
        "((∫ ω' in {ω' | (z ω') = (2 : ℝ)}, ((responseMap ω') + (z ω')) ∂P)"
        " / (P {ω' | (z ω') = (2 : ℝ)}).toReal)"
    )
    assert rendered.positivity_obligations == (
        "(0 : ℝ) < (P {ω' | (z ω') = (2 : ℝ)}).toReal",
        "(0 : ℝ) < (P {ω' | (z ω') = ((7 : ℝ) / (2 : ℝ))}).toReal",
    )
    assert "condExp" not in rendered.expression and "regression" not in rendered.expression
    # The zero-Q row is retained; if the supplied IR uses its mean it needs
    # its own positivity obligation, rather than borrowing active-row overlap.
    zero = render_fixed_q_ir(spec, EventCondExp(shape.kernel, (("z", Const(F(-1))),)))
    assert len(zero.positivity_obligations) == 3
    assert zero.positivity_obligations[1].endswith("= (-1 : ℝ)}).toReal")
    with pytest.raises(ValueError, match="binder must not shadow"):
        render_fixed_q_ir(spec, event, omega="z")


def test_cell_mass_and_inverse_have_explicit_literal_semantics_without_indicator_alias():
    spec = _source(fixed_outer=True)
    mass = Expectation(Indicator(Obs("X"), F(0)))
    coords = CoordMap(indicator_eq={("X", F(0)): "opaqueIndicator {o}"})
    rendered = render_fixed_q_ir(spec, Mul((Pow(mass, -1), Indicator(Obs("X"), F(0)))),
                                 coords=coords)
    assert rendered.expression == (
        "(((P {ω' | (X ω') = (0 : ℝ)}).toReal)⁻¹ * "
        "(if (X ω) = (0 : ℝ) then (1 : ℝ) else (0 : ℝ)))"
    )
    assert len(rendered.positivity_obligations) == 2
    assert "opaqueIndicator" not in rendered.expression


@pytest.mark.parametrize("node", [
    Pow(Obs("Y"), -1),
    Pow(Expectation(Indicator(Obs("X"), F(2))), -1),
    Pow(Expectation(Add((Indicator(Obs("X"), F(0)), Const(F(1))))), -1),
    EventCondExp(Obs("Y"), (("X", Const(F(2))),)),
    EventCondExp(Obs("Y"), (("Y", Const(F(0))),)),
    EventCondExp(Obs("Y"), (("X", Obs("Y")),)),
    EventCondExp(Obs("Y"), (("X", Const(F(0))),), ("Y",)),
    EventCondExp(Expectation(Obs("Y")), (("X", Const(F(0))),)),
    Indicator(Obs("Y"), F(0)), Obs("unknown"),
    Density("X", Const(F(0))), CondExp(Obs("Y"), ("X",)),
    Nuisance("opaque"), RawBound("raw", "Y"),
])
def test_unapproved_events_reciprocals_and_ir_are_not_guessed(node):
    with pytest.raises(ValueError):
        render_fixed_q_ir(_source(fixed_outer=True), node)


def test_wrong_coefficient_sign_or_event_body_is_rendered_not_certified():
    spec = _source(fixed_outer=True)
    event = EventCondExp(Obs("Y"), (("X", Const(F(0))),))
    wrong = Mul((Const(F(-37, 5)), event))
    assert "((-37 : ℝ) / (5 : ℝ))" in render_fixed_q_ir(spec, wrong).expression
    # No source-gradient substitution even when the event's actual body differs.
    other = EventCondExp(Add((Obs("X"), Obs("Y"))), (("X", Const(F(0))),))
    assert "((X ω') + (Y ω'))" in render_fixed_q_ir(spec, other).expression
    assert render_fixed_q_ir(spec, other).expression != render_fixed_q_ir(spec, event).expression


def test_nested_expectation_binders_keep_observation_scopes_distinct():
    spec = _source(fixed_outer=True)
    node = Add((Obs("Y"), Expectation(Add((Obs("Y"), Expectation(Obs("Y")))))))
    assert render_fixed_q_ir(spec, node).expression == (
        "((∫ ω', ((∫ ω'', (Y ω'') ∂P) + (Y ω')) ∂P) + (Y ω))"
    )


def test_actual_public_compact_candidate_and_retained_derivative_render_independently(tmp_path):
    spec = _source(fixed_outer=True)
    result = pipeline.run(spec, laws=[_law(spec)], artifact_dir=tmp_path,
                          prove_target_derivative=True, skip_formal=True,
                          skip_continuous=True, refold=True)
    assert result.numerical is not None and result.numerical.status == "PASS", result.to_dict()
    assert result.candidate_node is not None and result.derivative_node is not None
    assert result.contract_binding.get("candidate_is_derived") is True
    # Observe both actual compiler objects. Neither is constructed from the other.
    assert candidate_hash(result.candidate_node) == result.candidate_sha
    assert candidate_hash(result.derivative_node) == result.derivative_sha
    candidate = render_fixed_q_ir(spec, result.candidate_node)
    derivative = render_fixed_q_ir(spec, result.derivative_node)
    assert result.candidate_node.serialize() == result.derivative_node.serialize()
    assert candidate == derivative
    assert "∫" in candidate.expression and ".toReal" in candidate.expression
    assert len(candidate.positivity_obligations) == 2
    assert result.formal is None and result.verdict != pipeline.Verdict.FORMALLY_VERIFIED
    assert routes.ExpressionTargetDerivativeFullTangent().applies(spec, result.candidate_node)
    assert routes.target_derivative_contract(
        spec, result.candidate_node, result.derivative_node).statement_names == ("psiFun",)
