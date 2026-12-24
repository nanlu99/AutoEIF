"""A recorded counting density is an event probability, not a Lebesgue density."""
from dataclasses import replace
from fractions import Fraction

import pytest
import sympy as sp

from autoeif.density_binding import PARTIAL_MARGINAL, RV_MARGINAL, DensityBinding
from autoeif.ir import (
    CondExp,
    Density,
    Expectation,
    Indicator,
    Obs,
    UnsupportedConstruct,
    from_sympy,
)
from autoeif.numeric import DiscreteLaw, DiscreteLayerInapplicable, eval_ir


def binding():
    return DensityBinding("f_X", ("X",), ("discrete",), ("Y",), RV_MARGINAL,
                          "f", True, "Integral(f(X, Y), (Y, -oo, oo))",
                          "Integral(f(X, Y), (Y, -oo, oo))")


def convert(at, record=None):
    return from_sympy(sp.Function("f_X")(at), density_names={"f_X": "X"},
                      density_bindings={} if record is None else {"f_X": record})


def test_bound_counting_density_at_constant_uses_existing_probability_ir():
    node = convert(sp.Rational(1, 2), binding())
    assert node == Expectation(Indicator(Obs("X"), Fraction(1, 2)))
    law = DiscreteLaw(("X",), ((Fraction(0),), (Fraction(1, 2),)),
                      (Fraction(1, 4), Fraction(3, 4)))
    assert eval_ir(node, {"X": Fraction(100)}, law) == Fraction(3, 4)


def test_continuous_and_unbound_density_meanings_do_not_change():
    assert isinstance(convert(0), Density)
    assert isinstance(convert(0, replace(binding(), modality=("continuous",))), Density)
    assert isinstance(convert(0, replace(binding(), modality=("continuous",),
                                        role=PARTIAL_MARGINAL)), Density)


@pytest.mark.parametrize("changes", [
    {"name": "f_Y"}, {"coordinates": ("Y",)}, {"modality": ("unknown",)},
    {"coordinates": ("X", "Y"), "modality": ("discrete", "discrete")},
    {"role": "unrecorded"}, {"perturbed": False}, {"base": "q"},
])
def test_conflicting_counting_record_is_refused_not_guessed(changes):
    with pytest.raises(UnsupportedConstruct):
        convert(0, replace(binding(), **changes))


def test_counting_at_a_moving_observation_does_not_capture_the_wrong_scope():
    # The enclosing average redraws X, so X* is a genuinely held value. The
    # ordinary Density node cannot encode both scopes and must still refuse.
    expr = sp.Function("Expectation")(sp.Function("f_X")(sp.Symbol("X_star", real=True)))
    with pytest.raises(UnsupportedConstruct, match="current observation's X"):
        from_sympy(expr, density_names={"f_X": "X"}, density_bindings={"f_X": binding()})


def test_counting_density_at_current_observation_keeps_a_point_evaluation():
    node = convert(sp.Symbol("X_star", real=True), binding())
    assert node == Density("X", Obs("X"))
    assert node.serialize() == "(density X (obs X))"
    # In particular, this is not P(X=X) with both symbols bound by a newly
    # introduced expectation. Specialized law-bound backends retain this node.
    assert not isinstance(node, Expectation)


def test_counting_density_at_redrawn_coordinate_keeps_the_enclosing_scope():
    expr = sp.Function("Expectation")(sp.Function("f_X")(sp.Symbol("X", real=True)))
    node = from_sympy(expr, density_names={"f_X": "X"}, density_bindings={"f_X": binding()})
    assert node == Expectation(Density("X", Obs("X")))


def test_counting_density_at_a_pinned_coordinate_keeps_the_conditional_scope():
    x, x_star = sp.symbols("X X_star", real=True)
    expr = sp.Function("Expectation")(sp.Function("f_X")(x_star), sp.Eq(x, x_star))
    node = from_sympy(expr, density_names={"f_X": "X"}, density_bindings={"f_X": binding()})
    assert node == CondExp(Density("X", Obs("X")), ("X",))


def test_counting_density_does_not_admit_a_free_integration_coordinate():
    with pytest.raises(UnsupportedConstruct, match="free symbol"):
        convert(sp.Symbol("X", real=True), binding())


@pytest.mark.parametrize("point", [sp.Symbol("Y_star", real=True),
                                  sp.Symbol("X_star", real=True) + 1])
def test_other_moving_counting_points_still_require_a_scoped_representation(point):
    with pytest.raises(UnsupportedConstruct, match="counting marginal point"):
        convert(point, binding())


def test_counting_density_does_not_reinterpret_a_parameter_as_an_observation():
    expr = sp.Function("Expectation")(sp.Function("f_X")(sp.Symbol("X", real=True)))
    with pytest.raises(UnsupportedConstruct, match="not its observation coordinate"):
        from_sympy(expr, param_names={"X"}, density_names={"f_X": "X"},
                   density_bindings={"f_X": binding()})


def test_counting_point_node_does_not_authorize_an_unbound_generic_evaluator():
    node = convert(sp.Symbol("X_star", real=True), binding())
    law = DiscreteLaw(("X",), ((Fraction(0),), (Fraction(1),)),
                      (Fraction(1, 4), Fraction(3, 4)))
    with pytest.raises(DiscreteLayerInapplicable, match="density"):
        eval_ir(node, {"X": Fraction(1)}, law)


def test_existing_law_bound_backend_distinguishes_point_from_average():
    from autoeif.numeric_policy import _bindings, _densities_as_atoms

    law = DiscreteLaw(("X", "A", "Y"),
                      ((Fraction(0), Fraction(0), Fraction(0)),
                       (Fraction(1), Fraction(0), Fraction(0))),
                      (Fraction(1, 4), Fraction(3, 4)))
    # Reuse the specialized backend's actual counting-density interpretation,
    # not a new evaluator or a data-dependent guess about the measure.
    nuisance_bindings = _bindings(law, ("X", "A", "Y"), "policy", {},
                                 lambda state: Fraction(1))
    observed = convert(sp.Symbol("X_star", real=True), binding())
    redrawn = from_sympy(
        sp.Function("Expectation")(sp.Function("f_X")(sp.Symbol("X", real=True))),
        density_names={"f_X": "X"}, density_bindings={"f_X": binding()})
    observation = {"X": Fraction(1), "A": Fraction(0), "Y": Fraction(0)}
    assert eval_ir(_densities_as_atoms(observed), observation, law,
                   nuisances=nuisance_bindings) == Fraction(3, 4)
    assert eval_ir(_densities_as_atoms(redrawn), observation, law,
                   nuisances=nuisance_bindings) == Fraction(5, 8)


@pytest.fixture
def isolated_density_registry():
    from autoeif.symbols import reset_registry

    reset_registry()
    yield
    reset_registry()


def test_stochastic_dose_mixed_measure_candidate_reaches_canonical_ir(isolated_density_registry):
    # Exercise the actual builder before run() catches canonicalization errors,
    # so an early refusal is visible instead of cascading candidate_node=None.
    from autoeif.pipeline import _build_and_derive
    from autoeif.spec import ProblemSpec

    spec = ProblemSpec.from_dict({
        "estimand": {"kind": "stochastic_dose_response", "outcome": "Y",
                     "treatment": "A", "covariate": "L"},
        "model": {"kind": "nonparametric", "observation": ["Y", "A", "L"]}})
    raw, nuisances, parameters, result = _build_and_derive(spec)
    assert result.density_bindings["f_L"].modality == ("discrete",)
    assert result.density_bindings["f_A"].modality == ("continuous",)
    node = from_sympy(raw, nuisance_names=nuisances, param_names=parameters,
                      density_names={f"f_{name}": name for name in spec.model.observation},
                      density_bindings=result.density_bindings)
    assert "(density L (obs L))" in node.serialize()
    assert "(density A (obs A))" in node.serialize()
