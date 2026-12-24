"""Refolding and definitional unfolding must preserve lexical scope."""
import pytest
import sympy as sp

from autoeif import RV
from autoeif._pipeline import refolder
from autoeif.identities.expectation_recognition import unfold_iterated_expectations
from autoeif.symbols import JOINT_DENSITY


@pytest.mark.parametrize("dimension", [1, 2])
def test_alpha_matching_cannot_capture_an_ordinary_user_symbol(dimension):
    variables = tuple(RV(f"coordinate{i}").symbol() for i in range(dimension))
    free = sp.Symbol(f"_b{dimension-1}", real=True)
    h = sp.Function("user_transform")
    limits = tuple((v, -sp.oo, sp.oo) for v in variables)
    density = JOINT_DENSITY(*variables)
    original = sp.Integral(h(*variables, free)*density, *limits)
    different = sp.Integral(h(*variables, variables[-1])*density, *limits)
    assert refolder._alpha_canonical(original) != refolder._alpha_canonical(different)
    aliases = {v: sp.Dummy(v.name, real=True) for v in variables}
    renamed = original.xreplace(aliases)
    assert refolder._alpha_canonical(original) == refolder._alpha_canonical(renamed)


@pytest.mark.parametrize("dimension", [1, 2])
def test_alpha_binder_mutation_is_detected(monkeypatch, dimension):
    monkeypatch.setattr(refolder, "_alpha_binder", lambda index: sp.Symbol(f"_b{index}", real=True))
    with pytest.raises(AssertionError):
        test_alpha_matching_cannot_capture_an_ordinary_user_symbol(dimension)


@pytest.mark.parametrize("power", [1, 3])
def test_unfolding_does_not_move_a_free_coefficient_under_a_binder(power):
    x, z = RV("response").symbol(), RV("stratum").symbol()
    expression = sp.Integral(x**power * sp.Integral((x+1)**2, (x, 0, 1)), (z, 0, 1))
    out = unfold_iterated_expectations(expression)
    assert out == expression
    assert sp.simplify(out.doit() - sp.Rational(7, 3)*x**power) == 0


@pytest.mark.parametrize("dimension", [1, 2])
def test_unfolding_does_not_drop_repeated_integrations(dimension):
    variables = tuple(RV(f"coordinate{i}").symbol() for i in range(dimension))
    limits = tuple((v, -sp.oo, sp.oo) for v in variables)
    expression = sp.Integral(JOINT_DENSITY(*variables), *limits, limits[-1])
    assert unfold_iterated_expectations(expression) == expression


@pytest.mark.parametrize("dimension", [1, 2])
def test_parameterized_matching_cannot_export_an_integrated_coordinate(dimension):
    from autoeif import E, Nuisance
    from autoeif._pipeline.compiler import lower

    variables = tuple(RV(f"coordinate{i}").symbol() for i in range(dimension))
    parameter = sp.Symbol("free_parameter", real=True)
    h = sp.Function("user_transform")
    nuisance = Nuisance("user_moment", E(h(*variables, parameter)), params=(parameter,))
    invalid = sp.Integral(h(*variables, variables[-1])*JOINT_DENSITY(*variables),
                          *[(v, -sp.oo, sp.oo) for v in variables])
    assert refolder.name_parameterised_nuisances(invalid, [nuisance]) == invalid
    valid = lower(nuisance(variables[-1]))
    assert refolder.name_parameterised_nuisances(valid, [nuisance]) == nuisance(variables[-1])
