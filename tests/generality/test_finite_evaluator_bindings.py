"""Independent exact sums for the DSL finite evaluator's bindings and bounds."""
from fractions import Fraction as F
from itertools import product

import pytest
import sympy as sp

from benchmarks.literature_eif.harness.dgp import FiniteLaw
from benchmarks.literature_eif.harness.typed_atoms import TypedAtomInterpreter
from benchmarks.literature_eif.specs.E00_common import FiniteEvaluator, UnevaluableAtom


def _law(coords, values, weights):
    atoms = tuple(product(*values))
    return FiniteLaw.from_mapping(coords, {
        atom: F(w, sum(weights)) for atom, w in zip(atoms, weights)
    })


def _one():
    return _law(("Dose",), ((-2, 1, 4),), (2, 3, 5))


def _three():
    return _law(("Rain", "Yield", "Region"), ((0, 2), (-1, 1, 3), (0, 1)),
                tuple(range(1, 13)))


@pytest.mark.parametrize("weights", [(2, 3, 5), (5, 4, 1)])
@pytest.mark.parametrize("lo,hi", [(-2, 1), (1, 4), (2, 3), (4, 1), (-2, -2)])
def test_truncated_quadratic_moment_matches_exact_sum_and_typed(weights, lo, hi):
    law = _law(("Dose",), ((-2, 1, 4),), weights)
    dose = sp.Symbol("Dose")
    body = dose**2 * sp.Function("f_Dose")(dose)
    expr = sp.Integral(body, (dose, lo, hi))
    expected = sum((mass * obs["Dose"]**2 for obs, mass in law.support()
                    if lo <= obs["Dose"] <= hi), F(0))
    ev = FiniteEvaluator(law, law.obs(0))
    assert ev.value(expr) == expected
    assert TypedAtomInterpreter(law, law.obs(0)).value(expr) == expected
    assert ev.mapping([expr]) == {str(expr): expected}
    assert ev.mapping([expr]) == {str(expr): expected}


@pytest.mark.parametrize("upper", [0, 2, 3])
def test_three_dimensional_mixed_moment_with_changed_bounds_and_law(upper):
    rain, crop, region = sp.symbols("Rain Yield Region")
    body = (crop**2 + rain * region) * sp.Function("f")(rain, crop, region)
    expr = sp.Integral(body, (crop, -1, upper), (rain, 0, 2), (region, 1, 1))
    law = _three()
    expected = sum((m * (o["Yield"]**2 + o["Rain"] * o["Region"])
                    for o, m in law.support()
                    if -1 <= o["Yield"] <= upper and o["Region"] == 1), F(0))
    ev = FiniteEvaluator(law, law.obs(0), joint_order=law.coords)
    assert ev.value(expr) == expected
    assert TypedAtomInterpreter(law, law.obs(0)).value(expr) == expected
    assert ev.mapping([expr]) == {str(expr): expected}
    # A wrong integrand must remain distinguishable under the same bindings.
    mutant = sp.Integral(body + sp.Function("f")(rain, crop, region), *expr.limits)
    assert ev.value(mutant) != expected


def test_dependent_bounds_use_outer_binding_not_observation_or_inner_scope():
    rain, crop, region = sp.symbols("Rain Yield Region")
    law = _three()
    expr = sp.Integral((crop + region) * sp.Function("f")(rain, crop, region),
                       (crop, -1, rain + region), (rain, 0, 2), (region, 0, 1))
    expected = sum((m * (o["Yield"] + o["Region"]) for o, m in law.support()
                    if o["Yield"] <= o["Rain"] + o["Region"]), F(0))
    ev = FiniteEvaluator(law, law.obs(-1), joint_order=law.coords)
    assert ev.value(expr, {"Rain": F(99), "Region": F(99)}) == expected
    assert ev.mapping([expr]) == {str(expr): expected}


def test_nested_bounds_external_binding_scalars_and_sifting_restore_scope():
    dose, cutoff, star = sp.symbols("Dose cutoff Dose_star")
    ev = FiniteEvaluator(_one(), {"Dose": F(1)}, scalars={"cutoff": F(4)})
    expr = sp.Integral(dose**2, (dose, cutoff, sp.oo))
    assert ev.value(expr) == 16
    assert ev.value(expr, {"cutoff": F(1)}) == 17
    sift = sp.Integral(sp.DiracDelta(dose - star), (dose, 2, 4))
    assert ev.value(sift) == 0
    assert ev.value(sp.Integral(sp.DiracDelta(dose - star), (dose, -2, 4))) == 1
    assert ev._bound == set()
    with pytest.raises(UnevaluableAtom):
        ev.value(sp.DiracDelta(dose - star), {"Dose": F(1)})


@pytest.mark.parametrize("bounds", [("missing", 4), (sp.oo, 4), (-2, -sp.oo)])
def test_unsupported_bounds_fail_honestly_and_restore_binders(bounds):
    dose = sp.Symbol("Dose")
    lo, hi = map(sp.sympify, bounds)
    expr = sp.Integral(dose, (dose, lo, hi))
    ev = FiniteEvaluator(_one(), {"Dose": F(1)})
    with pytest.raises((UnevaluableAtom, TypeError, ValueError)):
        ev.value(expr)
    assert ev.mapping([expr]) == {}
    assert ev._bound == set()


def test_indefinite_all_support_and_unsupported_one_endpoint():
    dose = sp.Symbol("Dose")
    ev = FiniteEvaluator(_one(), {"Dose": F(1)})
    assert ev.value(sp.Integral(dose**2, dose)) == 21
    assert ev.value(sp.Integral(dose**2, (dose, -sp.oo, sp.oo))) == 21
    expr = sp.Integral(dose, (dose, 4))
    with pytest.raises(UnevaluableAtom):
        ev.value(expr)
    assert ev.mapping([expr]) == {}


def test_illegal_inner_dependency_is_not_read_from_external_env():
    rain, crop = sp.symbols("Rain Yield")
    expr = sp.Integral(rain + crop, (crop, -1, 3), (rain, 0, crop))
    ev = FiniteEvaluator(_three(), _three().obs(0))
    with pytest.raises(UnevaluableAtom):
        ev.value(expr, {"Yield": F(3)})


def test_same_name_different_callback_bodies_and_observations():
    atom = sp.Function("risk")(1)
    law = _three()
    for offset in (2, 7, 2):
        for obs, _ in law.support():
            ev = FiniteEvaluator(law, obs, functions={
                "risk": lambda args, scope: args[0] + scope["Yield"] + offset})
            assert ev.mapping([atom]) == {str(atom): 1 + obs["Yield"] + offset}


def test_mutable_callback_repeated_requests_and_changed_function_mapping():
    atom = sp.Function("mutable")(2)
    state = [F(3)]
    ev = FiniteEvaluator(_one(), {"Dose": F(1)}, functions={
        "mutable": lambda args, scope: args[0] * state[0]})
    assert ev.mapping([atom]) == {str(atom): 6}
    state[0] = F(5)
    assert ev.mapping([atom]) == {str(atom): 10}
    ev.functions["mutable"] = lambda args, scope: args[0] + scope["Dose"]
    assert ev.mapping([atom]) == {str(atom): 3}
    ev.obs["Dose"] = F(4)
    assert ev.mapping([atom]) == {str(atom): 6}


def test_callback_failure_is_not_memoized_as_permanent_unmapped():
    atom = sp.Function("recover")(1)
    state = [F(0)]
    ev = FiniteEvaluator(_one(), {"Dose": F(1)}, functions={
        "recover": lambda args, scope: args[0] / state[0]})
    assert ev.mapping([atom]) == {}
    state[0] = F(2)
    assert ev.mapping([atom]) == {str(atom): F(1, 2)}


def test_callback_scope_preserves_held_alias_and_conditional_bindings():
    rain, crop, alias = sp.symbols("Rain Yield saved")
    held, expectation, read = map(sp.Function, ("Held", "Expectation", "read"))
    law = _three()
    ev = FiniteEvaluator(law, law.obs(0), functions={
        "read": lambda args, scope: args[0] * scope["saved"]})
    expr = expectation(read(crop), sp.Eq(rain, 2), held(alias, rain))
    expected = law.cond_expect(lambda o: o["Yield"], lambda o: o["Rain"] == 2) * 7
    assert ev.value(expr, {"Rain": F(7)}) == expected
    # Non-aliased Held is a parameter, not extra conditioning.
    expr = expectation(crop * rain, held(rain))
    assert ev.value(expr, {"Rain": F(7)}) == 7 * law.expect(lambda o: o["Yield"])


def test_callback_free_cache_tracks_law_scalars_bounds_and_order():
    dose, cutoff = sp.symbols("Dose cutoff")
    expr = sp.Integral(dose * sp.Function("f_Dose")(dose), (dose, cutoff, sp.oo))
    for weights in ((2, 3, 5), (5, 4, 1)):
        law = _law(("Dose",), ((-2, 1, 4),), weights)
        for lower in (-2, 1, 4):
            ev = FiniteEvaluator(law, law.obs(0), scalars={"cutoff": F(lower)})
            expected = sum((m * o["Dose"] for o, m in law.support()
                            if o["Dose"] >= lower), F(0))
            assert ev.mapping([expr]) == {str(expr): expected}
