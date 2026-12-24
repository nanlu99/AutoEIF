"""Parameterized nuisance matching preserves dependent-limit lexical scope.

The two public fixed-function examples pin endpoint scope: integrals whose
limits depend on one another are not interchangeable. Concrete integrals are test-owned oracles,
never refold input.
"""
import pytest
import sympy as sp

from autoeif import RV, E, Fixed, Nuisance
from autoeif._pipeline import refolder
from autoeif._pipeline.compiler import lower
from autoeif.symbols import JOINT_DENSITY


@pytest.mark.parametrize("upper,power", [(1, 1), (2, 2)])
def test_public_fixed_family_preserves_endpoint_scope(upper, power):
    xr, yr, zr = [RV(name) for name in ("domain_x", "domain_y", "domain_z")]
    x, y, z = [rv.symbol() for rv in (xr, yr, zr)]
    a = sp.Symbol("parameter", real=True)
    h = Fixed("domain_transform", arity=4)
    body = h(x, y, z, a)
    triangle = sp.Integral(body, (y, 0, x), (x, 0, upper))
    different = sp.Integral(body, (x, 0, upper), (y, 0, x))
    definition = E(triangle, over=(zr,))
    other = E(different, over=(zr,))
    family = Nuisance("domain_family", definition, params=(a,))

    # Uniform Z on [0, upper] and two distinct polynomial integrands give
    # independent exact nonzero gaps for the ORIGINAL, ordered integrals.
    concrete = a + x**power + y + z*x*y
    lhs = sp.integrate(concrete, (y, 0, x), (x, 0, upper), (z, 0, upper))/upper
    rhs = sp.integrate(concrete, (x, 0, upper), (y, 0, x), (z, 0, upper))/upper
    gap = sp.simplify((lhs-rhs).subs({a: 3, x: sp.Rational(upper, 2)}))
    assert gap == {1: sp.Rational(5, 32), 2: sp.Rational(8, 3)}[upper]

    valid, invalid = lower(definition), lower(other)
    assert refolder.refold(valid, [family]) == family(a)
    actual = refolder.refold(invalid, [family])
    assert x in invalid.free_symbols
    assert x in actual.free_symbols
    assert not actual.has(family(a))
    assert refolder._alpha_canonical(valid) != refolder._alpha_canonical(invalid)


@pytest.mark.parametrize("density", [False, True])
def test_canonical_dependent_limits_keep_order_free_symbols_and_alpha_equivalence(density):
    x, y = [RV(name).symbol() for name in ("coordinate_x", "coordinate_y")]
    a = sp.Symbol("parameter", real=True)
    body = sp.Function("transform")(x, y, a)
    if density:
        body *= JOINT_DENSITY(x, y)
    original = sp.Integral(body, (y, 0, x), (x, 0, 2))
    different = sp.Integral(body, (x, 0, 2), (y, 0, x))
    aliases = {x: sp.Dummy("renamed_x", real=True), y: sp.Dummy("renamed_y", real=True)}
    canonical = refolder._alpha_canonical(original)
    assert canonical.free_symbols == original.free_symbols
    assert canonical == refolder._alpha_canonical(original.xreplace(aliases))
    assert canonical != refolder._alpha_canonical(different)
    assert refolder._alpha_canonical(different).free_symbols == different.free_symbols


def test_independent_domains_still_match_after_reordering_and_alpha_renaming():
    x, y = [RV(name).symbol() for name in ("coordinate_x", "coordinate_y")]
    body = JOINT_DENSITY(x, y)*sp.Function("transform")(x, y)
    original = sp.Integral(body, (y, 0, 2), (x, -1, 1))
    aliases = {x: sp.Dummy("renamed_x", real=True), y: sp.Dummy("renamed_y", real=True)}
    reordered = sp.Integral(body, (x, -1, 1), (y, 0, 2)).xreplace(aliases)
    assert refolder._alpha_canonical(original) == refolder._alpha_canonical(reordered)


def test_unconditional_sorting_mutation_is_detected(monkeypatch):
    monkeypatch.setattr(refolder, "_limits_can_commute", lambda limits: True)
    with pytest.raises(AssertionError):
        test_canonical_dependent_limits_keep_order_free_symbols_and_alpha_equivalence(True)
