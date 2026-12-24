"""The deep sifting rule must not be blinded by a sibling that rebinds the variable.

∫ [ ∫ g(x, y) δ(x − x*) dy ] / [ ∫ h(x') dx' ] dx must sift to
[ ∫ g(x*, y) dy ] / [ ∫ h(x') dx' ]: the normalising marginal over the same
coordinate is a sibling of the factor carrying the delta, not its ancestor.
Every conditional density is such a ratio, so this shape is the rule, not the
exception, in g-formula and propensity-tilt derivatives.
"""
from __future__ import annotations

import sympy as sp

from autoeif._pipeline import sifter as S

x, y, xs = sp.symbols("x y x_star", real=True)
g, h = sp.Function("g"), sp.Function("h")


def test_a_sibling_marginal_over_the_same_variable_does_not_hide_the_delta():
    marginal = sp.Integral(h(x), (x, -sp.oo, sp.oo))          # rebinds x, contains no delta
    inner = sp.Integral(g(x, y) * sp.DiracDelta(x - xs), (y, -sp.oo, sp.oo))
    expr = sp.Integral(inner / marginal, (x, -sp.oo, sp.oo))
    out = S.sift(expr)
    expected = sp.Integral(g(xs, y), (y, -sp.oo, sp.oo)) / marginal
    assert sp.simplify(out - expected) == 0
    assert not out.has(sp.DiracDelta)
    # the marginal's own dummy is untouched: it is still an integral over x
    assert any(isinstance(n, sp.Integral) and n.limits[0][0] == x for n in sp.preorder_traversal(out))


def test_the_delta_inside_the_rebinding_subtree_is_not_consumed():
    # here the delta lives INSIDE the marginal over x: it constrains that inner
    # dummy, not the outer one, so the outer sift must leave it alone
    marginal = sp.Integral(h(x) * sp.DiracDelta(x - xs), (x, -sp.oo, sp.oo))
    expr = sp.Integral(g(x, y) / marginal, (x, -sp.oo, sp.oo))
    out = S.sift(expr)
    # the inner one sifts on its own (bottom-up), the outer integral stays
    assert isinstance(out, sp.Integral) and out.limits[0][0] == x
    assert not out.has(sp.DiracDelta)
    assert out.function == g(x, y) / h(xs)


def test_the_plain_case_still_sifts():
    expr = sp.Integral(g(x, y) * sp.DiracDelta(x - xs), (x, -sp.oo, sp.oo))
    assert S.sift(expr) == g(xs, y)
