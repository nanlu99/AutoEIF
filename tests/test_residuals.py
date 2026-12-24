"""``EIFResult.residuals()`` surfaces leftover ``sp.Integral`` nodes.

Walks ``self.raw`` for ``sp.Integral`` subtrees
and returns one :class:`ResidualIntegral` per surviving integral, each
carrying a one-line diagnostic ``hint``.
"""
import sympy as sp

from autoeif.result import EIFResult, ResidualIntegral


def test_residuals_surfaces_one_integral_with_hint():
    """An EIF with a single ``∫ g(y) dy`` produces exactly one residual."""
    y = sp.Symbol("y")
    g = sp.Function("g")
    integral = sp.Integral(g(y), (y, -sp.oo, sp.oo))
    raw = sp.Symbol("x") + integral

    res = EIFResult(raw=raw, estimand=None, nuisances=[])
    residuals = res.residuals()

    assert len(residuals) == 1
    r = residuals[0]
    assert isinstance(r, ResidualIntegral)
    assert isinstance(r.expr, sp.Integral)
    assert r.limits == ((y, -sp.oo, sp.oo),)
    assert isinstance(r.hint, str) and r.hint  # non-empty hint string


def test_residuals_empty_when_no_integral_nodes():
    """An EIF with no Integral nodes returns an empty list."""
    raw = sp.Symbol("x") ** 2 + sp.Symbol("y") - 3
    res = EIFResult(raw=raw, estimand=None, nuisances=[])
    assert res.residuals() == []


def test_residuals_dirac_hint():
    """An integrand containing ``DiracDelta`` triggers the sifter-miss hint."""
    y = sp.Symbol("y")
    raw = sp.Integral(sp.DiracDelta(y - 1), (y, -sp.oo, sp.oo))
    res = EIFResult(raw=raw, estimand=None, nuisances=[])
    residuals = res.residuals()
    assert len(residuals) == 1
    assert "the sifting step did not remove it" in residuals[0].hint


def test_residuals_density_hint():
    """An integrand bearing a registered density atom (``f_<rv>``) triggers
    the identities= hint."""
    y = sp.Symbol("y")
    f_Y = sp.Function("f_Y")
    raw = sp.Integral(f_Y(y), (y, -sp.oo, sp.oo))
    res = EIFResult(raw=raw, estimand=None, nuisances=[])
    residuals = res.residuals()
    assert len(residuals) == 1
    assert "identities" in residuals[0].hint.lower()
