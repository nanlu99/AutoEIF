import sympy as sp

from autoeif import RV
from autoeif._pipeline.engine import gateaux_diff
from autoeif.symbols import JOINT_DENSITY


def test_gateaux_diff_on_simple_density_integral():
    Y = RV("Y", continuous=True)
    Yv, Ys = Y.symbol(), Y.star()
    f = JOINT_DENSITY
    expr = sp.Integral(Yv * f(Yv), (Yv, -sp.oo, sp.oo))
    out = gateaux_diff(expr)
    expected_inner = Yv * (sp.DiracDelta(Yv - Ys) - f(Yv))
    expected = sp.Integral(expected_inner, (Yv, -sp.oo, sp.oo))
    assert sp.simplify(out.function - expected.function) == 0
    assert out.limits == expected.limits


def test_gateaux_diff_on_constant_arg_density():
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    Yv, Rv, Zv = Y.symbol(), R.symbol(), Z.symbol()
    Ys, Rs, Zs = Y.star(), R.star(), Z.star()
    f = JOINT_DENSITY
    expr = f(Yv, 1, Zv)
    out = gateaux_diff(expr)
    expected = (
        sp.DiracDelta(Yv - Ys) * sp.DiracDelta(1 - Rs) * sp.DiracDelta(Zv - Zs)
        - f(Yv, 1, Zv)
    )
    assert sp.simplify(out - expected) == 0


def test_gateaux_diff_no_sympy_diff_on_integrals(monkeypatch):
    """Hard invariant: gateaux_diff must NEVER pass an Integral to sp.diff."""
    import autoeif._pipeline.engine as eng
    real_diff = sp.diff
    bad_calls = []

    def spy(*a, **kw):
        if a and isinstance(a[0], sp.Integral):
            bad_calls.append(a)
        return real_diff(*a, **kw)

    monkeypatch.setattr(eng.sp, "diff", spy)
    Y = RV("Y", continuous=True)
    eng.gateaux_diff.cache_clear()
    eng.gateaux_diff(
        sp.Integral(Y.symbol() * JOINT_DENSITY(Y.symbol()), (Y.symbol(), -sp.oo, sp.oo))
    )
    assert bad_calls == []


def test_gateaux_diff_quotient_rule_via_pow():
    """For an expression f/g (= f * g^-1), ∂_t = (∂f) g^-1 - f g^-2 ∂g."""
    Y = RV("Y", continuous=True)
    Yv, Ys = Y.symbol(), Y.star()
    f = JOINT_DENSITY
    g = sp.Function("g")  # NOT a registered density — derivative is 0
    expr = f(Yv) / g(Yv)
    out = gateaux_diff(expr)
    expected = (sp.DiracDelta(Yv - Ys) - f(Yv)) / g(Yv)
    assert sp.simplify(out - expected) == 0
