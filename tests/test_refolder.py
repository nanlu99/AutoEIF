import sympy as sp

from autoeif import RV, E, Nuisance, Prob
from autoeif._pipeline.refolder import refold
from autoeif.symbols import JOINT_DENSITY


def test_refold_marginal_to_named_nuisance():
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    Yv, Rv, Zv = Y.symbol(), R.symbol(), Z.symbol()
    Zs = Z.star()
    f = JOINT_DENSITY

    fz_star = sp.Integral(
        sp.Integral(f(Yv, Rv, Zs), (Yv, -sp.oo, sp.oo)),
        (Rv, -sp.oo, sp.oo),
    )
    fz = Nuisance(name="fZ", expr=("marginal", (Z,)))
    out = refold(fz_star, [fz])
    assert out == sp.Function("fZ")(Zs)


def test_refold_propensity_pi():
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    Yv, Rv, Zv = Y.symbol(), R.symbol(), Z.symbol()
    Zs = Z.star()
    f = JOINT_DENSITY

    f1z = sp.Integral(f(Yv, 1, Zs), (Yv, -sp.oo, sp.oo))
    fz_star = sp.Integral(
        sp.Integral(f(Yv, Rv, Zs), (Yv, -sp.oo, sp.oo)),
        (Rv, -sp.oo, sp.oo),
    )
    pi_z = f1z / fz_star
    pi = Nuisance(name="pi", expr=Prob(sp.Eq(Rv, 1), given=(Zv,)))
    out = refold(pi_z, [pi])
    assert out == sp.Function("pi")(Zs)


def test_refold_outcome_mean_mu():
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    Yv, Rv, Zv = Y.symbol(), R.symbol(), Z.symbol()
    Zs = Z.star()
    f = JOINT_DENSITY

    mu_at_star = sp.Integral(
        Yv * f(Yv, 1, Zs) / sp.Integral(f(Yv, 1, Zs), (Yv, -sp.oo, sp.oo)),
        (Yv, -sp.oo, sp.oo),
    )
    mu = Nuisance(name="mu1", expr=E(Y | (sp.Eq(Rv, 1), Zv)))
    out = refold(mu_at_star, [mu])
    assert out == sp.Function("mu1")(Zs)
