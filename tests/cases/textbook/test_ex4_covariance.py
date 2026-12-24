"""Example 4 — Covariance.

Reference: Hines, Dukes, Diaz-Ordaz and Vansteelandt (2022), "Demystifying statistical
learning based on efficient influence functions", The American Statistician 76(3).

    Ψ(P) = E[(Y − E[Y])(X − E[X])]
    EIF  = (Y − E[Y])(X − E[X]) − Ψ(P)

Derived through the ``ScalarNuisance`` perturbed atom: scalars like
``E[Y]`` and ``E[X]`` take part in the Gâteaux derivative — registered with their own rule ``∂_t E_t[g] = g(O*) − E[g]``
and refolded by their structural integral pattern ``∫g·f dY dX → EG()``.
"""
import sympy as sp
from _eif_equiv import assert_canonical

from autoeif import RV, E, Estimand
from autoeif._pipeline.compiler import lower
from autoeif._pipeline.engine import gateaux_diff
from autoeif._pipeline.refolder import refold
from autoeif._pipeline.sifter import sift
from autoeif.symbols import get_star, register_scalar_nuisance, reset_registry


def test_ex4_covariance():
    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Yv, Xv = Y.symbol(), X.symbol()

    EY = register_scalar_nuisance("EY", Yv)
    EX = register_scalar_nuisance("EX", Xv)

    psi = Estimand(E((Yv - EY()) * (Xv - EX())))
    raw = sift(gateaux_diff(lower(psi.expr)))
    derived = refold(raw, [])

    Ys, Xs = get_star(Yv), get_star(Xv)
    psi_sym = sp.Symbol("psi", real=True)
    expected = (Ys - EY()) * (Xs - EX()) - psi_sym

    # The single point-mass-free residual integral here is
    # ∫ X·Y·f(Y,X) dY dX = E[XY], which equals Ψ + E[X]·E[Y].
    # Replace it with (psi_sym + EX·EY) so the comparison matches the
    # textbook canonical form (Y*-EY)(X*-EX) - Ψ.
    centring = [
        it for it in derived.atoms(sp.Integral)
        if not any(s.name.endswith("_star") for s in it.free_symbols)
    ]
    assert len(centring) == 1, f"expected one centring integral, got {centring}"
    derived = derived.xreplace({centring[0]: psi_sym + EX() * EY()})

    assert_canonical(derived, expected, msg="Covariance EIF")
