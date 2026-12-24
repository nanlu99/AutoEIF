"""Example 1 — Population mean.

Reference: Hines, Dukes, Diaz-Ordaz and Vansteelandt (2022), "Demystifying statistical
learning based on efficient influence functions", The American Statistician 76(3).

    Ψ(P) = E[Y] = ∫ y f(y) dy
    EIF  = ỹ − Ψ(P)
"""
import sympy as sp
from _eif_equiv import assert_canonical

import autoeif
from autoeif import RV, E, Estimand
from autoeif.symbols import get_star, reset_registry


def test_ex1_population_mean_eif():
    reset_registry()
    Y = RV("Y", continuous=True)

    psi = Estimand(E(Y))
    res = autoeif.derive(psi)

    Ys = get_star(Y.symbol())
    psi_sym = sp.Symbol("psi", real=True)

    # Canonical EIF: Y* − Ψ. The pipeline returns ``Y* − Expectation(Y)``
    # (the residual ``∫y·f(y)dy = Ψ`` is auto-recognised as
    # ``Expectation(Y)``). That scalar is rewritten to ``psi_sym`` for the
    # textbook comparison.
    from autoeif.symbols import Expectation
    derived = res.raw
    expectation_atoms = {a for a in derived.atoms(sp.Function)
                         if isinstance(a, Expectation)}
    integral_atoms = derived.atoms(sp.Integral)
    centring = next(iter(expectation_atoms or integral_atoms))
    derived_canonical = derived.xreplace({centring: psi_sym})
    expected = Ys - psi_sym
    # Note: the engine emits +Integral (with the minus inside the integrand),
    # so subbing centring → +psi_sym yields Y* − psi_sym (wrapper sign correct).
    assert_canonical(derived_canonical, expected, msg="Ex1 population mean")
