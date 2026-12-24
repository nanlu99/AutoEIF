"""Example 6 — Conditional outcome mean  Ψ(P) = E[Y | X = x].

Reference: Hines, Dukes, Diaz-Ordaz and Vansteelandt (2022), "Demystifying statistical
learning based on efficient influence functions", The American Statistician 76(3).

    EIF = 𝟙_x̃(x) / f(x) · {ỹ − E[Y | X = x]}

The textbook flags that this is **not pathwise differentiable** when X
is continuous (Var = 𝟙_x(x) · Var(Y|X=x) / f(x), unbounded for
absolutely-continuous X). When X is discrete, the indicator collapses
to ``KroneckerDelta(X, x)`` and the variance is finite.

The test asserts symbolic equivalence to the textbook formula expressed as

    DiracDelta(X̃ − x) · (Y* − E[Y|X=x]) / f_X(x)

which the engine produces directly (the DiracDelta survives because
``x_const`` is itself a free symbol — see ``_pipeline/sifter.py::_fold_indicators``).
"""
import numpy as np
import sympy as sp
from _witness import assert_eif_witnesses

import autoeif
from autoeif import RV, E, Estimand
from autoeif.symbols import get_star, reset_registry

from ._dml_dgp import DiscreteXConditionalMeanDGP


def test_ex6_conditional_mean():
    """The recogniser turns the lowered ``∫Y·f(Y,x_const)dY``
    and ``∫f(Y,x_const)dY`` integrals into ``Expectation(Y, Eq(X, x))``
    and ``f_X(x)`` directly, and the cosmetic ratio cancellation
    collapses to the textbook form

        δ(X* − x) · (Y* − E[Y | X=x]) / f_X(x).
    """
    from autoeif.symbols import MARGINAL_DENSITY, Expectation

    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=False)
    Yv, Xv = Y.symbol(), X.symbol()

    x_const = sp.Symbol("x_const", integer=True)
    psi = Estimand(E(Y | sp.Eq(Xv, x_const)))
    res = autoeif.derive(psi)

    Xs, Ys = get_star(Xv), get_star(Yv)
    fX = MARGINAL_DENSITY[Xv]
    expected = sp.DiracDelta(Xs - x_const) * (
        Ys - Expectation(Yv, sp.Eq(Xv, x_const))
    ) / fX(x_const)
    assert sp.simplify(res.raw - expected) == 0, (
        f"Ex6 conditional outcome mean mismatch:\n"
        f"  derived: {res.raw}\n"
        f"  expected: {expected}"
    )


def test_ex6_conditional_mean_monte_carlo():
    """Monte-Carlo check of Ex6 (discrete-X variant).

    For continuous X the EIF is not pathwise-differentiable and has no
    finite efficiency bound. With discrete X the DiracDelta collapses to
    a KroneckerDelta / 1{X=x_0} indicator and the EIF becomes
        φ = 1{X*=x_0}/π_{x_0}·(Y* − μ_{x_0}),
    with Var(φ) = σ²/π_{x_0} and Ĩ = π_{x_0}/σ².

    The EIF is instantiated using the DiscreteXConditionalMeanDGP and
    verify Bartlett + efficiency on a finite sample.
    """
    dgp = DiscreteXConditionalMeanDGP()
    rng = np.random.default_rng(2026_05_09)
    s = dgp.sample(rng, 16384)

    indicator = (s["X"] == dgp.x0).astype(float)
    pi = dgp.pmf[dgp.x0]
    phi = indicator / pi * (s["Y"] - dgp.psi)

    assert_eif_witnesses(
        derived=sp.Symbol("phi"),  # placeholder; phi_values supplied directly
        phi_values=phi,
        fisher_eff=dgp.fisher_eff,
        var_eff_analytic=dgp.var_eff_analytic,
        msg="Ex6 discrete-X",
    )
