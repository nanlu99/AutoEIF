"""``derive_implicit`` raises when ``∂_β E[U]`` simplifies to 0.

The Implicit Function Theorem path divides by ``∂_β E[U]``. If the
moment equation is independent of the named parameter (a common typo),
that denominator is identically zero and the EIF would degenerate to
``-∞`` or ``nan`` silently. This guard turns it into a loud error.
"""
import pytest
import sympy as sp

from autoeif import RV, E, ImplicitEstimand, derive
from autoeif.implicit import ImplicitEstimandError


def test_derive_implicit_raises_when_equation_independent_of_beta():
    """Equation ``Y * β − β * Y`` simplifies to 0 under ``lower``,
    so ``∂_β E[U] ≡ 0`` and the IFT path is ill-posed."""
    Y = RV("Y", continuous=True)
    beta = sp.Symbol("beta")
    # SymPy auto-simplifies the inner ``β·Y − β·Y`` to 0 inside the
    # Expectation. The dsl-level validator's `sp.sympify(Expectation)`
    # raises SympifyError and is silently bypassed (by design — the
    # dataclass guard is conservative), so the bad equation reaches
    # ``derive_implicit`` where the equation guard fires.
    eq = E(Y.symbol() * beta - beta * Y.symbol())
    psi = ImplicitEstimand(parameter=beta, equation=eq)

    with pytest.raises(ImplicitEstimandError, match="does your moment equation"):
        derive(psi)
