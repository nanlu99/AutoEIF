"""Diagnostic warnings and errors of the derivation.

Covers:
  - ``SimplificationWarning`` from the refolder when density-bearing
    full-joint Integrals survive all canonicalisation passes;
  - ``NotImplementedError`` from ``compiler.lower`` when the input
    contains ``sp.KroneckerDelta``.

The sifter emits no per-candidate near-miss warning: it explores many
factorisations during a single ``derive`` call, so residual diagnostics are
emitted once, at the end of ``derive``, by the refolder helper.
"""
import pytest
import sympy as sp

from autoeif import (
    RV,
    E,
    Estimand,
    SimplificationWarning,
    derive,
)
from autoeif._pipeline.refolder import (
    count_residual_density_integrals,
    warn_on_residual_density_integrals,
)
from autoeif.symbols import JOINT_DENSITY, all_rvs


# ----------------------------------------------------------------------
# Refolder warning surface (helper-level, no DSL needed)               #
# ----------------------------------------------------------------------
def test_warn_on_residual_density_integrals_emits_when_full_joint_survives():
    """A synthetic EIF with a leftover ∫ f(*all_rvs) d(*all_rvs) integral
    must trigger the SimplificationWarning."""
    Y = RV("Y", continuous=True)
    Z = RV("Z", continuous=True)
    rvs = all_rvs()
    # Hand-build a residual that the refolder cannot collapse: a raw
    # ∫ g(Y,Z)·f(Y,Z) dY dZ where g is opaque.
    g = sp.Function("g")(*rvs)
    residual = sp.Integral(
        g * JOINT_DENSITY(*rvs),
        *((v, -sp.oo, sp.oo) for v in rvs),
    )
    fake_eif = sp.Symbol("psi") + residual
    assert count_residual_density_integrals(fake_eif) == 1
    with pytest.warns(SimplificationWarning, match="unmatched density-bearing"):
        warn_on_residual_density_integrals(fake_eif)


def test_count_residual_density_integrals_skips_partial_marginals():
    """Partial-conditioning sub-integrals (e.g. f_Z(Z) = ∫ f(Y,Z) dY)
    are the standard representation of conditional densities; they are
    NOT 'residuals' and must not be counted."""
    Y = RV("Y", continuous=True)
    Z = RV("Z", continuous=True)
    Yv, Zv = Y.symbol(), Z.symbol()
    # ∫ f(Y,Z) dY  — a marginal, not a residual; must not be counted.
    marginal = sp.Integral(JOINT_DENSITY(Yv, Zv), (Yv, -sp.oo, sp.oo))
    assert count_residual_density_integrals(marginal) == 0


def test_warn_on_residual_density_integrals_silent_when_no_residual():
    """Pure point-mass EIFs never trigger the warning."""
    Y = RV("Y", continuous=True)
    Z = RV("Z", continuous=True)
    Yv, Zv = Y.symbol(), Z.symbol()
    pure_eif = Yv - Zv
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error", SimplificationWarning)
        warn_on_residual_density_integrals(pure_eif)


# ----------------------------------------------------------------------
# KroneckerDelta rejection at lower()                                   #
# ----------------------------------------------------------------------
def test_lower_rejects_kronecker_delta():
    """Inputs containing ``sp.KroneckerDelta`` must raise a clear error
    pointing the user to ``RV(..., discrete=True)``."""
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Yv, Rv = Y.symbol(), R.symbol()
    bad_psi = Estimand(E(Yv * sp.KroneckerDelta(Rv, 1)))
    with pytest.raises(NotImplementedError, match="KroneckerDelta"):
        derive(bad_psi)


def test_lower_accepts_diracdelta_via_RV_discrete():
    """The error message tells the user to use RV(..., discrete=True);
    confirm that path actually works (smoke test for the recommended
    workaround)."""
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Yv, Rv = Y.symbol(), R.symbol()
    psi = Estimand(E(Yv * sp.DiracDelta(Rv - 1)))
    from autoeif import _lower  # type: ignore[attr-defined]

    _ = _lower(psi.expr)  # no exception
