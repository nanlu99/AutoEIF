"""End-to-end test: Implicit Function Theorem path on the Cox partial-likelihood score.

The Cox score (Examples 25.7 / 25.17) defines β implicitly via

    E[ Δ * ( Z - E[Z exp(βZ) | T ≥ t] / E[exp(βZ) | T ≥ t] ) ] = 0.

This test verifies that ``autoeif.derive`` dispatches to the IFT path for an
``ImplicitEstimand`` and returns an EIFResult whose raw expression contains
the point-mass observation symbols (T_star, Δ_star, Z_star) and the parameter
β.  The full Cox EIF (with martingale residual / baseline-hazard reconstruction)
is checked in ``test_case_cox_score_operator.py``; this module checks the IFT
plumbing only.
"""
import sympy as sp

from autoeif import RV, E, ImplicitEstimand, derive
from autoeif._pipeline.compiler import lower
from autoeif.implicit import derive_implicit
from autoeif.result import EIFResult


def _build_cox_score():
    """Return (β, T, Δ, Z, ImplicitEstimand) for the Cox partial-likelihood score."""
    beta = sp.Symbol("beta", real=True)
    # Use ``t_time`` to distinguish from the perturbation scalar t in symbols.PERTURB_T.
    t_time = sp.Symbol("t_time", real=True)

    T = RV("T", continuous=True)
    Delta = RV("Delta", continuous=False)
    Z = RV("Z", continuous=True)

    Zs, Ts, Ds = Z.symbol(), T.symbol(), Delta.symbol()

    # Lower the risk-set conditional expectations to sp.Expr so as to do
    # arithmetic (the DSL Expectation dataclass does not support `/`).
    risk_num = lower(E(Zs * sp.exp(beta * Zs), given=(Ts >= t_time,)))
    risk_den = lower(E(sp.exp(beta * Zs), given=(Ts >= t_time,)))

    score_eq = E(Ds * (Zs - risk_num / risk_den))
    psi = ImplicitEstimand(parameter=beta, equation=score_eq)
    return beta, T, Delta, Z, psi


def test_cox_implicit_estimand_emits_star_observations_and_beta():
    beta, T, Delta, Z, psi = _build_cox_score()
    Ts, Ds, Zs = T.star(), Delta.star(), Z.star()

    eif = derive_implicit(psi)

    free = eif.free_symbols
    assert {Ts, Ds, Zs} <= free, f"missing star symbols, got {free}"
    assert beta in free, f"parameter β missing from EIF, got {free}"


def test_derive_dispatches_to_implicit_for_cox():
    beta, T, Delta, Z, psi = _build_cox_score()
    Ts, Ds, Zs = T.star(), Delta.star(), Z.star()

    result = derive(psi)

    assert isinstance(result, EIFResult)
    assert result.estimand is psi
    raw = result.raw
    free = raw.free_symbols
    assert {Ts, Ds, Zs} <= free, f"missing star symbols, got {free}"
    assert beta in free, f"parameter β missing from EIF, got {free}"
