"""End-to-end tests for ``autoeif.identities.score.score_based_identities``.

Replicates the manual ``xreplace`` derivations of
the efficient-score tangent examples (vdV §25.27 symmetric location and
§25.28 regression), and additionally
exercises the ``conditional_moment_zero`` identity on the §25.28
*unweighted* OLS moment (where Bartlett alone is not enough).
"""
from __future__ import annotations

import sympy as sp
from _eif_equiv import assert_canonical

import autoeif
from autoeif import RV, ImplicitEstimand, derive
from autoeif.identities.score import score_based_identities
from autoeif.symbols import reset_registry


# =====================================================================
# vdV §25.27 Symmetric location  p(z; θ, η) = η(z − θ)
# =====================================================================
def test_symmetric_location_auto_simplifies():
    reset_registry()
    Z = RV("Z", continuous=True)
    Zv, Zs = Z.symbol(), Z.star()
    theta = sp.Symbol("theta", real=True)
    eta = sp.Function("eta")
    I_eta = sp.Symbol("I_eta", positive=True)

    score = -sp.diff(eta(Zv - theta), Zv) / eta(Zv - theta)
    psi = ImplicitEstimand(parameter=theta, equation=autoeif.E(score))

    res = derive(
        psi,
        identities=score_based_identities(
            parameter=theta,
            score=score,
            fisher_symbol=I_eta,
        ),
    )

    expected = -sp.diff(eta(Zs - theta), Zs) / eta(Zs - theta) / I_eta
    assert_canonical(res.raw, expected, msg="§25.27 symmetric location")

    # Audit: every Bartlett assumption surfaces on the result.
    joined = " | ".join(res.assumptions)
    assert "Bartlett" in joined or "score regularity" in joined
    assert "I_eta" in joined or "Fisher" in joined.lower()


def test_symmetric_location_density_form_matches_score_form():
    """Supplying `density=p(O;θ)` is equivalent to supplying
    `score=∂_θ log p` — the factory differentiates log-density internally."""
    reset_registry()
    Z = RV("Z", continuous=True)
    Zv, Zs = Z.symbol(), Z.star()
    theta = sp.Symbol("theta", real=True)
    eta = sp.Function("eta")
    I_eta = sp.Symbol("I_eta", positive=True)

    p = eta(Zv - theta)
    S_theta = sp.diff(sp.log(p), theta)
    psi = ImplicitEstimand(parameter=theta, equation=autoeif.E(S_theta))

    res_density = derive(psi, identities=score_based_identities(
        parameter=theta, density=p, fisher_symbol=I_eta,
    ))
    res_score = derive(psi, identities=score_based_identities(
        parameter=theta, score=S_theta, fisher_symbol=I_eta,
    ))
    diff = sp.simplify(sp.expand(res_density.raw - res_score.raw))
    assert diff == 0, f"density form != score form: {diff}"


# =====================================================================
# vdV §25.28 Regression  Y = g_θ(X) + e,  E[e | X] = 0  — efficient (weighted) score
# =====================================================================
def test_regression_efficient_score_auto_simplifies():
    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Yv, Xv = Y.symbol(), X.symbol()
    Ys, Xs = Y.star(), X.star()
    theta = sp.Symbol("theta", real=True)

    g_func = sp.Function("g")(Xv, theta)
    g_dot = sp.diff(g_func, theta)
    sigma2 = sp.Function("sigma2")(Xv)
    I_tilde = sp.Symbol("I_tilde", positive=True)

    score = (Yv - g_func) * g_dot / sigma2
    psi = ImplicitEstimand(parameter=theta, equation=autoeif.E(score))

    res = derive(
        psi,
        identities=score_based_identities(
            parameter=theta,
            score=score,
            fisher_symbol=I_tilde,
            moment_constraints=[(Yv - g_func, Xv)],
        ),
    )

    g_star = sp.Function("g")(Xs, theta)
    g_dot_star = sp.diff(g_star, theta)
    sigma2_star = sp.Function("sigma2")(Xs)
    expected = (Ys - g_star) * g_dot_star / (sigma2_star * I_tilde)
    assert_canonical(res.raw, expected, msg="§25.28 weighted (efficient) score")


# =====================================================================
# vdV §25.28 Regression — *unweighted* OLS moment exercises conditional_moment_zero
# =====================================================================
def test_regression_unweighted_ols_moment_uses_conditional_moment_zero():
    """The unweighted OLS moment ``E[(Y - g_θ(X)) · ġ_θ(X)] = 0`` identifies
    θ but yields the OLS-EIF (NOT the §25.28 efficient EIF). Bartlett 1
    handles the numerator centring; Bartlett 2's ∂_θ S branch contains a
    surviving ``E[(Y - g)·ğ]`` term that only collapses via the
    conditional-moment constraint ``E[Y - g | X] = 0``.

    Expected canonical form (OLS-EIF):

        ψ_OLS(O*) = (Y* - g(X*, θ)) · ġ(X*, θ) / I_OLS
        I_OLS = E[ġ(X, θ)²]
    """
    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Yv, Xv = Y.symbol(), X.symbol()
    Ys, Xs = Y.star(), X.star()
    theta = sp.Symbol("theta", real=True)

    g_func = sp.Function("g")(Xv, theta)
    g_dot = sp.diff(g_func, theta)
    I_OLS = sp.Symbol("I_OLS", positive=True)

    score = (Yv - g_func) * g_dot
    psi = ImplicitEstimand(parameter=theta, equation=autoeif.E(score))

    res = derive(
        psi,
        identities=score_based_identities(
            parameter=theta,
            score=score,
            fisher_symbol=I_OLS,
            moment_constraints=[(Yv - g_func, Xv)],
        ),
    )

    g_star = sp.Function("g")(Xs, theta)
    g_dot_star = sp.diff(g_star, theta)
    expected = (Ys - g_star) * g_dot_star / I_OLS
    assert_canonical(res.raw, expected, msg="§25.28 unweighted OLS moment")
