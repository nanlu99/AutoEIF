"""van der Vaart Chapter 25 — examples checked in this module, with a coverage map.

Reference: van der Vaart (1998), *Asymptotic Statistics*, Chapter 25.

Coverage matrix
---------------

| vdV §        | Example                          | Where it lives                                                |
|--------------|----------------------------------|---------------------------------------------------------------|
| 25.15        | Parametric model                 | ``test_vdv_25_15_parametric_gaussian_location`` (this module) |
| 25.24        | Nonparametric / Empirical        | ``test_ex1_population_mean.py``                               |
| 25.27        | Symmetric location               | ``test_efficient_score.py::test_T_A_*``                       |
| 25.28        | Semiparametric regression        | ``test_efficient_score.py::test_T_B_*``                       |
| 25.38        | Current-status censoring         | ``test_vdv_tangent.py::test_vdv_25_38_current_status_censoring``|
| 25.46        | Wilcoxon / two-sample            | ``test_vdv_25_46_wilcoxon_two_sample`` (this module)          |
| 25.12.1      | Cox proportional hazards         | ``tests/cases/test_case_cox.py``                              |
| 25.11.2      | Exponential frailty              | ``test_vdv_tangent.py::test_vdv_25_11_2_exponential_frailty_gamma``|
| 25.11.3      | Partially linear regression      | ``test_eif_ex_catalog.py::test_partially_linear_regression``  |

The two tests of this module use **only** ``autoeif.derive`` (no tangent-space /
``EfficientScoreEstimand`` machinery), via the explicit ``Estimand`` path
for the Wilcoxon and the IFT path on ``ImplicitEstimand`` for the
parametric model.

Each test verifies the result on **two** axes:

1. **Symbolic.** The pipeline output, after canonicalising the
   centring integrals to scalar symbols, equals the textbook closed-form
   EIF up to ``simplify(expand(.))``.
2. **Numerical.** ``sympy.lambdify`` of the symbolic EIF agrees with a
   hand-coded closed-form implementation at machine precision on a
   fixed-seed Monte-Carlo sample drawn from the model's true DGP.
"""
from __future__ import annotations

import numpy as np
import sympy as sp
from _eif_equiv import assert_canonical

import autoeif
from autoeif import RV, E, Estimand, ImplicitEstimand
from autoeif.identities.expectation_recognition import unfold_expectations
from autoeif.symbols import reset_registry


# ---------------------------------------------------------------------------
# vdV §25.15 — Parametric model (Gaussian-location specialisation)
# ---------------------------------------------------------------------------
# Model.    X ~ N(θ, σ²) with σ² > 0 known; θ ∈ ℝ unknown.
# Estimand. Ψ(θ) := θ  (so χ̇_θ ≡ 1).
# Score.    ℓ̇_θ(x) = (x − θ) / σ²  (Gaussian location score).
# Fisher.   I_θ      = 1 / σ².
# vdV (25.15) yields  ψ̃ = χ̇ · I⁻¹ · ℓ̇ = σ² · (X − θ)/σ² = X − θ.
#
# Implementation note. θ is exposed to the engine implicitly via the
# moment equation E[ℓ̇_θ(X)] = 0 (true at the truth by score-mean-zero)
# and let ``autoeif.derive`` route through the IFT path. The IFT
# numerator is ``EIF_{E[ℓ̇]}`` produced by the standard pipeline, the
# denominator is ``∂_θ E[ℓ̇] = -E[1/σ²] = -1/σ²``, so the final EIF
# collapses to ``X* − E[X] = X* − θ``.
def test_vdv_25_15_parametric_gaussian_location():
    reset_registry()
    X = RV("X", continuous=True)
    Xv = X.symbol()
    theta = sp.Symbol("theta", real=True)
    sigma2 = sp.Symbol("sigma2", positive=True)

    # Implicit moment: E[(X − θ)/σ²] = 0 at the truth.
    score = (Xv - theta) / sigma2
    psi = ImplicitEstimand(parameter=theta, equation=E(score))
    eif_raw = unfold_expectations(autoeif.derive(psi).raw)

    # ---- 1. Symbolic check ---------------------------------------------
    # `implicit.derive_implicit` assembles the numerator as
    # u(o*) + E_P[D_P u](o*), dropping E[U(·, θ(P))] = 0 as a stated
    # structural assumption, so no no-star centring integral
    # ∫ (X − θ) f(X) dX is left to resolve and the output is already the
    # textbook EIF X* − θ.
    Xs = X.star()
    no_star = [
        it for it in eif_raw.atoms(sp.Integral)
        if not any(s.name.endswith("_star") for s in it.free_symbols)
    ]
    assert no_star == [], f"the defining relation was not applied: {no_star}"
    eif_resolved = eif_raw

    expected = Xs - theta
    assert_canonical(eif_resolved, expected,
                     msg="vdV §25.15 Gaussian-location EIF")

    # ---- 2. Numerical check --------------------------------------------
    # Sample X ~ N(θ₀, σ₀²); the symbolic EIF evaluated at each X_i must
    # equal X_i − θ₀ exactly (no σ² dependence after the IFT cancellation).
    theta0 = 0.7
    sigma0_sq = 1.4
    n = 512

    rng = np.random.default_rng(2025)
    x_samples = theta0 + np.sqrt(sigma0_sq) * rng.standard_normal(n)

    eif_closed = eif_resolved.subs([(theta, theta0), (sigma2, sigma0_sq)])
    eif_lam = sp.lambdify((Xs,), eif_closed, modules="numpy")
    derived = np.asarray(eif_lam(x_samples), dtype=float)

    canonical = x_samples - theta0
    np.testing.assert_allclose(
        derived, canonical, atol=1e-12, rtol=1e-12,
        err_msg="vdV §25.15: lambdified EIF does not match X − θ at machine precision",
    )

    # Sanity: empirical mean ≈ 0, empirical variance ≈ σ² (= I_θ⁻¹).
    assert abs(derived.mean()) < 6.0 * np.sqrt(sigma0_sq / n), (
        f"empirical mean of EIF should be ~0, got {derived.mean()}"
    )
    assert abs(derived.var(ddof=1) - sigma0_sq) < 0.4 * sigma0_sq, (
        f"empirical var should approximate I_θ⁻¹ = σ² = {sigma0_sq}, "
        f"got {derived.var(ddof=1)}"
    )


# ---------------------------------------------------------------------------
# vdV §25.46 — Wilcoxon / two-sample
# ---------------------------------------------------------------------------
# Model.    Joint observation (X, Y) ∈ ℝ². The textbook restricts the
#           model to product measures P = F × G (X ⫫ Y) with F, G fully
#           unknown. The test uses the *unrestricted* nonparametric model on
#           (X, Y) — strictly larger than the textbook tangent set — so
#           the engine returns the EIF on the full nonparametric tangent
#           space rather than the (smaller) product-measure projection.
# Estimand. Ψ(P) := P(X ≤ Y) = E[𝟙(X ≤ Y)] = E[H(Y − X)] where H is
#           the Heaviside step. Under independence this equals ∫ F dG,
#           the textbook target.
# Expected EIF (nonparametric, unrestricted):
#           ψ̃(x*, y*) = H(y* − x*) − Ψ(P)
# vdV (25.46) gives the *projected* form
#           ψ̃_{F×G}(x*, y*) = (1 − G_-(x*)) + F(y*) − 2Ψ
# obtained by L₂(F×G)-projecting the unrestricted gradient onto the
# additive tangent set Ṗ_F ⊕ Ṗ_G. The two are equal in expectation but
# the unrestricted form has *larger* L₂(P) norm by the projection
# inequality; this is what the test verifies numerically.
def test_vdv_25_46_wilcoxon_two_sample():
    reset_registry()
    X = RV("X", continuous=True)
    Y = RV("Y", continuous=True)
    Xv, Yv = X.symbol(), Y.symbol()

    # Estimand: Ψ = E[Heaviside(Y − X)].
    psi = Estimand(E(sp.Heaviside(Yv - Xv)))
    res = autoeif.derive(psi)

    # ---- 1. Symbolic check ---------------------------------------------
    Xs, Ys = X.star(), Y.star()
    psi_sym = sp.Symbol("psi", real=True)

    # The pipeline emits ``Heaviside(Y* − X*) − Expectation(Heaviside(Y − X))``;
    # the residual structured ``Expectation`` node represents Ψ.
    from autoeif.symbols import Expectation
    expectation_atoms = {a for a in res.raw.atoms(sp.Function)
                         if isinstance(a, Expectation)}
    assert len(expectation_atoms) == 1, (
        f"expected one Expectation atom (= Ψ), got {expectation_atoms}"
    )
    eif_canonical = res.raw.xreplace({next(iter(expectation_atoms)): psi_sym})

    expected = sp.Heaviside(Ys - Xs) - psi_sym
    assert_canonical(eif_canonical, expected,
                     msg="vdV §25.46 Wilcoxon two-sample (unrestricted nonparametric EIF)")

    # ---- 2. Numerical check --------------------------------------------
    # DGP: X ~ N(0, 1) ⫫ Y ~ N(μ, 1) with μ = 1.0.
    # Then Ψ = P(X ≤ Y) = P(Y − X ≥ 0) = Φ(μ/√2) since Y − X ~ N(μ, 2).
    mu = 1.0
    psi_truth = float(0.5 * (1.0 + sp.erf(sp.Rational(1, 1) / sp.sqrt(2)).evalf() ))  # for μ=1
    # Re-compute precisely via SymPy: Φ(μ/√2):
    psi_truth = float(sp.Rational(1, 2) * (1 + sp.erf(sp.Float(mu) / sp.sqrt(2))))

    rng = np.random.default_rng(0xC0FFEE)
    n = 4096
    x_samples = rng.standard_normal(n)
    y_samples = mu + rng.standard_normal(n)

    eif_closed = eif_canonical.subs(psi_sym, psi_truth)
    # SymPy maps Heaviside to numpy.heaviside via the built-in printer.
    # ``numpy.heaviside`` requires a second arg (value at 0); 0.5 is used
    # by default, but the difference is measure-zero for continuous DGPs.
    eif_lam = sp.lambdify((Xs, Ys), eif_closed, modules=["numpy"])
    derived = np.asarray(eif_lam(x_samples, y_samples), dtype=float)

    canonical = (y_samples >= x_samples).astype(float) - psi_truth
    np.testing.assert_allclose(
        derived, canonical, atol=1e-12, rtol=1e-12,
        err_msg="vdV §25.46: lambdified EIF disagrees with H(Y−X) − Ψ on Gaussian DGP",
    )

    # Sanity: empirical mean ≈ 0 (Bartlett identity for the EIF).
    se = 1.0 / np.sqrt(n)
    assert abs(derived.mean()) < 6.0 * se, (
        f"empirical mean of EIF should be ~0; got {derived.mean()} (6·SE = {6*se})"
    )

    # Bonus: verify the textbook *projected* EIF (1 − G(X*)) + F(Y*) − 2Ψ
    # has *smaller* L₂(P) norm than the unrestricted form, matching the
    # projection inequality from the textbook tangent-space derivation.
    from scipy.stats import norm
    F_at_Y = norm.cdf(y_samples - 0.0)            # F = N(0, 1) CDF
    G_at_X = norm.cdf(x_samples - mu)             # G = N(μ, 1) CDF
    projected_eif = (1.0 - G_at_X) + F_at_Y - 2.0 * psi_truth
    assert projected_eif.var() < derived.var(), (
        "projection inequality violated: projected EIF should have *smaller* "
        f"variance ({projected_eif.var()}) than unrestricted EIF "
        f"({derived.var()}) — this is the empirical fingerprint of the "
        "vdV §25.46 tangent-space projection."
    )
