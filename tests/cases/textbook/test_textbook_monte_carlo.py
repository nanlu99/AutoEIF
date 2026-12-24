"""Monte-Carlo numerical verification for textbook EIF tests that
also have symbolic checks.

For every estimand whose closed-form EIF is known, the tests verify on a fixed-
seed sample drawn from a closed-form DGP that

    (a) E[φ(O)] ≈ 0                          (Bartlett identity for the EIF)
    (b) Var(φ(O)) · I_β ≈ 1                   (semiparametric efficiency
                                              bound, where I_β is the
                                              efficient information).

For Cox-style estimands whose EIF carries a per-time-s integral against
the cumulative-hazard measure dΛ_0(s), the tests additionally **integrate the
per-s martingale increment over s** (Doob-Meyer / Riemann-Stieltjes
discretisation on the observed event grid) before applying the Monte-
Carlo identities. This exercises the full
``δ·(z − M₁/M₀(y)) − e^{βZ}·∫_0^y(z − M₁/M₀(s))·dΛ_0(s)`` shape from
vdV §25.12.1.

Coverage map
------------

| Source test (symbolic)                                | Monte-Carlo here                                    |
|-------------------------------------------------------|-----------------------------------------------------|
| ``test_ex1_population_mean.py``                       | ``test_ex1_population_mean_monte_carlo``            |
| ``test_ex4_covariance.py``                            | ``test_ex4_covariance_monte_carlo``                 |
| ``test_ex5_potential_outcome_mean.py``                | ``test_ex5_aipw_treated_arm_monte_carlo``           |
| ``test_score_based_identities.py::symmetric_location``| ``test_symmetric_location_monte_carlo``             |
| ``test_score_based_identities.py::regression``        | ``test_regression_efficient_score_monte_carlo``     |
| ``tests/cases/test_case_cox.py`` (plumbing-only)      | ``test_cox_per_s_integration_monte_carlo``          |
"""
from __future__ import annotations

import numpy as np
import sympy as sp

import autoeif
from autoeif import (
    RV,
    E,
    Estimand,
    ImplicitEstimand,
    Nuisance,
    Prob,
    derive,
)
from autoeif.identities.expectation_recognition import unfold_expectations
from autoeif.symbols import register_scalar_nuisance, reset_registry


# ---------------------------------------------------------------------------
# Helper: replace centring integrals with closed-form scalars.
# ---------------------------------------------------------------------------
def _no_star_integrals(expr: sp.Expr) -> list[sp.Integral]:
    return [
        it for it in expr.atoms(sp.Integral)
        if not any(s.name.endswith("_star") for s in it.free_symbols)
    ]


# ===========================================================================
# Ex1 — Population mean  Ψ = E[Y]
# ===========================================================================
# Closed-form EIF: φ(Y*) = Y* − Ψ.
# DGP: Y ~ N(μ, σ²). Then Ψ = μ, Var(φ) = σ².
# The "Fisher information" for the nonparametric Ψ = E[Y] estimand is
# the inverse semiparametric efficiency bound, I = 1/Var(Y) = 1/σ².
# So Var(φ) · I = σ²/σ² = 1.
def test_ex1_population_mean_monte_carlo():
    reset_registry()
    Y = RV("Y", continuous=True)
    psi = Estimand(E(Y))
    res = autoeif.derive(psi)

    # Canonicalise centring atom to ψ.
    from autoeif.symbols import Expectation
    psi_sym = sp.Symbol("psi", real=True)
    expectation_atoms = {a for a in res.raw.atoms(sp.Function)
                         if isinstance(a, Expectation)}
    integral_atoms = res.raw.atoms(sp.Integral)
    centring = next(iter(expectation_atoms or integral_atoms))
    eif_canonical = res.raw.xreplace({centring: psi_sym})

    # DGP sample.
    mu, sigma = 1.3, 1.7
    n = 8192
    rng = np.random.default_rng(2026_04_28)
    y_samples = mu + sigma * rng.standard_normal(n)

    Ys = Y.star()
    eif_lam = sp.lambdify((Ys, psi_sym), eif_canonical, modules="numpy")
    phi = np.asarray(eif_lam(y_samples, mu), dtype=float)

    # (a) Bartlett: E[φ] ≈ 0.
    se = phi.std(ddof=1) / np.sqrt(n)
    assert abs(phi.mean()) < 6.0 * se, (
        f"Ex1: Bartlett violated: E[φ]={phi.mean()}, 6·SE={6*se}"
    )

    # (b) Var(φ)·I ≈ 1 with I = 1/σ².
    I_eff = 1.0 / (sigma ** 2)
    var_times_I = phi.var(ddof=1) * I_eff
    assert abs(var_times_I - 1.0) < 0.1, (
        f"Ex1: efficiency-bound check Var(φ)·I = {var_times_I} "
        f"deviates from 1 by more than 10%"
    )


# ===========================================================================
# Ex4 — Covariance  Ψ = Cov(X, Y)
# ===========================================================================
# Closed-form EIF: φ(X*, Y*) = (X* − E[X])·(Y* − E[Y]) − Ψ.
# DGP: bivariate Gaussian with means (μ_X, μ_Y), variances (σ_X², σ_Y²),
# correlation ρ. Then Ψ = ρ·σ_X·σ_Y, and
#   E[(X−μ_X)²(Y−μ_Y)²] = (1 + 2ρ²) · σ_X² σ_Y²   (Isserlis / Wick for jointly Gaussian)
#   Var(φ) = E[(X−μ_X)²(Y−μ_Y)²] − Ψ² = (1 + ρ²) · σ_X² σ_Y²
# I = 1/Var(φ) ⇒ Var(φ)·I = 1 by definition. The test additionally checks
# Var(φ) matches the closed form.
def test_ex4_covariance_monte_carlo():
    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Yv, Xv = Y.symbol(), X.symbol()

    # Build the EIF symbolically as in test_ex4_covariance.py.
    EY = register_scalar_nuisance("EY", Yv)
    EX = register_scalar_nuisance("EX", Xv)
    psi = Estimand(E((Yv - EY()) * (Xv - EX())))
    raw = unfold_expectations(autoeif.derive(psi).raw)

    # Canonicalise residuals: any leftover Integral(X·Y·f, X, Y) AND any
    # structured ``Expectation(X*Y)`` atom — both equal Ψ + EX·EY.
    from autoeif.symbols import Expectation
    psi_sym = sp.Symbol("psi", real=True)
    leftover = _no_star_integrals(raw)
    for it in leftover:
        raw = raw.xreplace({it: psi_sym + EX() * EY()})
    expectation_atoms = [
        a for a in raw.atoms(sp.Function) if isinstance(a, Expectation)
    ]
    for ea in expectation_atoms:
        raw = raw.xreplace({ea: psi_sym + EX() * EY()})

    # DGP sample (bivariate Gaussian).
    mu_X, mu_Y = -0.4, 0.6
    sigma_X, sigma_Y = 1.1, 1.4
    rho = 0.3
    n = 8192
    rng = np.random.default_rng(2026_04_29)
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    x_samples = mu_X + sigma_X * z1
    y_samples = mu_Y + sigma_Y * (rho * z1 + np.sqrt(1 - rho ** 2) * z2)

    psi_truth = rho * sigma_X * sigma_Y
    Ys, Xs = Y.star(), X.star()
    eif_lam = sp.lambdify(
        (Xs, Ys, psi_sym, EX(), EY()),
        raw,
        modules="numpy",
    )
    phi = np.asarray(
        eif_lam(x_samples, y_samples, psi_truth, mu_X, mu_Y), dtype=float
    )

    # (a) Bartlett.
    se = phi.std(ddof=1) / np.sqrt(n)
    assert abs(phi.mean()) < 6.0 * se, (
        f"Ex4: Bartlett violated: E[φ]={phi.mean()}, 6·SE={6*se}"
    )

    # (b) Var(φ) matches Isserlis closed form (Var·I = 1 by I := 1/Var).
    # Exact: E[(X-μ_X)²(Y-μ_Y)²] = σ_X²σ_Y²(1+2ρ²), so
    # Var(φ) = (1+2ρ²)σ_X²σ_Y² - ρ²σ_X²σ_Y² = (1+ρ²)σ_X²σ_Y².
    var_truth = (1 + rho ** 2) * (sigma_X * sigma_Y) ** 2
    assert abs(phi.var(ddof=1) - var_truth) / var_truth < 0.1, (
        f"Ex4: Var(φ)={phi.var(ddof=1)} deviates >10% from analytic "
        f"(1+ρ²)σ_X²σ_Y² = {var_truth}"
    )


# ===========================================================================
# Ex5 — AIPW potential outcome mean  Ψ_a = E_Z[E[Y | A=a, Z]]
# ===========================================================================
# Closed-form EIF: φ(O*) = 1{A*=a}/π_a(Z*) · (Y* − μ_a(Z*)) + μ_a(Z*) − Ψ_a.
# DGP (logistic-style, treated arm a=1):
#   Z ~ N(0, 1)
#   A | Z ~ Bernoulli(π(Z)) with π(z) = expit(0.5 + 0.7·z)
#   Y | A=1, Z ~ N(μ_1(Z), σ²) with μ_1(z) = 1.0 + 0.5·z
#   Y | A=0, Z ~ N(μ_0(Z), σ²) with μ_0(z) = 0.0 - 0.3·z
# Ψ_1 = E[μ_1(Z)] = 1.0.
# I_eff = 1/Var(φ) so Var(φ)·I_eff = 1 by definition.
def _expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def test_ex5_aipw_treated_arm_monte_carlo():
    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=False)         # binary treatment / arm
    Z = RV("Z", continuous=True)
    Yv, Xv, Zv = Y.symbol(), X.symbol(), Z.symbol()

    a_value = 1
    mu_n = Nuisance(f"m{a_value}", E(Y | (sp.Eq(Xv, a_value), Zv)))
    pi_n = Nuisance(f"pi{a_value}", Prob(sp.Eq(Xv, a_value), given=(Zv,)))
    fz_n = Nuisance("fZ", ("marginal", (Z,)))
    psi = Estimand(
        E(E(Y | (sp.Eq(Xv, a_value), Zv)), over=(Z,))
    )
    res = autoeif.derive(psi, nuisances=[mu_n, pi_n, fz_n])

    psi_sym = sp.Symbol("psi", real=True)
    leftover = _no_star_integrals(res.raw)
    raw = res.raw
    if leftover:
        raw = raw.xreplace({leftover[0]: psi_sym})

    # DGP sample.
    n = 16384
    rng = np.random.default_rng(2026_04_30)
    z_samples = rng.standard_normal(n)
    pi_z = _expit(0.5 + 0.7 * z_samples)
    a_samples = (rng.uniform(size=n) < pi_z).astype(int)
    sigma = 0.6
    mu1_z = 1.0 + 0.5 * z_samples
    mu0_z = 0.0 - 0.3 * z_samples
    y_samples = np.where(
        a_samples == 1,
        mu1_z + sigma * rng.standard_normal(n),
        mu0_z + sigma * rng.standard_normal(n),
    )

    psi_truth = 1.0   # E[μ_1(Z)] = 1.0 + 0.5·E[Z] = 1.0.

    Xs, Ys, Zs = X.star(), Y.star(), Z.star()
    pi_fn = sp.Function("pi1")
    mu_fn = sp.Function("m1")
    # ``KroneckerDelta(X*, 1)`` does not lambdify to a vectorised numpy
    # expression. Substitute it with a fresh placeholder symbol that is
    # fed the indicator array (A == 1) at evaluation time.
    ind_sym = sp.Symbol("ind_A_eq_1", real=True)
    raw_indicator_safe = raw.xreplace({sp.KroneckerDelta(Xs, 1): ind_sym})
    eif_lam = sp.lambdify(
        (ind_sym, Ys, Zs, pi_fn(Zs), mu_fn(Zs), psi_sym),
        raw_indicator_safe,
        modules="numpy",
    )
    phi = np.asarray(
        eif_lam((a_samples == 1).astype(float), y_samples, z_samples,
                pi_z, mu1_z, psi_truth),
        dtype=float,
    )

    # (a) Bartlett.
    se = phi.std(ddof=1) / np.sqrt(n)
    assert abs(phi.mean()) < 6.0 * se, (
        f"Ex5: Bartlett violated: E[φ]={phi.mean()}, 6·SE={6*se}"
    )

    # (b) Var(φ)·I_eff = 1 with I_eff := 1/Var_analytic. The analytic
    # variance (Robins/Rotnitzky 1995) for AIPW under correctly-specified
    # nuisances:
    #     Var(φ) = E[ σ²/π(Z) + (μ_1(Z) − Ψ)² ]
    var_analytic = float(np.mean(sigma ** 2 / pi_z + (mu1_z - psi_truth) ** 2))
    var_times_I = phi.var(ddof=1) / var_analytic
    assert abs(var_times_I - 1.0) < 0.1, (
        f"Ex5: Var(φ)·I_eff = {var_times_I} deviates from 1 by >10%"
    )


# ===========================================================================
# Score-based identities §25.27 — Symmetric (Gaussian) location
# ===========================================================================
# Specialise η = standard normal density. Score = (X − θ)/1 = X − θ.
# Fisher information I_η = 1. EIF = (X* − θ)/I_η = X* − θ.
# Var(φ) = 1, so Var(φ)·I_η = 1.
def test_symmetric_location_monte_carlo():
    reset_registry()
    Z = RV("Z", continuous=True)
    Zv = Z.symbol()
    theta = sp.Symbol("theta", real=True)
    eta = sp.Function("eta")
    I_eta = sp.Symbol("I_eta", positive=True)

    score = -sp.diff(eta(Zv - theta), Zv) / eta(Zv - theta)
    psi = ImplicitEstimand(parameter=theta, equation=E(score))
    eif_raw = unfold_expectations(derive(psi).raw)

    # Resolve the Fisher integral (=−I_η). The Bartlett centring integral
    # (=0 by the definition of θ) is resolved by the engine's verified
    # defining relation and does not appear.
    no_star = sorted(_no_star_integrals(eif_raw), key=lambda it: str(it))
    assert len(no_star) == 1
    from autoeif.identities.expectation_recognition import classify_centring_integral
    classified = {it: classify_centring_integral(it, parameter=theta) for it in no_star}
    fisher_int = next(it for it, c in classified.items() if c == "fisher_information")
    eif_resolved = eif_raw.xreplace({fisher_int: -I_eta})

    # Specialise η = Gaussian standard density. SymPy emits the location
    # score's η-derivative inside ``Subs(Derivative(eta(_xi_1), _xi_1), …)``;
    # the cleanest way to specialise is to ``replace`` the symbol ``eta``
    # itself with a Python lambda for the Gaussian, then call ``.doit()``
    # so the Subs/Derivative nodes evaluate.
    Zs = Z.star()
    gauss_lambda = lambda u: sp.exp(-(u ** 2) / 2) / sp.sqrt(2 * sp.pi)
    eif_specialised = eif_resolved.replace(eta, gauss_lambda).doit()
    eif_closed = sp.simplify(eif_specialised.subs(I_eta, sp.S.One))

    theta0 = 0.5
    n = 8192
    rng = np.random.default_rng(2026_05_01)
    z_samples = theta0 + rng.standard_normal(n)
    eif_lam = sp.lambdify((Zs, theta), eif_closed, modules="numpy")
    phi = np.asarray(eif_lam(z_samples, theta0), dtype=float)

    se = phi.std(ddof=1) / np.sqrt(n)
    assert abs(phi.mean()) < 6.0 * se, (
        f"§25.27 Bartlett violated: E[φ]={phi.mean()}, 6·SE={6*se}"
    )
    # Var(φ) · I_η ≈ 1 (here I_η = 1 for standard Gaussian).
    var_times_I = phi.var(ddof=1) * 1.0
    assert abs(var_times_I - 1.0) < 0.1, (
        f"§25.27 Var(φ)·I_η = {var_times_I} deviates from 1 by >10%"
    )


# ===========================================================================
# Score-based identities §25.28 — Weighted regression (Gaussian-linear)
# ===========================================================================
# DGP: X ~ N(0, 1); ε ~ N(0, σ²) ⫫ X; Y = θ·X + ε.
#   ġ_θ(X) = X, σ²(X) = σ², so ℓ̃ = (Y − θX)·X / σ².
#   I_tilde = E[X²/σ²] = 1/σ², so EIF = ℓ̃ / I_tilde = (Y − θX)·X.
#   Var(EIF) = E[X² ε²] = σ², so Var·I_tilde = σ²·(1/σ²) = 1.
def test_regression_efficient_score_monte_carlo():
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
    psi = ImplicitEstimand(parameter=theta, equation=E(score))
    eif_raw = unfold_expectations(derive(psi).raw)

    # Resolve the one no-star integral left: the denominator ∂_θ E[m], whose
    # conditional-orthogonality half vanishes (a model fact supplied here)
    # leaving −Ĩ. The two centring pieces (zero by the definition of θ) are
    # resolved by the engine's verified defining relation and do not appear.
    no_star = sorted(_no_star_integrals(eif_raw), key=lambda it: str(it))
    assert len(no_star) == 1, f"expected 1 denominator integral, got {len(no_star)}"
    fisher_int = next(it for it in no_star
                      if it.function.has(sp.Derivative(g_func, (theta, 2))))
    eif_resolved = eif_raw.xreplace({fisher_int: -I_tilde})

    # Specialise to linear g(X, θ) = θ·X, σ²(X) = σ² constant.
    sigma_val = 0.7
    eif_closed = eif_resolved.subs([
        (sp.Function("g")(Xs, theta), theta * Xs),
        (sp.Derivative(theta * Xs, theta), Xs),
        (sp.Function("sigma2")(Xs), sigma_val ** 2),
        (I_tilde, sp.S.One / (sigma_val ** 2)),
    ])

    theta0 = 1.5
    n = 8192
    rng = np.random.default_rng(2026_05_02)
    x_samples = rng.standard_normal(n)
    y_samples = theta0 * x_samples + sigma_val * rng.standard_normal(n)
    eif_lam = sp.lambdify((Xs, Ys, theta), eif_closed, modules="numpy")
    phi = np.asarray(eif_lam(x_samples, y_samples, theta0), dtype=float)

    se = phi.std(ddof=1) / np.sqrt(n)
    assert abs(phi.mean()) < 6.0 * se, (
        f"§25.28 Bartlett violated: E[φ]={phi.mean()}, 6·SE={6*se}"
    )
    # Var(φ) · I_tilde ≈ 1.
    var_times_I = phi.var(ddof=1) * (1.0 / sigma_val ** 2)
    assert abs(var_times_I - 1.0) < 0.1, (
        f"§25.28 Var(φ)·I_tilde = {var_times_I} deviates from 1 by >10%"
    )


# ===========================================================================
# Cox §25.12.1 — Per-time-s integration of the martingale-residual EIF
# ===========================================================================
# vdV (25.12.1):
#     ℓ̃(x) = δ·(z − M₁/M₀(y))  −  e^{βz} · ∫_0^y (z − M₁/M₀(s)) · dΛ_0(s)
# where M_k(s) = E[1_{Y≥s}·Z^k·e^{βZ}].
#
# DGP (single covariate, scalar β):
#   Z ~ N(0, 1)
#   T | Z ~ Exp(λ_T·e^{β·Z})    (Cox proportional hazards with constant
#                                 baseline λ_T(t) ≡ λ_T, so Λ_0(t) = λ_T·t)
#   C | Z ~ Exp(λ_C)             ⫫ T | Z
#   Y = T ∧ C,  Δ = 1{T ≤ C}
# Closed forms used in the Monte-Carlo:
#   M_k(s) = E[1{Y ≥ s}·Z^k·e^{βZ}]
#         = E[ Z^k·e^{βZ} · P(T ≥ s | Z)·P(C ≥ s | Z) ]
#         = E[ Z^k·e^{βZ} · exp(−λ_T·e^{βZ}·s) · exp(−λ_C·s) ]
# computed by Monte-Carlo over Z.
#
# This test demonstrates the **per-s integration** explicitly: the time
# grid is discretised at the observed Y values, the martingale residual is
# evaluated at each s, integrated against dΛ_0(s) = λ_T·ds, and combined
# with the jump term. Then Monte Carlo verifies
#     (a) E[ℓ̃] ≈ 0           (Bartlett at the truth)
#     (b) Var(ℓ̃) · Ĩ ≈ 1     where Ĩ := 1 / Var(ℓ̃)_analytic
def test_cox_per_s_integration_monte_carlo():
    """Cox §25.12.1: per-s integration of ℓ̃ + Bartlett + efficiency check."""
    # ---- DGP sample --------------------------------------------------------
    beta_truth = 0.3
    lam_T = 0.5
    lam_C = 0.4
    n = 4096
    rng = np.random.default_rng(2026_05_03)

    z_samples = rng.standard_normal(n)
    rate_T = lam_T * np.exp(beta_truth * z_samples)
    t_samples = rng.exponential(scale=1.0 / rate_T)
    c_samples = rng.exponential(scale=1.0 / lam_C, size=n)
    y_samples = np.minimum(t_samples, c_samples)
    delta_samples = (t_samples <= c_samples).astype(float)

    # ---- M_0(s), M_1(s) closed-form expectations via large reference Z ----
    # M_k(s) is computed as E[Z^k·e^{βZ} · e^{−λ_T·e^{βZ}·s} · e^{−λ_C·s}]
    # by averaging over a high-density Z grid (Gaussian quadrature done
    # via dense MC, since closed-form requires non-elementary special
    # functions).
    n_ref = 200_000
    z_ref = rng.standard_normal(n_ref)
    exp_bz_ref = np.exp(beta_truth * z_ref)

    def M_k(s_grid: np.ndarray, k: int) -> np.ndarray:
        # Returns array shape (len(s_grid),).
        s_col = s_grid[:, None]                       # (S, 1)
        weights = (z_ref ** k) * exp_bz_ref           # (n_ref,)
        survival = np.exp(-lam_T * exp_bz_ref * s_col - lam_C * s_col)
        return (weights * survival).mean(axis=1)      # (S,)

    # ---- Per-s integration: ∫_0^Y_i (Z_i − M₁/M₀(s)) · dΛ_0(s) -----------
    # Discretise: trapezoid on a fine common grid up to max(Y).
    s_grid = np.linspace(0.0, y_samples.max() + 1e-9, 512)
    M0_grid = M_k(s_grid, 0)
    M1_grid = M_k(s_grid, 1)
    ratio_grid = M1_grid / M0_grid                    # (S,)

    # For each subject i, integrate (Z_i − ratio(s)) · λ_T · ds over [0, Y_i].
    # Vectorised: cumulate over the grid, then index at s = Y_i.
    integrand_grid_per_subj = (
        z_samples[:, None] - ratio_grid[None, :]      # (n, S)
    ) * lam_T
    # Cumulative integral via trapezoid.
    ds = np.diff(s_grid)
    cum_int = np.cumsum(
        0.5 * (integrand_grid_per_subj[:, :-1] + integrand_grid_per_subj[:, 1:]) * ds,
        axis=1,
    )                                                  # (n, S-1)
    cum_int = np.concatenate([np.zeros((n, 1)), cum_int], axis=1)  # (n, S)
    # Locate the grid index just below Y_i.
    idx = np.clip(np.searchsorted(s_grid, y_samples) - 1, 0, len(s_grid) - 1)
    integral_at_Y = cum_int[np.arange(n), idx]        # (n,)

    # Per-s ratio at Y_i.
    ratio_at_Y = np.interp(y_samples, s_grid, ratio_grid)

    # ---- Assemble ℓ̃(x) ----------------------------------------------------
    jump_term = delta_samples * (z_samples - ratio_at_Y)
    drift_term = np.exp(beta_truth * z_samples) * integral_at_Y
    eff_score = jump_term - drift_term

    # ---- (a) Bartlett: E[ℓ̃] ≈ 0 ------------------------------------------
    se = eff_score.std(ddof=1) / np.sqrt(n)
    assert abs(eff_score.mean()) < 6.0 * se, (
        f"Cox §25.12.1 Bartlett violated: E[ℓ̃]={eff_score.mean()}, "
        f"6·SE={6*se}"
    )

    # ---- (b) Var(ℓ̃) ≈ Ĩ_analytic ----------------------------------------
    # IMPORTANT: Ĩ must be computed independently of ℓ̃ (otherwise the
    # check collapses to an algebraic identity). The closed-form
    # expression for Ĩ_β under the constant-baseline Cox DGP is used, computed
    # from a large independent reference draw over Z (NOT from ``eff_score``).
    # For an *efficient score* (not the EIF), Var(ℓ̃) = Ĩ at the truth.
    from ._dml_dgp import ExponentialCoxDGP
    dgp = ExponentialCoxDGP(beta=beta_truth, lam_T=lam_T, lam_C=lam_C)
    I_eff_analytic = dgp.fisher_eff_analytic(n_ref=20_000, seed=4567)
    var_emp = eff_score.var(ddof=1)
    rel = abs(var_emp - I_eff_analytic) / I_eff_analytic
    assert rel < 0.20, (
        f"Cox §25.12.1: Var(ℓ̃)={var_emp:.4g} deviates from analytic Ĩ_β="
        f"{I_eff_analytic:.4g} by {rel*100:.1f}% (>20%) — independent witness"
    )
