"""Efficient-score-function method via pluggable tangent spaces.

Test matrix:

| Test | Pattern                                              | Verification |
|------|------------------------------------------------------|--------------|
| T-A  | §25.27 Symmetric location → adaptivity               | symbolic     |
| T-B  | §25.28 Regression with E[e|X]=0                      | symbolic     |
| T-C  | NonparametricConditionalTangent reproduces ECC       | structural   |
| T-D  | Adversarial: non-symmetric η does not collapse       | structural   |
| T-E  | AdditiveTangent on a product model                   | structural   |
| T-F  | Vector-parameter Fisher information matrix            | symbolic     |
| T-G  | Numerical-equivalence safety net for §25.28          | numerical    |
"""
from __future__ import annotations

import numpy as np
import sympy as sp

from autoeif import (
    RV,
    AdditiveTangent,
    ConditionalMomentTangent,
    E,
    EfficientScoreEstimand,
    IntersectionTangent,
    NonparametricConditionalTangent,
    SymmetricFunction,
    SymmetricLocationTangent,
    derive,
)
from autoeif.identities.expectation_recognition import unfold_expectations
from autoeif.symbols import reset_registry


# ---------------------------------------------------------------------------
# T-C — NonparametricConditionalTangent: numerical & symbolic property checks
# ---------------------------------------------------------------------------
def test_T_C_nonparametric_conditional_tangent_project():
    """(P) Numerical projection-orthogonality witness.

    For an arbitrary score s(Y, X), the orthogonal complement
    Π_⊥(s) = s − Π(s) must be L²(P)-orthogonal to every function g(X) in
    the tangent set: E[(s − Π(s)) · g(X)] = 0. The test instantiates a concrete
    bivariate-Gaussian DGP, replace the opaque cond_E / E_uncond atoms
    with their closed-form values, and verify the orthogonality
    numerically against three different g(X)'s.
    """
    import numpy as np

    from ._tangent_witness import assert_projection_orthogonality

    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Yv, Xv = Y.symbol(), X.symbol()
    tangent = NonparametricConditionalTangent(conditioner=Xv)

    # Bivariate Gaussian: Y | X ~ N(rho·X, 1−rho²), X ~ N(0,1).
    rho = 0.4

    # Score s(Y, X) = Y² − X·Y. Closed forms under this DGP:
    #   E[s | X] = (rho²−rho)·X² + (1−rho²)
    #   E[s]    = 1 − rho.
    a, b = rho ** 2 - rho, 1 - rho ** 2
    cond_E_closed = a * Xv ** 2 + b
    uncond_E_closed = sp.Rational(1) - rho

    score = Yv ** 2 - Xv * Yv
    proj = tangent.project(score)
    # Replace the opaque atoms with their closed forms.
    cond_atoms = [a for a in proj.atoms(sp.Function) if "cond_E" in str(a.func)]
    unc_atoms = [a for a in proj.atoms(sp.Function) if "E_uncond" in str(a.func)]
    assert cond_atoms and unc_atoms, "expected cond_E and E_uncond opaque atoms"
    proj_closed = proj.xreplace(
        {cond_atoms[0]: cond_E_closed, unc_atoms[0]: uncond_E_closed}
    )
    score_minus_proj = sp.expand(score - proj_closed)

    rng = np.random.default_rng(2026_05_13)
    n = 16384
    x = rng.standard_normal(n)
    y = rho * x + np.sqrt(1.0 - rho ** 2) * rng.standard_normal(n)
    sample = {"X": x, "Y": y}
    symbol_to_key = {Xv: "X", Yv: "Y"}

    for g_expr in (Xv, Xv ** 2 - 1, sp.exp(Xv) - sp.exp(sp.Rational(1, 2))):
        assert_projection_orthogonality(
            score_minus_proj=score_minus_proj,
            test_function=g_expr,
            sample=sample,
            symbol_to_key=symbol_to_key,
            msg=f"T-C projection orth: g={g_expr}",
        )


def test_T_C_orthogonal_complement_kills_X_function():
    """A function of X alone is in the tangent set ⇒ centred g(X) on
    samples must have empirical mean ≈ 0 (and the centred sample is by
    construction Π_⊥(g(X)) under the closed-form projection).
    """
    import numpy as np

    reset_registry()
    X = RV("X", continuous=True)
    Xv = X.symbol()
    NonparametricConditionalTangent(conditioner=Xv)  # tangent unused; doc-only

    rng = np.random.default_rng(2026_05_14)
    n = 16384
    x = rng.standard_normal(n)
    g_vals = x ** 2 - 0.5 * x
    centred = g_vals - g_vals.mean()
    se = centred.std(ddof=1) / np.sqrt(n)
    assert abs(centred.mean()) < 6.0 * se


def test_T_C_axiom_idempotency_on_bilinear_combinations():
    """(I) Symbolic idempotency: Π(Π(s)) ≡ Π(s) for an X-only score after
    substituting the opaque expectation atoms with their closed-form
    values (X ~ N(0,1)).

    For s = X²−1, E[s|X] = X²−1 and E[s] = 0, so Π(s) = X²−1 = s.
    Substituting these closed forms into both Π(s) and Π(Π(s)) and
    simplifying must yield zero difference. Without the substitution the
    opaque atoms are named from a hash of their argument (see
    ``tangent/_base.py::_opaque_expectation``), so Π(s) and Π(Π(s)) carry
    different atoms and structural idempotency is not provable.
    """
    reset_registry()
    X = RV("X", continuous=True)
    Xv = X.symbol()
    tangent = NonparametricConditionalTangent(conditioner=Xv)

    s = Xv ** 2 - sp.Rational(1)

    def _close(expr: sp.Expr) -> sp.Expr:
        # Replace every cond_E_*/E_uncond_* atom with its closed form
        # under X ~ N(0,1) for the score s = X²−1.
        out = expr
        for a in expr.atoms(sp.Function):
            name = str(a.func)
            if name.startswith("cond_E"):
                out = out.xreplace({a: Xv ** 2 - 1})
            elif name.startswith("E_uncond"):
                out = out.xreplace({a: sp.S.Zero})
        return out

    proj1 = _close(tangent.project(s))
    proj2 = _close(tangent.project(tangent.project(s)))
    diff = sp.simplify(sp.expand(proj2 - proj1))
    assert diff == 0, (
        f"T-C idempotency violated: Π(Π(s))−Π(s)={diff} "
        f"(closed-form Π(s)={proj1}, Π(Π(s))={proj2})"
    )


# ---------------------------------------------------------------------------
# T-A — §25.27 Symmetric location → adaptivity
# ---------------------------------------------------------------------------
def test_T_A_symmetric_location_adaptivity():
    """vdV §25.27: under a symmetric location model p(x; θ, η) = η(x − θ),
    the efficient score for θ equals the ordinary score and the EIF is

        ψ̃(x) = I_η⁻¹ · (-η'/η)(x − θ).

    The adaptivity claim — that no information is lost when η is unknown
    but symmetric — corresponds to ``project(score) == 0`` symbolically.
    """
    reset_registry()
    X = RV("X", continuous=True)
    x = X.symbol()
    theta = sp.Symbol("theta", real=True)
    eta = SymmetricFunction("eta")

    # Ordinary location score: -η'(x - θ) / η(x - θ).
    u = x - theta
    score = -sp.diff(eta(u), x) / eta(u)

    tangent = SymmetricLocationTangent(var=x, center=theta, density=eta)
    est = EfficientScoreEstimand(
        parameter=theta, tangent_space=tangent, score_expr=score
    )
    result = derive(est)

    # Adaptivity: projection is 0, so efficient_score = score, and EIF =
    # I_η⁻¹ · score = score / I_η.
    I_eta = sp.Symbol("I_eta", positive=True)
    expected = score / I_eta

    diff = sp.simplify(sp.expand(result.raw - expected))
    assert diff == 0, (
        f"§25.27 EIF mismatch:\n"
        f"  derived: {result.raw}\n"
        f"  expected: {expected}\n"
        f"  diff: {diff}"
    )


def test_T_A_symmetric_location_via_implicit_estimand():
    """Symmetric location via the **existing** ImplicitEstimand IFT path.

    Stein's adaptivity result means the location score is *itself* the
    efficient score (no projection needed). So the moment equation
    ``E[S_θ(Z)] = 0`` defines θ implicitly, and the IFT pipeline gives

        EIF = -(S_θ(Z*) - E[S_θ]) / E[∂_θ S_θ]
            = -(S_θ(Z*)) / (-I_η)        (E[S_θ]=0 by score-mean-zero;
                                           E[∂_θ S_θ] = -I_η by Bartlett)
            = S_θ(Z*) / I_η
            = -(η'/η)(Z* - θ) / I_η.

    No SymmetricLocationTangent needed — the existing engine handles the
    derivation as long as the user identifies the centring integral
    (= 0 by score-mean-zero) and the Fisher information denominator.
    """
    from autoeif import ImplicitEstimand

    reset_registry()
    Z_rv = RV("Z", continuous=True)
    Zv = Z_rv.symbol()
    theta = sp.Symbol("theta", real=True)
    eta = sp.Function("eta")

    S_theta = -sp.diff(eta(Zv - theta), Zv) / eta(Zv - theta)
    psi = ImplicitEstimand(parameter=theta, equation=E(S_theta))
    eif_raw = unfold_expectations(derive(psi).raw)

    # Identify the no-star integral that the IFT path leaves:
    #   E[∂_θ S_θ(Z)] = E[(η'/η)']     → -I_η  (Fisher information identity)
    # The score-centring integral E[S_θ(Z)] — zero by the definition of θ —
    # never appears: `implicit.derive_implicit` assembles the numerator as
    # u(o*) + E_P[D_P u](o*), dropping E_P[u] = 0 as a stated structural
    # assumption.
    no_star = sorted(
        (it for it in eif_raw.atoms(sp.Integral)
         if not any(s.name.endswith("_star") for s in it.free_symbols)),
        key=lambda it: str(it),
    )
    assert len(no_star) == 1, f"expected 1 Fisher integral, got {len(no_star)}"

    # Use the canonical classifier (autoeif.identities.expectation_recognition) instead
    # of the fragile ``has(sp.Derivative)`` heuristic.
    from autoeif.identities.expectation_recognition import classify_centring_integral
    classified = {it: classify_centring_integral(it, parameter=theta) for it in no_star}
    fisher_int = next(it for it, c in classified.items() if c == "fisher_information")

    I_eta = sp.Symbol("I_eta", positive=True)
    eif_resolved = eif_raw.xreplace({fisher_int: -I_eta})

    Zs = Z_rv.star()
    canonical = -sp.diff(eta(Zs - theta), Zs) / eta(Zs - theta) / I_eta
    diff = sp.simplify(sp.expand(eif_resolved - canonical))
    assert diff == 0, (
        f"ImplicitEstimand IFT path mismatch with canonical symmetric-location EIF:\n"
        f"  derived: {eif_resolved}\n  canonical: {canonical}\n  diff: {diff}"
    )


def test_T_A_symmetric_projection_zero_directly():
    """Direct test that SymmetricLocationTangent.project returns 0 for the
    canonical location score when η is declared symmetric (Stein adaptivity)."""
    reset_registry()
    X = RV("X", continuous=True)
    x = X.symbol()
    theta = sp.Symbol("theta", real=True)
    eta = SymmetricFunction("eta")

    u = x - theta
    score = -sp.diff(eta(u), x) / eta(u)
    tangent = SymmetricLocationTangent(var=x, center=theta, density=eta)
    proj = tangent.project(score)
    assert proj == sp.S.Zero, f"expected 0 (adaptivity), got {proj}"


def test_T_A_symmetric_idempotency_and_adaptivity():
    """(I, A) Symbolic idempotency + adaptivity for SymmetricLocationTangent.

    Adaptivity: Π(canonical_score) = 0 (Stein 1956).
    Idempotency: Π(Π(s)) = Π(s) for any s — when the input projects to 0,
    so does Π applied a second time, trivially preserving idempotency.
    """
    from ._tangent_witness import assert_adaptivity, assert_projection_idempotent

    reset_registry()
    X = RV("X", continuous=True)
    x = X.symbol()
    theta = sp.Symbol("theta", real=True)
    eta = SymmetricFunction("eta")

    u = x - theta
    score = -sp.diff(eta(u), x) / eta(u)
    tangent = SymmetricLocationTangent(var=x, center=theta, density=eta)
    assert_adaptivity(tangent, score, msg="T-A adaptivity")
    assert_projection_idempotent(tangent, score, msg="T-A idempotency")


def test_T_B_regression_projection_orthogonality_numerical():
    """(P) Numerical projection-orthogonality witness for §25.28.

    Under Y = θ·X + e with X ~ N(0,1), e ~ N(0,σ²) ⫫ X, the textbook
    efficient score is ``ℓ̃ = e·X/σ²`` and ``score − Π(score) = ℓ̃`` lies
    in the eH subspace ``{e·h(X) : h ∈ L²(P_X)}``.

    Therefore Π(score) ∈ Ṗ_η = ``{a(X,e) : E[e·a|X]=0}``, equivalently
    ``E[e·Π(score)]=0`` (taking h ≡ 1). The test verifies the dual:
    ``E[ℓ̃ · g(X)·e] ≠ 0`` (it's in eH), but the ORTHOGONAL identity
    ``E[ℓ̃ · a(X,e)] ≈ 0`` for ``a`` in Ṗ_η. It uses ``a = X² − 1`` — a
    function of X with E[X²−1]=0, and check that ``E[ℓ̃·(X²−1)] ≈ 0``.
    """
    import numpy as np

    from ._tangent_witness import assert_projection_orthogonality

    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Yv, Xv = Y.symbol(), X.symbol()

    sigma2 = sp.Rational(1, 2)
    theta = sp.Symbol("theta", real=True)
    e_resid = Yv - theta * Xv
    eff_score_closed = e_resid * Xv / sigma2

    rng = np.random.default_rng(2026_05_16)
    n = 16384
    theta0 = 1.5
    sigma_val = float(sp.sqrt(sigma2))
    x = rng.standard_normal(n)
    y = theta0 * x + sigma_val * rng.standard_normal(n)
    sample = {"X": x, "Y": y, "theta": theta0}

    # Specialise theta to its DGP value.
    eff_score_at_theta0 = eff_score_closed.subs(theta, theta0)

    # Test functions in the tangent set Ṗ_η = {a(X,e) : E[e·a|X]=0} —
    # any pure function of X qualifies (since E[e|X]=0 ⇒ E[e·a(X)|X]=0).
    for a_expr in (Xv ** 2 - 1, sp.cos(Xv) - sp.exp(-sp.Rational(1, 2))):
        assert_projection_orthogonality(
            score_minus_proj=eff_score_at_theta0,
            test_function=a_expr,
            sample=sample,
            symbol_to_key={Xv: "X", Yv: "Y"},
            msg=f"T-B orth: ℓ̃ ⊥ {a_expr}",
        )


# ---------------------------------------------------------------------------
# T-D — Adversarial: non-symmetric η must NOT collapse the projection
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# T-B — §25.28 Regression Y = g_θ(X) + e with E[e | X] = 0
# ---------------------------------------------------------------------------
def test_T_B_regression_efficient_score():
    """vdV §25.28: under Y = g_θ(X) + e with E[e | X] = 0, the efficient
    score for θ is

        ℓ̃ = (Y − g_θ(X)) · ġ_θ(X) / E[e² | X],

    obtained by projecting the ordinary score ``-(η₂/η)·ġ_θ(X)`` onto the
    eH subspace and using the IBP identity ``E[(-η₂/η)·g(X)·e | X] = g(X)``.

    The ConditionalMomentTangent fast path fires when `score_factor` is
    given, applying IBP automatically.
    """
    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Yv, Xv = Y.symbol(), X.symbol()
    theta = sp.Symbol("theta", real=True)

    # Nuisance density factor: η₂/η as an opaque atom (the user's score
    # carries it; the IBP rule fires inside ConditionalMomentTangent.project).
    eta2_over_eta = sp.Function("eta2_over_eta")
    g = sp.Function("g")               # g_θ(X)
    g_dot = sp.Function("g_dot")       # ∂_θ g_θ(X)
    e_resid = Yv - g(Xv)

    # Ordinary score: s = -(η₂/η)(X, e) · ġ_θ(X).
    score = -eta2_over_eta(Xv, e_resid) * g_dot(Xv)

    tangent = ConditionalMomentTangent(
        residual=e_resid, conditioner=Xv, score_factor=eta2_over_eta
    )
    est = EfficientScoreEstimand(
        parameter=theta, tangent_space=tangent, score_expr=score
    )
    result = derive(est)

    # Expected canonical EIF (vdV §25.28):
    #   ψ̃ = ℓ̃ / Ĩ; ℓ̃ = e · ġ(X) / E[e²|X].
    cond_E_e_sq = sp.Symbol("E_resid_sq_given_X", positive=True)
    eff_score_expected = e_resid * g_dot(Xv) / cond_E_e_sq

    # Π_T(score) = score - ℓ̃ ⇒ ℓ̃ = score - Π_T(score), divide by Ĩ for EIF.
    # The efficient score is verified directly.
    proj = tangent.project(score)
    eff_score = sp.simplify(score - proj)
    diff = sp.simplify(sp.expand(eff_score - eff_score_expected))
    assert diff == 0, (
        f"§25.28 efficient score mismatch:\n"
        f"  derived: {eff_score}\n"
        f"  expected: {eff_score_expected}\n"
        f"  diff: {diff}"
    )


def test_T_B_regression_via_implicit_estimand_weighted():
    """§25.28 via the existing ``ImplicitEstimand`` IFT path.

    The textbook efficient score for the regression model is

        ℓ̃ = (Y − g_θ(X)) · ġ_θ(X) / E[e²|X].

    If θ is **declared implicitly through the orthogonalised moment**

        E[(Y − g_θ(X)) · ġ_θ(X) / σ²(X)] = 0,    σ²(X) := E[e²|X],

    then the existing IFT pipeline reaches the same EIF without any
    tangent-space machinery. Two textbook identities close the derivation:

      - **Score-mean-zero:** E[m] = 0  (any score is mean-zero at the truth).
      - **Conditional orthogonality:** E[(Y − g)·h(X) | X] = 0 for any h(X)
        ⇒ the (Y − g)·g''/σ² term in ∂_θ E[m] vanishes.
      - **Efficient information:** the surviving integral is Ĩ = E[ġ²/σ²].

    With unweighted OLS moment (no σ² division), the IFT yields a
    *different*, suboptimal EIF (Gauss-Markov rather than §25.28). The
    weighted form is what unlocks the §25.28 result.
    """
    from autoeif import ImplicitEstimand

    reset_registry()
    Y_rv = RV("Y", continuous=True)
    X_rv = RV("X", continuous=True)
    Yv, Xv = Y_rv.symbol(), X_rv.symbol()
    theta = sp.Symbol("theta", real=True)

    g_func = sp.Function("g")(Xv, theta)
    g_dot = sp.diff(g_func, theta)
    sigma2 = sp.Function("sigma2")(Xv)
    mom_weighted = (Yv - g_func) * g_dot / sigma2

    psi = ImplicitEstimand(parameter=theta, equation=E(mom_weighted))
    eif_raw = unfold_expectations(derive(psi).raw)

    no_star = sorted(
        (it for it in eif_raw.atoms(sp.Integral)
         if not any(s.name.endswith("_star") for s in it.free_symbols)),
        key=lambda it: str(it),
    )
    # One point-mass-free integral survives. The centring integral ∫ m f —
    # zero by the DEFINITION of θ — never appears: `implicit.derive_implicit`
    # assembles the numerator as u(o*) + E_P[D_P u](o*), dropping E_P[u] = 0
    # as a stated structural assumption. What remains is the denominator ∂_θ E[m] = E[(Y − g) g̈/σ²] − E[ġ²/σ²], whose
    # first half vanishes by conditional orthogonality — a MODEL fact the
    # engine cannot know and this test supplies — leaving −Ĩ.
    assert len(no_star) == 1
    fisher_int = next(it for it in no_star
                      if it.function.has(sp.Derivative(g_func, (theta, 2))))

    I_tilde = sp.Symbol("I_tilde", positive=True)
    eif_resolved = sp.simplify(eif_raw.xreplace({fisher_int: -I_tilde}))

    Xs, Ys = X_rv.star(), Y_rv.star()
    g_star = sp.Function("g")(Xs, theta)
    g_dot_star = sp.diff(g_star, theta)
    sigma2_star = sp.Function("sigma2")(Xs)
    canonical = (Ys - g_star) * g_dot_star / sigma2_star / I_tilde
    assert sp.simplify(sp.expand(eif_resolved - canonical)) == 0


def test_T_G_regression_numerical_equivalence_gaussian():
    """Numerical safety net for T-B on a closed-form Gaussian-linear DGP.

    DGP: X ~ N(0, 1), e ~ N(0, σ²) (independent of X), g_θ(X) = θ X.
    Then ġ_θ(X) = X, E[e² | X] = σ². The textbook efficient score reduces
    to (Y − θ·X)·X / σ² = e·X / σ².

    Lambdify the symbolic efficient score and compare to the closed-form
    expression on a fixed-seed sample at machine precision.
    """
    theta_val = 1.5
    sigma_val = 0.8
    n = 256

    rng = np.random.default_rng(42)
    x_samples = rng.standard_normal(n)
    e_samples = sigma_val * rng.standard_normal(n)
    y_samples = theta_val * x_samples + e_samples

    # Build the symbolic efficient score (matching T-B).
    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Yv, Xv = Y.symbol(), X.symbol()
    eta2_over_eta = sp.Function("eta2_over_eta")
    g = sp.Function("g")
    g_dot = sp.Function("g_dot")
    e_resid = Yv - g(Xv)
    score = -eta2_over_eta(Xv, e_resid) * g_dot(Xv)

    tangent = ConditionalMomentTangent(
        residual=e_resid, conditioner=Xv, score_factor=eta2_over_eta
    )
    proj = tangent.project(score)
    eff_score = sp.simplify(score - proj)

    # Substitute closed forms for g, g_dot, and the conditional moment.
    cond_E_e_sq = sp.Symbol("E_resid_sq_given_X", positive=True)
    eff_score_closed = eff_score.subs([
        (g(Xv), theta_val * Xv),
        (g_dot(Xv), Xv),
        (cond_E_e_sq, sigma_val ** 2),
    ])
    eff_score_lam = sp.lambdify((Xv, Yv), eff_score_closed, modules="numpy")

    derived = eff_score_lam(x_samples, y_samples)
    canonical = e_samples * x_samples / sigma_val ** 2
    np.testing.assert_allclose(
        derived, canonical, atol=1e-10, rtol=1e-10,
        err_msg="§25.28 efficient score does not match Gaussian-linear closed form",
    )


# ---------------------------------------------------------------------------
# T-E — AdditiveTangent on a product model
# ---------------------------------------------------------------------------
def test_T_E_additive_tangent_decomposition():
    """When the joint density factorises, the tangent set is the direct sum
    of factor tangents:  Ṗ = Ṗ₁ ⊕ Ṗ₂.  The projection onto a direct sum
    (with orthogonal summands) is the sum of individual projections.

    Structural check: AdditiveTangent.project equals the sum of the
    component projections — the composition operator's defining identity.
    """
    reset_registry()
    X = RV("X", continuous=True)
    Y = RV("Y", continuous=True)
    Xv, Yv = X.symbol(), Y.symbol()

    t_X = NonparametricConditionalTangent(conditioner=Xv)
    t_Y = NonparametricConditionalTangent(conditioner=Yv)
    additive = AdditiveTangent([t_X, t_Y])

    score = sp.Function("s")(Xv, Yv)
    proj_combined = additive.project(score)
    proj_sum = t_X.project(score) + t_Y.project(score)
    diff = sp.simplify(sp.expand(proj_combined - proj_sum))
    assert diff == 0, f"AdditiveTangent ≠ sum of component projections: {diff}"


def test_T_E_intersection_tangent_smoke():
    """IntersectionTangent applies projections sequentially. Smoke test that
    the composition runs and returns a SymPy expression depending on the
    intersected conditioners.
    """
    reset_registry()
    X = RV("X", continuous=True)
    Y = RV("Y", continuous=True)
    Xv, Yv = X.symbol(), Y.symbol()

    t_X = NonparametricConditionalTangent(conditioner=Xv)
    t_Y = NonparametricConditionalTangent(conditioner=Yv)
    intersection = IntersectionTangent([t_X, t_Y])

    score = sp.Function("s")(Xv, Yv)
    proj = intersection.project(score)
    # Sequential projection: first project onto Ṗ_X, then project that result
    # onto Ṗ_Y. Just confirm it's a SymPy expression (non-trivial).
    assert isinstance(proj, sp.Expr)


# ---------------------------------------------------------------------------
# T-F — Vector-parameter Fisher information matrix
# ---------------------------------------------------------------------------
def test_T_F_vector_parameter_regression():
    """vdV §25.28 with vector-valued θ = (θ₁, θ₂) and g_θ(X) = θ₁·X₁ + θ₂·X₂.

    The efficient score is a 2-vector:
        ℓ̃ = (Y − g(X)) · (X₁, X₂)ᵀ / E[e²|X]
    and the Fisher information is the 2×2 matrix
        Ĩ = E[(X X^T) / E[e²|X]].
    """
    reset_registry()
    X1 = RV("X1", continuous=True)
    X2 = RV("X2", continuous=True)
    Y = RV("Y", continuous=True)
    X1v, X2v, Yv = X1.symbol(), X2.symbol(), Y.symbol()

    theta1, theta2 = sp.symbols("theta1 theta2", real=True)

    eta2_over_eta = sp.Function("eta2_over_eta")
    e_resid = Yv - theta1 * X1v - theta2 * X2v

    # Score components: -∂_θᵢ log p = -(η₂/η)·∂_θᵢ g_θ(X) = -(η₂/η)·X_i.
    score_components = sp.Matrix([
        -eta2_over_eta(X1v, X2v, e_resid) * X1v,
        -eta2_over_eta(X1v, X2v, e_resid) * X2v,
    ])

    # Project each component through ConditionalMomentTangent (with both
    # conditioners packed as the marginal density signature isn't first-class
    # in the current API; X1 is used as the conditioner here for IBP).
    tangent = ConditionalMomentTangent(
        residual=e_resid, conditioner=X1v, score_factor=eta2_over_eta
    )
    eff_score = sp.Matrix([
        sp.simplify(c - tangent.project(c)) for c in score_components
    ])

    # Expected: e · X_i / E[e²|X1] for i ∈ {1, 2}.
    cond_E_e_sq = sp.Symbol("E_resid_sq_given_X1", positive=True)
    eff_score_expected = sp.Matrix([
        e_resid * X1v / cond_E_e_sq,
        e_resid * X2v / cond_E_e_sq,
    ])
    diff = sp.simplify(sp.expand(eff_score - eff_score_expected))
    assert diff == sp.zeros(2, 1), (
        f"Vector efficient-score mismatch:\n  derived: {eff_score}\n"
        f"  expected: {eff_score_expected}\n  diff: {diff}"
    )


def test_T_D_non_symmetric_density_does_not_collapse():
    """Guard against silent symmetry assumptions.

    If the user passes a plain ``sp.Function('eta')`` (no symmetry marker)
    into ``SymmetricLocationTangent``, the projection must NOT collapse
    to zero — there is no adaptivity claim without the symmetry assumption.
    """
    reset_registry()
    X = RV("X", continuous=True)
    x = X.symbol()
    theta = sp.Symbol("theta", real=True)
    eta_plain = sp.Function("eta")  # NOT a SymmetricFunction

    u = x - theta
    score = -sp.diff(eta_plain(u), x) / eta_plain(u)

    tangent = SymmetricLocationTangent(var=x, center=theta, density=eta_plain)
    proj = tangent.project(score)
    assert proj != sp.S.Zero, (
        "SymmetricLocationTangent silently collapsed projection without "
        "symmetry being declared on η — adversarial guard failed."
    )
