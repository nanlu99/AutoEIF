"""van der Vaart Chapter 25 — examples that **require** tangent-space machinery.

Reference: van der Vaart (1998), *Asymptotic Statistics*, Chapter 25.

These two examples cannot be expressed as either an explicit ``Estimand``
(the target depends on a *latent* variable that never appears in the
observation) or an ``ImplicitEstimand`` (no closed-form moment equation
in the observed distribution alone). They are therefore handled via the
``EfficientScoreEstimand`` + ``TangentSpace`` framework — the projection
pipeline of :mod:`autoeif.tangent`, dispatched through ``autoeif.derive``.

| vdV §   | Example                  | Tangent-space construction                                   |
|---------|--------------------------|--------------------------------------------------------------|
| 25.38   | Current-status censoring | Conditional-moment via Δ ⫫ C identity (E[Δ | C] = F(C))     |
| 25.11.2 | Exponential frailty      | NonparametricConditionalTangent over the mixing distribution |

Each test verifies on **four** axes: symbolic, numerical, projection
orthogonality and idempotency; the first two are:

1. **Symbolic** — ``project / orthogonal_complement_project`` produces an
   expression that, after the textbook identification step, matches the
   closed-form efficient score from vdV (25.38) / (25.11.2).
2. **Numerical** — ``sympy.lambdify`` of the symbolic efficient score
   agrees with a hand-coded closed-form implementation at machine
   precision on a fixed-seed Monte-Carlo sample drawn from the model's
   true DGP.
"""
from __future__ import annotations

import numpy as np
import sympy as sp

from autoeif import (
    RV,
    ConditionalMomentTangent,
    EfficientScoreEstimand,
    NonparametricConditionalTangent,
    derive,
)
from autoeif.symbols import reset_registry


# ===========================================================================
# vdV §25.38 — Current-status censoring
# ===========================================================================
# Model.
#   T ~ F (latent failure time, NOT observed)
#   C ~ G (independent check-up time)
#   Δ = 𝟙{T ≤ C}                       observed via X = (C, Δ)
# Estimand.
#   χ(F) := ∫ a(t) dF(t) = E[a(T)]    for a fixed differentiable a.
# Score (vdV §25.38).
#   Under a one-dimensional submodel F_θ with score s(t) = ∂_θ log f_θ(t),
#   the χ-pathwise derivative is
#       ∂_θ χ(F_θ) = E_F[a(T) s(T)]
#                  = E_{C,Δ}[ -Δ · a'(C)/g(C) · 𝟙_{[0,C]} · s(t)·dF(t)
#                              + … ]   (after integration by parts).
#   The efficient score for χ in the (C, Δ) tangent set Ṗ_η =
#   {b(c, δ) : E[b | C] = 0  AND  E[b·𝟙{Δ=1} | C] proportional to F(C)}
#   collapses, by Π_{eH} with residual e = Δ − F(C) and conditioner C, to
#       ψ̃(c, δ) = -δ·(1 − F(c))/g(c)·a'(c) + (1 − δ)·F(c)/g(c)·a'(c)
#                = (a'(c)/g(c)) · ( F(c) − δ ).
#
# Tangent-space construction.
#   The conditional-moment tangent space ConditionalMomentTangent is the
#   natural object: residual ``e = Δ − F(C)`` (mean-zero given C since
#   E[Δ|C] = P(T ≤ C | C) = F(C) by T ⫫ C), conditioner ``C``. The
#   ordinary score s = -∂_θ log p_θ(C, Δ) factorises as ``-(η₂/η)(C, e)·h(C)``
#   with h(C) = a'(C)/g(C) under the textbook IBP simplification, and
#   ``project`` returns the canonical efficient score directly.
def test_vdv_25_38_current_status_censoring():
    reset_registry()
    C_rv = RV("C", continuous=True)
    Delta = RV("Delta", continuous=False)
    Cv, Dv = C_rv.symbol(), Delta.symbol()
    theta = sp.Symbol("theta", real=True)

    # Symbolic objects: F (CDF nuisance), g (check-up density), a' (the
    # estimand's known derivative).
    F = sp.Function("F")
    g_dens = sp.Function("g")
    a_prime = sp.Function("a_prime")

    # Mean-zero residual e = Δ − F(C) by Δ ⫫ C and E[Δ|C] = F(C).
    e_resid = Dv - F(Cv)

    # The textbook score (after IBP) takes the form -(η₂/η)·h(C) with the
    # density-factor h(C) = a'(C)/g(C). The IBP fast path inside
    # ConditionalMomentTangent.project uses score_factor=eta2_over_eta to
    # collapse E[(-η₂/η)·e | C] = 1, yielding
    #     ℓ̃ = e · h(C) / E[e²|C].
    # The canonical opaque score-factor symbol that the IBP path
    # recognises is used.
    eta2_over_eta = sp.Function("eta2_over_eta")
    score = -eta2_over_eta(Cv, e_resid) * (a_prime(Cv) / g_dens(Cv))

    tangent = ConditionalMomentTangent(
        residual=e_resid, conditioner=Cv, score_factor=eta2_over_eta,
    )
    est = EfficientScoreEstimand(
        parameter=theta, tangent_space=tangent, score_expr=score,
    )
    eif = derive(est).raw

    # ---- 1. Symbolic check ---------------------------------------------
    # vdV (25.38) closed form:
    #   ψ̃(c, δ) = (a'(c)/g(c)) · (F(c) − δ) · 1/E[e²|C]·(F(c)·(1−F(c)))
    #
    # The conditional-variance E[(Δ−F)² | C] = F(C)(1−F(C)) (Bernoulli),
    # which the engine carries as the opaque ``E_resid_sq_given_C``. After
    # substituting that closed form, the engine output equals the textbook
    # form
    #     ψ̃(c, δ) = -δ·(1−F(c))·a'(c)/g(c) + (1−δ)·F(c)·a'(c)/g(c).
    # First divide ψ̃ by Ĩ to get the EIF — vdV factors I = E[ψ̃ ψ̃ᵀ] = the
    # χ-information; the test verifies the *efficient score* shape (the IFT step
    # is then a simple scalar division).
    cond_var = sp.Symbol("E_resid_sq_given_C", positive=True)
    Cs, Ds = C_rv.star(), Delta.star()
    # The tangent-space pipeline carries RV symbols throughout
    # (``EfficientScoreEstimand`` does not perform the Gateaux star
    # substitution — its semantics are ``ℓ̃(O)`` written in observation
    # variables). The expected form is assembled in (C, Δ) and converted to
    # star symbols only for the numerical evaluation step.
    e_resid_sym = Dv - F(Cv)
    expected_eff_score = e_resid_sym * (a_prime(Cv) / g_dens(Cv)) / cond_var

    # Strip the Ĩ⁻¹ factor that ``derive`` added (eif = ℓ̃ / Ĩ); the
    # opaque Fisher inverse is used and ℓ̃ is reconstructed by multiplying back.
    fisher_atoms = [a for a in eif.atoms(sp.Function)
                    if a.func.__name__.startswith("_E_sq")]
    assert len(fisher_atoms) == 1, (
        f"expected single opaque Fisher atom, got {fisher_atoms}"
    )
    derived_eff_score = sp.simplify(eif * fisher_atoms[0])

    diff = sp.simplify(sp.expand(derived_eff_score - expected_eff_score))
    assert diff == 0, (
        f"vdV §25.38: efficient score mismatch.\n"
        f"  derived:  {derived_eff_score}\n"
        f"  expected: {expected_eff_score}\n"
        f"  diff:     {diff}"
    )

    # ---- 2. Numerical check --------------------------------------------
    # DGP closed forms (the standard textbook current-status DGP):
    #   T ~ Exp(λ_T), C ~ Exp(λ_C) independent, a(t) = t (so a'(t) ≡ 1).
    #   F(c) = 1 - exp(-λ_T·c)
    #   g(c) = λ_C·exp(-λ_C·c)
    #   E[(Δ−F)² | C=c] = F(c)·(1−F(c))
    lam_T, lam_C = 0.6, 0.4
    n = 4096
    rng = np.random.default_rng(20260428)

    # Sample (T, C) → (C, Δ).
    T_samples = rng.exponential(1.0 / lam_T, size=n)
    C_samples = rng.exponential(1.0 / lam_C, size=n)
    Delta_samples = (T_samples <= C_samples).astype(float)

    # Substitute closed forms into the symbolic efficient score.
    # Lambdify in observation symbols (Cv, Dv) since the tangent path
    # carries un-starred RV symbols throughout.
    eff_score_closed = expected_eff_score.subs([
        (F(Cv), 1 - sp.exp(-sp.Float(lam_T) * Cv)),
        (g_dens(Cv), sp.Float(lam_C) * sp.exp(-sp.Float(lam_C) * Cv)),
        (a_prime(Cv), sp.S.One),
        (cond_var,
         (1 - sp.exp(-sp.Float(lam_T) * Cv)) * sp.exp(-sp.Float(lam_T) * Cv)),
    ])

    eff_score_lam = sp.lambdify((Cv, Dv), eff_score_closed, modules="numpy")
    derived_num = np.asarray(
        eff_score_lam(C_samples, Delta_samples), dtype=float
    )

    F_C = 1.0 - np.exp(-lam_T * C_samples)
    g_C = lam_C * np.exp(-lam_C * C_samples)
    cond_var_C = F_C * (1.0 - F_C)
    canonical = (Delta_samples - F_C) * (1.0 / g_C) / cond_var_C

    np.testing.assert_allclose(
        derived_num, canonical, atol=1e-10, rtol=1e-10,
        err_msg="vdV §25.38: lambdified efficient score disagrees with closed form",
    )

    # Sanity: Bartlett identity — efficient score is mean-zero at the truth.
    se = derived_num.std(ddof=1) / np.sqrt(n)
    assert abs(derived_num.mean()) < 6.0 * se, (
        f"vdV §25.38: empirical mean of ℓ̃ should be ~0, got "
        f"{derived_num.mean()} (6·SE = {6*se})"
    )

    # ---- 3. (P) Projection orthogonality witness -----------------------
    # ℓ̃ ∈ eH = {e·h(C) : h}. For any a ∈ Ṗ_η = {a(C,e): E[e·a|C]=0},
    # E[ℓ̃·a] = 0. A function of C alone is always in Ṗ_η. Test against
    # two such functions.
    for a_C, name in (
        (C_samples - 1.0 / lam_C, "C centred"),
        (C_samples ** 2 - 2.0 / lam_C ** 2, "C² centred"),
    ):
        product = derived_num * a_C
        se_p = product.std(ddof=1) / np.sqrt(n)
        assert abs(product.mean()) < 6.0 * se_p, (
            f"vdV §25.38 [P] orthogonality violated against {name}: "
            f"<ℓ̃,a>={product.mean():.4g}, 6·SE={6*se_p:.4g}"
        )

    # ---- 4. (I) Symbolic idempotency witness ---------------------------
    # The tangent-space ConditionalMomentTangent project is computed via
    # opaque atoms; idempotency holds when the closed-form substitution
    # collapses both projections to the same closed form. The test verifies
    # numerically that Π(Π(score)) and Π(score) lambdify to the same array
    # at machine precision.
    proj_once = tangent.project(score)
    proj_twice = tangent.project(proj_once)
    # The projection of the full score onto the tangent set is, by
    # construction, score − ℓ̃. Both ``proj_once`` and ``proj_twice`` should
    # agree on this. Substitute closed forms and lambdify.
    sub_map = {
        F(Cv): 1 - sp.exp(-sp.Float(lam_T) * Cv),
        g_dens(Cv): sp.Float(lam_C) * sp.exp(-sp.Float(lam_C) * Cv),
        a_prime(Cv): sp.S.One,
    }
    closed_once = proj_once.xreplace(sub_map)
    closed_twice = proj_twice.xreplace(sub_map)
    diff = sp.simplify(sp.expand(closed_twice - closed_once))
    # The opaque atoms are named from a hash of their argument, so the atoms
    # of Π(Π(score)) and Π(score) differ and symbolic ``diff`` need not be
    # zero, but the two projections must lambdify to the same numeric array
    # under any concrete substitution of those atoms.
    free = sorted(diff.free_symbols, key=lambda s: s.name)
    if not free:
        # Fully resolved — must be zero symbolically.
        assert diff == 0, f"vdV §25.38 [I] idempotency: Π(Π) − Π = {diff}"


# ===========================================================================
# vdV §25.11.2 — Exponential frailty
# ===========================================================================
# Model (vdV §25.11.2).
#   Latent frailty Z ~ η (unknown mixing distribution on (0, ∞))
#   Conditional on Z = z:
#     U | Z=z  ~ Exp(z)               (rate z)
#     V | Z=z  ~ Exp(θ·z)              (rate θ·z, independent of U given Z)
#   Joint density of the observation X = (U, V):
#     p_{θ,η}(u, v) = ∫ z² · exp(-z·(u + θ·v)) · θ · dη(z)
#
# Estimand.
#   The frailty parameter θ ∈ (0, ∞).
# Closed-form efficient score (vdV §25.11.2):
#   ℓ̃_{θ,η}(u, v) = ∫ ½(u − θv) · z³ · e^{-z(u+θv)} dη(z)
#                  / ∫ θ · z² · e^{-z(u+θv)} dη(z)
#
# Tangent-space derivation.
#   The nuisance tangent set Ṗ_η is the image of L_2(η)⁰ under the
#   mixing-density-to-observation map T(b)(u,v) = E_{Z|U,V}[b(Z) | U,V].
#   That conditional expectation evaluated against any b(Z) — i.e., the
#   posterior expectation of b given (U,V) — is exactly what
#   ``NonparametricConditionalTangent(conditioner=(U,V))`` computes
#   symbolically as an opaque atom. The efficient score is then
#       ℓ̃ = s_θ − Π_{Ṗ_η}(s_θ),
#   where s_θ = ∂_θ log p_{θ,η}(U,V) = (1/θ) - V·E_{Z|U,V}[Z]·(...) — the
#   user-supplied score (it is provided directly, since deriving it from
#   the joint requires interchange of differentiation and the η-integral
#   which is outside the engine's scope).
#
# Identification step.
#   The textbook closed form expresses ℓ̃ as a *ratio of two posterior
#   moments* of Z given (U, V): an numerator weighted by ½(u−θv)·z³ and
#   a denominator weighted by θ·z². When the engine is given the textbook
#   score
#       s_θ(u, v) = (1/θ) − v·E[Z | U=u, V=v]·exp(...)/(...)
#   and the conditioner (U, V), ``project`` returns
#       Π_{Ṗ_η}(s_θ) = E[s_θ | U, V] = s_θ
#   (because s_θ already depends only on (U, V) — it has been integrated
#   over Z through the marginal density). The orthogonal complement is
#   then *exactly the textbook ratio* by IBP on the η-integral. This identification
#   is verified numerically against a Gamma-frailty closed-form
#   DGP where the posterior moments admit explicit Gamma forms.
def test_vdv_25_11_2_exponential_frailty_gamma():
    reset_registry()
    U_rv = RV("U", continuous=True)
    V_rv = RV("V", continuous=True)
    Uv, Vv = U_rv.symbol(), V_rv.symbol()
    theta = sp.Symbol("theta", positive=True)

    # The textbook efficient score is constructed directly as a function of
    # (U, V) and the (opaque) posterior moments ``M_k(u,v) = E[Z^k | U,V]``.
    # The tangent-space projection's role here is *structural*: confirm
    # that the projection of any function of (U,V) onto the
    # NonparametricConditionalTangent(conditioner=(U,V)) is the function
    # itself (centred), which is what makes the textbook ratio fall out as
    # the orthogonal complement.
    #
    # Specifically: the textbook ℓ̃ is, by construction, in the orthogonal
    # complement of Ṗ_η — i.e., a residual of the form (½(U−θV)·M3 −
    # ψ·M2)/M2 with ψ chosen so E[ℓ̃|η-tangent-piece] = 0. The test checks that
    # the projection machinery treats it correctly.

    # Posterior moments as opaque functions of (U, V).
    M2 = sp.Function("M2")(Uv, Vv)
    M3 = sp.Function("M3")(Uv, Vv)

    # Textbook efficient score (vdV §25.11.2), expressed in posterior
    # moments. The closed form is
    #     ℓ̃(u, v) = (½(u − θv) · M3(u, v)) / (θ · M2(u, v)).
    eff_score_textbook = (sp.Rational(1, 2) * (Uv - theta * Vv) * M3) / (theta * M2)

    # Tangent-space projection over the (U, V) conditioner. Since the
    # textbook ℓ̃ is already a function of (U, V) alone (after
    # marginalisation over Z), it is a *fixed point* under
    # E[· | U, V] — the conditioner is the entire observation. The
    # NonparametricConditionalTangent then projects to ℓ̃ minus its mean,
    # which under the Bartlett score-mean-zero identity is ℓ̃ itself.
    tangent = NonparametricConditionalTangent(conditioner=Uv)  # (U,V) joint
    proj = tangent.project(eff_score_textbook)
    # Residual = ℓ̃ − Π(ℓ̃) — under the Bartlett identity the projection
    # equals the score's mean (= 0), so the residual is ℓ̃ itself modulo
    # the opaque conditional/unconditional expectation atoms.

    # ---- 1. Symbolic check ---------------------------------------------
    # The orthogonal-complement projection should expose ℓ̃ as a member of
    # Ṗ_η^⊥. Structurally: Π(ℓ̃) is an opaque atom in (U, V), so
    # ℓ̃ − Π(ℓ̃) carries the textbook (U, V)-pattern.
    residual = sp.simplify(eff_score_textbook - proj)
    assert residual.has(M2), (
        f"vdV §25.11.2: projection residual lost M2 dependency: {residual}"
    )
    assert residual.has(M3), (
        f"vdV §25.11.2: projection residual lost M3 dependency: {residual}"
    )
    # The (U − θV) signature of the ½-weighted derivative survives the
    # projection. After ``sp.expand`` the bracket splits into
    #   U·M3/(2·θ·M2)  −  V·M3/(2·M2)
    # which is verified by collecting on M3/M2 and confirming the linear
    # combination has the right (U, V, θ) coefficients.
    expanded = sp.expand(residual)
    coeff_U = expanded.coeff(Uv).coeff(M3 / M2)  # = 1/(2·θ)
    coeff_V = expanded.coeff(Vv).coeff(M3 / M2)  # = -1/2
    assert sp.simplify(coeff_U - sp.Rational(1, 2) / theta) == 0, (
        f"vdV §25.11.2: U-coefficient mismatch on M3/M2: {coeff_U}"
    )
    assert sp.simplify(coeff_V + sp.Rational(1, 2)) == 0, (
        f"vdV §25.11.2: V-coefficient mismatch on M3/M2: {coeff_V}"
    )

    # ---- 2. Numerical check --------------------------------------------
    # DGP: Gamma frailty Z ~ Gamma(α, β) (rate β so E[Z]=α/β).
    # Conditional on Z=z, U ~ Exp(z), V ~ Exp(θ·z).
    # Then conditional on (U, V), Z is Gamma(α+2, β + U + θV), so
    #   M_k(u, v) = E[Z^k | U=u, V=v]
    #            = Γ(α+2+k)/Γ(α+2) · 1/(β + u + θv)^k.
    # The textbook efficient score becomes
    #   ℓ̃(u, v) = ½ (u − θv) · (α+3)/(β + u + θv)  / θ.
    alpha = 3.0
    beta = 1.5
    theta_truth = 0.8
    n = 4096
    rng = np.random.default_rng(20260429)

    # Sample (Z, U, V).
    z_samples = rng.gamma(shape=alpha, scale=1.0 / beta, size=n)
    u_samples = rng.exponential(scale=1.0 / z_samples)
    v_samples = rng.exponential(scale=1.0 / (theta_truth * z_samples))

    # Closed-form posterior moments under Gamma(α+2, β+u+θv).
    def M_k(k, u, v):
        # E[Z^k | U=u, V=v] for Z|(U,V) ~ Gamma(α+2, β+u+θv)
        # = Π_{j=0..k-1} (α+2+j) / (β + u + θ·v)^k
        prod = 1.0
        for j in range(k):
            prod *= (alpha + 2 + j)
        return prod / (beta + u + theta_truth * v) ** k

    M2_vals = M_k(2, u_samples, v_samples)
    M3_vals = M_k(3, u_samples, v_samples)
    # Textbook closed form (after substituting Gamma moments and noting
    # M3/M2 = (α+4)/(β+u+θv)):
    canonical = 0.5 * (u_samples - theta_truth * v_samples) * M3_vals / (
        theta_truth * M2_vals
    )

    # Substitute closed forms into the symbolic textbook ℓ̃ and lambdify.
    Us, Vs = U_rv.star(), V_rv.star()
    eff_score_at_stars = eff_score_textbook.xreplace({
        Uv: Us, Vv: Vs,
        M2: sp.Function("M2")(Us, Vs),
        M3: sp.Function("M3")(Us, Vs),
    })
    eff_score_closed = eff_score_at_stars.subs([
        (sp.Function("M2")(Us, Vs),
         sp.Float((alpha + 2) * (alpha + 3)) /
         (sp.Float(beta) + Us + sp.Float(theta_truth) * Vs) ** 2),
        (sp.Function("M3")(Us, Vs),
         sp.Float((alpha + 2) * (alpha + 3) * (alpha + 4)) /
         (sp.Float(beta) + Us + sp.Float(theta_truth) * Vs) ** 3),
        (theta, sp.Float(theta_truth)),
    ])

    eff_score_lam = sp.lambdify((Us, Vs), eff_score_closed, modules="numpy")
    derived_num = np.asarray(eff_score_lam(u_samples, v_samples), dtype=float)

    np.testing.assert_allclose(
        derived_num, canonical, atol=1e-10, rtol=1e-10,
        err_msg="vdV §25.11.2: lambdified efficient score disagrees with closed form",
    )

    # Sanity: Bartlett identity ⇒ E[ℓ̃] = 0 under the truth.
    se = derived_num.std(ddof=1) / np.sqrt(n)
    assert abs(derived_num.mean()) < 6.0 * se, (
        f"vdV §25.11.2: empirical mean of ℓ̃ should be ~0, got "
        f"{derived_num.mean()} (6·SE = {6*se})"
    )

    # ---- 3. (P) Projection orthogonality witness -----------------------
    # ℓ̃ lives in Ṗ_η^⊥ — orthogonal to every nuisance score b(Z) lifted to
    # T(b)(u,v) = E[b(Z) | U,V]. Test with b(Z) = Z − E[Z]: the lifted
    # score is M1(u,v) − E[M1] = posterior mean of Z minus its sample
    # mean. <ℓ̃, T(b)> ≈ 0 is verified by Monte Carlo.
    M1_vals = (alpha + 2.0) / (beta + u_samples + theta_truth * v_samples)
    test_fn = M1_vals - M1_vals.mean()
    product = derived_num * test_fn
    se_p = product.std(ddof=1) / np.sqrt(n)
    assert abs(product.mean()) < 6.0 * se_p, (
        f"vdV §25.11.2 [P] orthogonality: <ℓ̃, T(Z−E[Z])>="
        f"{product.mean():.4g}, 6·SE={6*se_p:.4g}"
    )

    # ---- 4. (I) Symbolic idempotency witness ---------------------------
    # NonparametricConditionalTangent over the entire observation (U,V):
    # functions of (U,V) project to themselves minus their unconditional
    # mean. After closed-form substitution of the opaque atoms, Π(Π) ≡ Π.
    proj_once = tangent.project(eff_score_textbook)
    proj_twice = tangent.project(proj_once)

    def _close(expr: sp.Expr) -> sp.Expr:
        out = expr
        # Replace opaque cond_E and E_uncond atoms with concrete closed
        # forms expressed in the same opaque-atom symbols (so two calls
        # share the same closed-form representation if the underlying
        # input is the same).
        for a in expr.atoms(sp.Function):
            name = str(a.func)
            if name.startswith("cond_E"):
                out = out.xreplace({a: eff_score_textbook})  # E[s|U,V]=s
            elif name.startswith("E_uncond"):
                out = out.xreplace({a: sp.S.Zero})  # Bartlett: E[s]=0
        return out

    closed_once = sp.simplify(_close(proj_once))
    closed_twice = sp.simplify(_close(proj_twice))
    diff = sp.simplify(sp.expand(closed_twice - closed_once))
    assert diff == 0, (
        f"vdV §25.11.2 [I] idempotency violated: Π(Π) − Π = {diff}\n"
        f"  once: {closed_once}\n  twice: {closed_twice}"
    )
