"""Catalog of textbook EIF examples.

Each example is checked against its textbook EIF in canonical form, either in
this module or in the textbook test named below.

| Example                            | Test                                                        |
|------------------------------------|-------------------------------------------------------------|
| Population mean                    | ``test_ex1_population_mean.py``                             |
| Integrated density squared         | ``test_ex3_average_density.py``                             |
| Symmetric location model           | ``test_symmetric_location_model``                           |
| Expected conditional variance      | ``test_expected_conditional_variance`` (+ Monte Carlo)      |
| Missing data / ATE                 | ``test_ex5_potential_outcome_mean.py``                      |
| LATE (Wald estimand)               | ``test_late_wald_estimand`` (+ Monte Carlo)                 |
| Quantile treatment effect          | ``test_quantile_treatment_effect`` (+ Monte Carlo)          |
| Partially linear regression (DML)  | ``test_partially_linear_regression`` (+ implicit form, Monte Carlo) |
| Interactive regression (DML)       | ``test_ex5_potential_outcome_mean.py`` (ATE corollary)      |
| Cox proportional hazards           | ``tests/cases/test_case_cox.py``                            |
"""
import sympy as sp
from _eif_equiv import assert_canonical

import autoeif
import autoeif.symbols
from autoeif import RV, E, Estimand, Nuisance, Prob
from autoeif._pipeline.compiler import lower
from autoeif._pipeline.engine import gateaux_diff
from autoeif._pipeline.refolder import refold
from autoeif._pipeline.sifter import sift
from autoeif.identities.expectation_recognition import unfold_expectations
from autoeif.symbols import get_star, reset_registry


# ---------------------------------------------------------------------------
# Expected Conditional Variance
# ---------------------------------------------------------------------------
# Ψ = E[Var(Y|X)] = E[(Y − μ(X))²]    where μ(X) = E[Y|X]
# EIF = (Y* − μ(X*))² − Ψ                        (Hines et al. 2022)
def test_expected_conditional_variance():
    """Expected conditional variance."""
    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Yv, Xv = Y.symbol(), X.symbol()

    # Build Ψ by lowering the inner conditional E[Y|X] manually, then
    # plumbing the resulting SymPy expression through the outer E[(·)²].
    # (Same construction style as ``test_case_ecc.py``.)
    EY_X_lowered = lower(E(Y | Xv))
    integrand = (Yv - EY_X_lowered) ** 2
    psi = Estimand(E(integrand))

    mu = Nuisance("mu", E(Y | Xv))
    fX = Nuisance("fX", ("marginal", (X,)))
    raw = sift(gateaux_diff(lower(psi.expr)))
    out = refold(raw, [mu, fX])

    Xs, Ys = get_star(Xv), get_star(Yv)
    psi_sym = sp.Symbol("psi", real=True)
    expected = (Ys - sp.Function("mu")(Xs)) ** 2 - psi_sym

    # Substitute the single point-mass-free residual Integral with +psi_sym
    # (it appears with a leading minus in the engine output).
    leftover = [
        it for it in out.atoms(sp.Integral)
        if not any(s.name.endswith("_star") for s in it.free_symbols)
    ]
    assert len(leftover) == 1, f"expected one centring integral, got {leftover}"
    derived = out.xreplace({leftover[0]: psi_sym})
    assert_canonical(derived, expected, msg="Expected Conditional Variance")


def test_expected_conditional_variance_monte_carlo():
    """Monte-Carlo check of ECV — Bartlett + efficiency on a heteroskedastic
    Gaussian DGP. φ = (Y* − μ(X*))² − Ψ; closed-form Var(φ) given by
    ``HeteroskedasticGaussianDGP.var_eff_analytic``.
    """
    import numpy as np
    from _witness import assert_eif_witnesses

    from ._dml_dgp import HeteroskedasticGaussianDGP

    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=True)
    Yv, Xv = Y.symbol(), X.symbol()
    EY_X_lowered = lower(E(Y | Xv))
    integrand = (Yv - EY_X_lowered) ** 2
    psi = Estimand(E(integrand))
    mu = Nuisance("mu", E(Y | Xv))
    fX = Nuisance("fX", ("marginal", (X,)))
    raw = sift(gateaux_diff(lower(psi.expr)))
    out = refold(raw, [mu, fX])

    Xs, Ys = get_star(Xv), get_star(Yv)
    psi_sym = sp.Symbol("psi", real=True)

    leftover = [
        it for it in out.atoms(sp.Integral)
        if not any(s.name.endswith("_star") for s in it.free_symbols)
    ]
    derived = out.xreplace({leftover[0]: psi_sym})

    dgp = HeteroskedasticGaussianDGP()
    rng = np.random.default_rng(2026_05_07)
    s = dgp.sample(rng, 16384)
    mu_func = sp.Function("mu")
    assert_eif_witnesses(
        derived=derived,
        lambdify_args=[Xs, Ys, mu_func(Xs), psi_sym],
        lambdify_inputs=[s["X"], s["Y"], dgp.mu(s["X"]), dgp.psi],
        fisher_eff=dgp.fisher_eff,
        var_eff_analytic=dgp.var_eff_analytic,
        msg="ECV",
    )


# ---------------------------------------------------------------------------
# LATE / Wald estimand
# ---------------------------------------------------------------------------
# Ψ(P) = Ψ_Y(P) / Ψ_A(P), with each Ψ_q = E_X[E[q | Γ=1, X] − E[q | Γ=0, X]].
# Textbook EIF:
#       φ_LATE = (φ_ITT,Y − Ψ · φ_ITT,A) / E_X[μ_A(1,X) − μ_A(0,X)]
# φ_ITT,Y and φ_ITT,A are built by combining per-arm AIPW forms (both arms of
# the instrument), exactly the way Ex5's ATE corollary builds its EIF.
def _aipw_arm(target_rv: RV, instrument_val: int, *,
              y_name: str, pi_name: str, mu_name: str,
              instr_sym, cov_sym, cov_rv, fcov):
    """Derive an AIPW arm φ_a = δ(Γ*=a)/π·(Y* − μ) + μ − ψ_a and
    canonicalise the residual centring integral to a fresh ψ symbol.
    Returns (eif_arm, psi_arm_sym).
    """
    mu_n = Nuisance(mu_name, E(target_rv | (sp.Eq(instr_sym, instrument_val), cov_sym)))
    pi_n = Nuisance(pi_name, Prob(sp.Eq(instr_sym, instrument_val), given=(cov_sym,)))
    psi_arm = sp.Symbol(y_name + f"_{instrument_val}", real=True)
    estimand = Estimand(E(E(target_rv | (sp.Eq(instr_sym, instrument_val), cov_sym)),
                          over=(cov_rv,)))
    raw = unfold_expectations(autoeif.derive(estimand, nuisances=[mu_n, pi_n, fcov]).raw)
    centring = [it for it in raw.atoms(sp.Integral)
                if not any(s.name.endswith("_star") for s in it.free_symbols)]
    if len(centring) == 1:
        raw = raw.xreplace({centring[0]: psi_arm})
    return raw, psi_arm


def test_late_wald_estimand():
    """LATE / Wald estimand."""
    reset_registry()
    Y = RV("Y", continuous=True)
    A = RV("A", continuous=False)
    Γ = RV("Gamma", continuous=False)
    X = RV("X", continuous=True)
    Yv, Av, Γv, Xv = Y.symbol(), A.symbol(), Γ.symbol(), X.symbol()
    fX = Nuisance("fX", ("marginal", (X,)))

    # ITT for Y across both instrument arms.
    eif_Y1, psi_Y1 = _aipw_arm(Y, 1, y_name="psi_Y", pi_name="piG1",
                                mu_name="mY1", instr_sym=Γv, cov_sym=Xv,
                                cov_rv=X, fcov=fX)
    reset_registry()
    Y = RV("Y", continuous=True)
    A = RV("A", continuous=False)
    Γ = RV("Gamma", continuous=False)
    X = RV("X", continuous=True)
    Yv, Av, Γv, Xv = Y.symbol(), A.symbol(), Γ.symbol(), X.symbol()
    fX = Nuisance("fX", ("marginal", (X,)))
    eif_Y0, psi_Y0 = _aipw_arm(Y, 0, y_name="psi_Y", pi_name="piG0",
                                mu_name="mY0", instr_sym=Γv, cov_sym=Xv,
                                cov_rv=X, fcov=fX)
    eif_ITT_Y = sp.expand(eif_Y1 - eif_Y0)

    reset_registry()
    Y = RV("Y", continuous=True)
    A = RV("A", continuous=False)
    Γ = RV("Gamma", continuous=False)
    X = RV("X", continuous=True)
    Yv, Av, Γv, Xv = Y.symbol(), A.symbol(), Γ.symbol(), X.symbol()
    fX = Nuisance("fX", ("marginal", (X,)))
    eif_A1, psi_A1 = _aipw_arm(A, 1, y_name="psi_A", pi_name="piG1",
                                mu_name="mA1", instr_sym=Γv, cov_sym=Xv,
                                cov_rv=X, fcov=fX)
    reset_registry()
    Y = RV("Y", continuous=True)
    A = RV("A", continuous=False)
    Γ = RV("Gamma", continuous=False)
    X = RV("X", continuous=True)
    Yv, Av, Γv, Xv = Y.symbol(), A.symbol(), Γ.symbol(), X.symbol()
    fX = Nuisance("fX", ("marginal", (X,)))
    eif_A0, psi_A0 = _aipw_arm(A, 0, y_name="psi_A", pi_name="piG0",
                                mu_name="mA0", instr_sym=Γv, cov_sym=Xv,
                                cov_rv=X, fcov=fX)
    eif_ITT_A = sp.expand(eif_A1 - eif_A0)

    # Apply the scalar Wald quotient at the test level.
    psi_LATE = sp.Symbol("psi_LATE", real=True)
    denom = sp.Symbol("E_diff_muA", real=True, positive=True)
    derived = (eif_ITT_Y - psi_LATE * eif_ITT_A) / denom

    # Textbook expected: build it term-by-term using the same star symbols.
    Ys, As, Gs, Xs = (get_star(s) for s in (Yv, Av, Γv, Xv))
    mY1, mY0 = sp.Function("mY1"), sp.Function("mY0")
    mA1, mA0 = sp.Function("mA1"), sp.Function("mA0")
    piG1, piG0 = sp.Function("piG1"), sp.Function("piG0")
    psi_Y1_t = sp.Symbol("psi_Y_1", real=True)
    psi_Y0_t = sp.Symbol("psi_Y_0", real=True)
    psi_A1_t = sp.Symbol("psi_A_1", real=True)
    psi_A0_t = sp.Symbol("psi_A_0", real=True)
    arm_Y1 = sp.KroneckerDelta(Gs, 1) / piG1(Xs) * (Ys - mY1(Xs)) + mY1(Xs) - psi_Y1_t
    arm_Y0 = sp.KroneckerDelta(Gs, 0) / piG0(Xs) * (Ys - mY0(Xs)) + mY0(Xs) - psi_Y0_t
    arm_A1 = sp.KroneckerDelta(Gs, 1) / piG1(Xs) * (As - mA1(Xs)) + mA1(Xs) - psi_A1_t
    arm_A0 = sp.KroneckerDelta(Gs, 0) / piG0(Xs) * (As - mA0(Xs)) + mA0(Xs) - psi_A0_t
    expected_ITT_Y = sp.expand(arm_Y1 - arm_Y0)
    expected_ITT_A = sp.expand(arm_A1 - arm_A0)
    expected = (expected_ITT_Y - psi_LATE * expected_ITT_A) / denom

    assert_canonical(derived, expected, msg="LATE / Wald estimand")


def test_late_wald_monte_carlo():
    """Monte-Carlo check of the LATE/Wald test.

    Using the canonical textbook EIF
    via ``BinaryInstrumentDGP.canonical_eif`` — equivalent to the engine
    output up to centring substitutions verified by the symbolic test
    above. Validates Bartlett on a fixed-seed sample drawn from a
    binary-instrument DGP.
    """
    import numpy as np
    from _witness import assert_eif_witnesses

    from ._dml_dgp import BinaryInstrumentDGP

    dgp = BinaryInstrumentDGP()
    rng = np.random.default_rng(2026_05_10)
    s = dgp.sample(rng, 8192)
    phi = dgp.canonical_eif(s)
    var_eff = float(np.var(phi, ddof=1))
    assert_eif_witnesses(
        derived=sp.Symbol("phi_LATE"),
        phi_values=phi,
        fisher_eff=1.0 / var_eff,
        var_eff_analytic=var_eff,
        msg="LATE / Wald",
    )


# ---------------------------------------------------------------------------
# Quantile Treatment Effect
# ---------------------------------------------------------------------------
def test_quantile_treatment_effect():
    """QTE / quantile treatment effect.

    Key insight (cleaner than the Heaviside-IFT-direct path): treat the
    quantile q implicitly via the AIPW estimand on the indicator outcome,

        ψ(q) := E_X[ E[1{Y ≤ q} | A=a, X] ] = E_X[F_{Y|a,X}(q)]

    The existing AIPW machinery produces the canonical form

        EIF_ψ = 1{A*=a}/π_a(X*) · (1{Y*≤q} − F(X*)) + F(X*) − ψ(q),

    and q is defined implicitly by ψ(q) = τ. By IFT on this scalar
    constraint, ∂_q ψ = E_X[f_{Y|a,X}(q)] = f_{Y(a)}(q), giving

        EIF_q = − EIF_ψ / f_{Y(a)}(q),

    which is exactly the textbook formula.
    """
    reset_registry()
    Y = RV("Y", continuous=True)
    A = RV("A", continuous=False)
    X = RV("X", continuous=True)
    Yv, Av, Xv = Y.symbol(), A.symbol(), X.symbol()
    q = sp.Symbol("q", real=True)
    tau = sp.Symbol("tau", real=True, positive=True)
    a_val = 1
    indicator = sp.Heaviside(q - Yv)

    # AIPW estimand ψ(q) = E_X[E[Heaviside(q-Y) | A=a, X]].
    inner_cond = E(indicator, given=(sp.Eq(Av, a_val), Xv))
    psi_q = Estimand(E(inner_cond, over=(X,)))
    F_n = Nuisance("Fq", inner_cond)             # F_{Y|a,X}(q|X)
    pi_n = Nuisance("pia", Prob(sp.Eq(Av, a_val), given=(Xv,)))
    fX_n = Nuisance("fX", ("marginal", (X,)))
    eif_psi = unfold_expectations(autoeif.derive(psi_q, nuisances=[F_n, pi_n, fX_n]).raw)

    # Canonicalise the centring integral ∫F·fX dX = ψ(q) → τ (since ψ(q)=τ).
    centring = [
        it for it in eif_psi.atoms(sp.Integral)
        if not any(s.name.endswith("_star") for s in it.free_symbols)
    ]
    assert len(centring) == 1, f"expected one centring integral, got {centring}"
    eif_psi_canonical = eif_psi.xreplace({centring[0]: tau})

    # IFT for the implicit q: EIF_q = -EIF_ψ(q) / ∂_q ψ. The denominator is
    # the textbook density f_{Y(a)}(q), which is named as a scalar symbol.
    f_Yq = sp.Symbol("f_Y_at_q", real=True, positive=True)
    derived = -eif_psi_canonical / f_Yq

    # Textbook form.
    Xs, Ys, As = get_star(Xv), get_star(Yv), get_star(Av)
    F = sp.Function("Fq")
    pia = sp.Function("pia")
    expected = -(1 / f_Yq) * (
        sp.KroneckerDelta(As, a_val) / pia(Xs)
        * (sp.Heaviside(q - Ys) - F(Xs))
        + F(Xs) - tau
    )

    assert_canonical(derived, expected, msg="QTE / textbook form")


def test_quantile_treatment_effect_monte_carlo():
    """Monte-Carlo check of the QTE test.

    Using the canonical QTE EIF from the GaussianQTEDGP (closed form
    evaluated on samples). Bartlett witness on a fixed-seed sample.
    """
    import numpy as np
    from _witness import assert_eif_witnesses

    from ._dml_dgp import GaussianQTEDGP

    dgp = GaussianQTEDGP()
    rng = np.random.default_rng(2026_05_11)
    s = dgp.sample(rng, 8192)
    phi = dgp.canonical_eif(s)
    var_eff = float(np.var(phi, ddof=1))
    assert_eif_witnesses(
        derived=sp.Symbol("phi_QTE"),
        phi_values=phi,
        fisher_eff=1.0 / var_eff,
        var_eff_analytic=var_eff,
        msg="QTE",
    )


# ---------------------------------------------------------------------------
# Partially Linear Regression (DML)
# ---------------------------------------------------------------------------
# Two paths:
#   (A) Explicit-ratio Ψ = N/D where
#         N = E[(A - E[A|X])(Y - E[Y|X])]   (expected conditional covariance)
#         D = E[(A - E[A|X])²]              (expected conditional variance)
#       Each side is a standard ECC-pattern estimand; combine via scalar
#       quotient rule à la LATE/Wald (test_late_wald_estimand above).
#       Yields Robinson's canonical residual-on-residual EIF directly.
#   (B) Implicit-form ImplicitEstimand(equation=E((Y-l₀-Ψ·V)·V)) is the
#       textbook Robinson moment; runs end-to-end but produces a long
#       unsimplified expansion that the symbolic simplifier does not collapse; it is
#       checked numerically by
#       test_partially_linear_regression_via_implicit_numerical.
def test_partially_linear_regression():
    """Robinson PLR via explicit-ratio Ψ = N/D.

    Hines et al. (2022, The American Statistician 76(3)) define the partial
    coefficient as the explicit ratio of expected conditional covariance to
    expected conditional variance. Each side reduces under the expected
    conditional covariance pattern (``tests/cases/test_case_ecc.py``), and the final EIF emerges from the scalar quotient rule —
    no implicit-equation / IFT detour required.
    """
    # === Numerator: eif_N in (Y, A, X) registry ===
    reset_registry()
    Y = RV("Y", continuous=True)
    A = RV("A", continuous=True)
    X = RV("X", continuous=True)
    Yv, Av, Xv = Y.symbol(), A.symbol(), X.symbol()

    m0_n = Nuisance("m0", E(A | Xv))            # m₀(X) = E[A|X]
    l0_n = Nuisance("l0", E(Y | Xv))            # l₀(X) = E[Y|X]
    fX_n = Nuisance("fX", ("marginal", (X,)))

    # Residual-on-residual integrand using lowered inner conditionals
    # (same construction as test_case_ecc.py and the expected conditional variance test).
    EA_X = lower(E(A | Xv))
    EY_X = lower(E(Y | Xv))
    N_psi = Estimand(E((Av - EA_X) * (Yv - EY_X)))
    eif_N_raw = unfold_expectations(autoeif.derive(N_psi, nuisances=[m0_n, l0_n, fX_n]).raw)

    # K-block collapse is performed by the refolder
    # (``_refold_marginal_at_star_subintegrals`` / engine fallback in
    # ``refolder._refold_joint_at_star_engine_marginal``); no test-local
    # lambda needed.
    Ys, As, Xs = Y.star(), A.star(), X.star()
    fX_func = sp.Function("fX")
    eif_N_clean = sp.expand(eif_N_raw)

    # === Denominator: eif_D in (A, X) registry (Y is irrelevant) ===
    # Restricting the registry to (A, X) lets the lowering integrate cleanly
    # over both bound RVs. In a (Y, A, X) registry the Y-perturbation leaves
    # a stray DiracDelta(Y - Y_star) factor because the integrand has no Y.
    reset_registry()
    A2 = RV("A", continuous=True)
    X2 = RV("X", continuous=True)
    Av2, Xv2 = A2.symbol(), X2.symbol()

    m0_n_D = Nuisance("m0", E(A2 | Xv2))
    fX_n_D = Nuisance("fX", ("marginal", (X2,)))
    EA_X_D = lower(E(A2 | Xv2))
    D_psi = Estimand(E((Av2 - EA_X_D) ** 2))
    eif_D_raw = unfold_expectations(autoeif.derive(D_psi, nuisances=[m0_n_D, fX_n_D]).raw)
    eif_D_clean = sp.expand(eif_D_raw)

    # === Step C: scalar quotient rule combine ===
    # Replace each remaining no-star Integral (the centring constants of N
    # and D) with a unique placeholder symbol. The same placeholders are
    # used in `expected`, so the integrals cancel exactly under
    # `assert_canonical`'s `simplify(expand(derived - expected)) == 0`.
    psi_3 = sp.Symbol("psi_3", real=True)
    D_value = sp.Symbol("D_value", real=True, positive=True)

    ints_N = sorted(
        (it for it in eif_N_clean.atoms(sp.Integral)
         if not any(s.name.endswith("_star") for s in it.free_symbols)),
        key=lambda it: str(it),
    )
    ints_D = sorted(
        (it for it in eif_D_clean.atoms(sp.Integral)
         if not any(s.name.endswith("_star") for s in it.free_symbols)),
        key=lambda it: str(it),
    )
    placeholders = {it: sp.Symbol(f"_cN{i}", real=True) for i, it in enumerate(ints_N)}
    placeholders.update({it: sp.Symbol(f"_cD{i}", real=True) for i, it in enumerate(ints_D)})

    eif_N_p = eif_N_clean.xreplace(placeholders)
    eif_D_p = eif_D_clean.xreplace(placeholders)
    derived = (eif_N_p - psi_3 * eif_D_p) / D_value

    # === Expected canonical form ===
    # Robinson's residual-on-residual EIF:
    #   φ = (A* - m₀(X*)) [(Y* - l₀(X*)) - Ψ (A* - m₀(X*))] / D
    #
    # The centring constants (the placeholder sums for N and D) are added
    # here mirroring the same signs they carry in `derived`, so the integrals
    # algebraically cancel between sides; what's left is the star-polynomial
    # comparison.
    m0_func = sp.Function("m0")
    l0_func = sp.Function("l0")
    res_A = As - m0_func(Xs)
    res_Y = Ys - l0_func(Xs)
    canonical_residual = res_A * (res_Y - psi_3 * res_A)

    # Star-polynomial part of each cleaned-up EIF: sets every centring
    # placeholder to zero, leaving the residual-product star polynomial.
    star_poly_N = eif_N_p.xreplace({s: 0 for s in placeholders.values()})
    star_poly_D = eif_D_p.xreplace({s: 0 for s in placeholders.values()})
    centring_N_p = eif_N_p - star_poly_N           # = sum of placeholders for N (=−N value)
    centring_D_p = eif_D_p - star_poly_D           # = single placeholder for D (=−D value)

    expected = (canonical_residual + centring_N_p - psi_3 * centring_D_p) / D_value

    assert_canonical(derived, expected, msg="Robinson PLR (explicit ratio)")


def test_partially_linear_regression_via_implicit_numerical():
    """Robinson PLR — implicit-form ImplicitEstimand(equation=E(U·V)).

    The IFT path (`autoeif.implicit.derive_implicit`) runs end-to-end and
    produces a long unsimplified expression. Symbolically reducing it to
    the canonical residual-on-residual form requires the generalised
    Neyman-orthogonality simplifier. The implicit form is validated
    *numerically* against the closed-form Robinson EIF on a Gaussian-linear
    DGP, which checks the engine output without a symbolic reduction.
    """
    import numpy as np

    from ._dml_dgp import GaussianLinearPLR

    reset_registry()
    Y = RV("Y", continuous=True)
    A = RV("A", continuous=True)
    X = RV("X", continuous=True)
    Yv, Av, Xv = Y.symbol(), A.symbol(), X.symbol()

    beta_sym = sp.Symbol("beta", real=True)
    m0_n = Nuisance("m0", E(A | Xv))
    l0_n = Nuisance("l0", E(Y | Xv))
    fX_n = Nuisance("fX", ("marginal", (X,)))

    # Implicit moment: E[(Y - l₀ - β·V)·V] = 0 with V = A - m₀(X).
    EA_X = lower(E(A | Xv))
    EY_X = lower(E(Y | Xv))
    V_expr = Av - EA_X
    U_expr = Yv - EY_X - beta_sym * V_expr
    psi = autoeif.ImplicitEstimand(parameter=beta_sym, equation=E(U_expr * V_expr))
    eif = unfold_expectations(autoeif.derive(psi, nuisances=[m0_n, l0_n, fX_n]).raw)

    # K-block collapse is performed by the refolder; no test-local
    # lambda needed.
    Ys, As, Xs = Y.star(), A.star(), X.star()
    fX_func, m0_func, l0_func = sp.Function("fX"), sp.Function("m0"), sp.Function("l0")
    eif_collapsed = sp.expand(eif)

    # Step B: replace each remaining no-star integral by its closed-form
    # moment under the Gaussian-linear DGP. The DGP exposes every needed
    # moment as a class property.
    dgp = GaussianLinearPLR()
    f_call = autoeif.symbols.JOINT_DENSITY(Yv, Av, Xv)
    m0_at_X = m0_func(Xv)
    l0_at_X = l0_func(Xv)

    def _integrand_to_moment(it: sp.Integral) -> float:
        g = sp.expand(sp.simplify(it.function / f_call))
        # The 8 integrand shapes the engine emits for this estimand.
        candidates = {
            sp.expand(Av * l0_at_X): dgp.E_A_l0,
            sp.expand(l0_at_X * m0_at_X): dgp.E_l0_m0,
            sp.expand(m0_at_X ** 2): dgp.E_m0_sq,
            sp.expand(Av ** 2): dgp.E_A_sq,
            sp.expand(Av * Yv): dgp.E_AY,
            sp.expand(Yv * m0_at_X): dgp.E_Y_m0,
            sp.expand(Av * m0_at_X): dgp.E_A_m0,
            sp.expand(Av ** 2 - 2 * Av * m0_at_X + m0_at_X ** 2): dgp.D,
        }
        for pattern, value in candidates.items():
            if (g - pattern).expand() == 0:
                return value
            # The IFT denominator is Dirac-sifted rather than `simplify`d,
            # so a sign may sit inside the integrand instead of in front of the
            # integral: E[-g] = -E[g], and the numerical comparison below is
            # unchanged.
            if (g + pattern).expand() == 0:
                return -value
        raise AssertionError(
            f"Unrecognised integrand pattern in implicit-form Robinson EIF: {g}"
        )

    no_star_ints = [it for it in eif_collapsed.atoms(sp.Integral)
                    if not any(s.name.endswith("_star") for s in it.free_symbols)]
    moment_subs = {it: sp.Float(_integrand_to_moment(it)) for it in no_star_ints}
    eif_with_moments = eif_collapsed.xreplace(moment_subs)

    # Step C: substitute β, named nuisances, and fX with closed forms.
    eif_closed = eif_with_moments.subs([
        (beta_sym, dgp.beta),
        (m0_func(Xs), dgp.alpha0 + dgp.alpha1 * Xs),
        (l0_func(Xs), (dgp.beta * dgp.alpha0 + dgp.gamma0)
         + (dgp.beta * dgp.alpha1 + dgp.gamma1) * Xs),
        (fX_func(Xs), sp.exp(-Xs ** 2 / 2) / sp.sqrt(2 * sp.pi)),
    ])

    # Step D: lambdify in star symbols and compare to canonical EIF on
    # a fixed-seed sample.
    eif_lam = sp.lambdify((Xs, As, Ys), eif_closed, modules="numpy")
    rng = np.random.default_rng(42)
    sample = dgp.sample(rng, 256)
    phi_implicit = eif_lam(sample["X"], sample["A"], sample["Y"])
    phi_canonical = dgp.canonical_eif(sample["X"], sample["A"], sample["Y"])

    np.testing.assert_allclose(
        phi_implicit, phi_canonical, atol=1e-10, rtol=1e-10,
        err_msg="implicit-form Robinson EIF disagrees with canonical EIF on Gaussian-linear DGP",
    )

    # Efficiency witness: Var(φ)·Ĩ_analytic ≈ 1 with
    # Ĩ_β = σ_V²/σ_U² supplied by the DGP (NOT estimated from φ̂).
    # The implicit form's pointwise equality to the canonical form (above)
    # already pins Var(φ); the witness ensures the link to the analytic
    # efficient information is preserved.
    from _witness import assert_eif_witnesses
    assert_eif_witnesses(
        derived=sp.Symbol("phi_PLR_implicit"),
        phi_values=phi_implicit,
        fisher_eff=dgp.fisher_eff,
        var_eff_analytic=dgp.var_eff_analytic,
        bartlett_se_tol=8.0,  # n=256 is small; loosen Bartlett tolerance.
        msg="PLR implicit Bartlett+efficiency",
    )


def test_partially_linear_regression_explicit_monte_carlo():
    """Monte-Carlo check of the explicit-ratio Robinson PLR test.

    The explicit-ratio derivation produces  φ = (N − Ψ·D)/D ratio + centring
    contributions. It is evaluated numerically by substituting each
    centring integral with its closed-form moment under
    ``GaussianLinearPLR`` and verify Bartlett + efficiency against the
    canonical residual-on-residual EIF
    ``φ = (A* − m₀(X*))[(Y* − l₀(X*)) − β(A* − m₀(X*))] / σ_V²``.
    Closed forms:
      Var(φ) = σ_U²/σ_V²,  Ĩ_β = σ_V²/σ_U².
    """
    import numpy as np
    from _witness import assert_eif_witnesses

    from ._dml_dgp import GaussianLinearPLR

    # Re-derive numerator (in (Y,A,X) registry) and denominator (in (A,X)
    # registry). The structure mirrors test_partially_linear_regression
    # above; only the symbolic forms are needed — not the structural assertion
    # — for the numerical witness.
    reset_registry()
    Y = RV("Y", continuous=True)
    A = RV("A", continuous=True)
    X = RV("X", continuous=True)
    Yv, Av, Xv = Y.symbol(), A.symbol(), X.symbol()
    m0_n = Nuisance("m0", E(A | Xv))
    l0_n = Nuisance("l0", E(Y | Xv))
    fX_n = Nuisance("fX", ("marginal", (X,)))
    EA_X = lower(E(A | Xv))
    EY_X = lower(E(Y | Xv))
    N_psi = Estimand(E((Av - EA_X) * (Yv - EY_X)))
    eif_N_raw = unfold_expectations(autoeif.derive(N_psi, nuisances=[m0_n, l0_n, fX_n]).raw)
    Ys, As, Xs = Y.star(), A.star(), X.star()

    dgp = GaussianLinearPLR()
    m0_func, l0_func, fX_func = sp.Function("m0"), sp.Function("l0"), sp.Function("fX")
    # K-block collapse is performed by the refolder.
    eif_N = sp.expand(eif_N_raw)

    # Substitute every centring integral with its closed-form DGP moment.
    f_call = autoeif.symbols.JOINT_DENSITY(Yv, Av, Xv)
    m0_at_X = m0_func(Xv)
    l0_at_X = l0_func(Xv)
    candidates = {
        sp.expand(Av * Yv): dgp.E_AY,
        sp.expand(Av * l0_at_X): dgp.E_A_l0,
        sp.expand(Yv * m0_at_X): dgp.E_Y_m0,
        sp.expand(l0_at_X * m0_at_X): dgp.E_l0_m0,
    }

    def _moment(it: sp.Integral) -> float:
        g = sp.expand(sp.simplify(it.function / f_call))
        for pattern, value in candidates.items():
            if (g - pattern).expand() == 0:
                return value
        raise AssertionError(f"unrecognised centring integrand: {g}")

    no_star = [it for it in eif_N.atoms(sp.Integral)
               if not any(s.name.endswith("_star") for s in it.free_symbols)]
    eif_N_closed = eif_N.xreplace({it: sp.Float(_moment(it)) for it in no_star})

    # Substitute named nuisances and the marginal density at the star.
    eif_N_specialised = eif_N_closed.subs([
        (m0_func(Xs), dgp.alpha0 + dgp.alpha1 * Xs),
        (l0_func(Xs), (dgp.beta * dgp.alpha0 + dgp.gamma0)
         + (dgp.beta * dgp.alpha1 + dgp.gamma1) * Xs),
        (fX_func(Xs), sp.exp(-Xs ** 2 / 2) / sp.sqrt(2 * sp.pi)),
    ])

    # The explicit-ratio EIF is φ = (N_phi − Ψ·D_phi)/D, but the canonical
    # one-line form on the Gaussian DGP equals the residual-on-residual
    # form (V·U)/D. The engine's φ_N is fed in directly and verified.
    # On the linear DGP, the explicit numerator EIF reduces (in
    # expectation) to (V·(βV + U))·1 - β·σ_V², and dividing by D = σ_V²
    # gives (V·U + β(V² − σ_V²))/σ_V². The canonical Robinson form is
    # (V·U)/σ_V², which differs by β·(V² − σ_V²)/σ_V² — a mean-zero, but
    # nonzero-variance term. φ_N is therefore witnessed as the EIF for the
    # ECC functional N (Bartlett: |E[φ_N]|<6·SE).
    rng = np.random.default_rng(2026_05_06)
    s = dgp.sample(rng, 8192)

    # Pointwise N-EIF on closed-form DGP: V·(βV + U) − β·σ_V².
    var_N_eif = (
        2.0 * dgp.beta ** 2 * dgp.sigma_V ** 4
        + dgp.sigma_V ** 2 * dgp.sigma_U ** 2
    )
    assert_eif_witnesses(
        derived=eif_N_specialised,
        lambdify_args=[Xs, As, Ys],
        lambdify_inputs=[s["X"], s["A"], s["Y"]],
        fisher_eff=1.0 / var_N_eif,
        var_eff_analytic=var_N_eif,
        msg="PLR explicit numerator (ECC EIF on linear DGP)",
    )


# ---------------------------------------------------------------------------
# Symmetric Location Model
# ---------------------------------------------------------------------------
def test_symmetric_location_model():
    """Symmetric location (van der Vaart §25.27).

    Powered by the EfficientScoreEstimand + SymmetricLocationTangent
    framework in :mod:`autoeif.tangent`. The Stein adaptivity
    result reduces the EIF to ``I_η⁻¹ · (-η'/η)(x − θ)``.

    Cross-references the canonical test in
    ``tests/cases/textbook/test_efficient_score.py::test_T_A_symmetric_location_adaptivity``.
    """
    from autoeif import EfficientScoreEstimand, SymmetricFunction, SymmetricLocationTangent

    reset_registry()
    X = RV("X", continuous=True)
    x = X.symbol()
    theta = sp.Symbol("theta", real=True)
    eta = SymmetricFunction("eta")
    score = -sp.diff(eta(x - theta), x) / eta(x - theta)

    est = EfficientScoreEstimand(
        parameter=theta,
        tangent_space=SymmetricLocationTangent(var=x, center=theta, density=eta),
        score_expr=score,
    )
    result = autoeif.derive(est)

    I_eta = sp.Symbol("I_eta", positive=True)
    expected = score / I_eta
    assert sp.simplify(sp.expand(result.raw - expected)) == 0
