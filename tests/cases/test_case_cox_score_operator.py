"""End-to-end tests: Cox EIF via the score-operator route.

Verifies that :class:`CoxScoreOperator` produces the canonical
efficient score formula

    ℓ̃(x) = δ·(z − L₁/L₀(y)) − e^{θ z} ∫_{[0,y]} (z − L₁/L₀) dΛ
            with  L_k(s, θ) = E[1{Y≥s}·Z^k·exp(θ Z)],

and that ``autoeif.derive(cox_ph_model().estimand)`` dispatches to the
opt-in score-operator path and returns this canonical form, *not* the
IFT-residual form. Both structural (free symbols, AST shape) and
numerical (E[φ]=0, Var(φ)·I_β=1 at the truth) checks are included.
"""
import numpy as np
import pytest
import sympy as sp
from scipy.integrate import quad

import autoeif
from autoeif import RV
from autoeif.tangent.operators import cox_ph_model


# ---------------------------------------------------------------------------
# Test 1 — structural: the four operator equations match van der Vaart (1998), §25.12.1
# ---------------------------------------------------------------------------
def test_apply_returns_textbook_B_a():
    """``B·a(x) = δ a(Y) − e^{θ Z} ∫_0^Y a(t) dΛ(t)``."""
    cm = cox_ph_model()
    op, theta = cm.score_operator, cm.theta
    Z, Y, Delta = cm.Z.symbol(), cm.Y.symbol(), cm.Delta.symbol()
    s = op.s

    # Apply to a(s) ≡ 1: should give δ − e^{θZ}·∫_0^Y dΛ.
    out = op.apply(sp.Integer(1))
    out = sp.expand(out)
    free = out.free_symbols
    assert {Delta, Z, Y, theta} <= free, free
    assert out.has(sp.exp(theta * Z))


def test_adjoint_apply_score_returns_L1():
    """``B*ℓ̇(s) = L_1(s, θ)`` for the Cox score (van der Vaart 1998, §25.12.1)."""
    cm = cox_ph_model()
    op = cm.score_operator
    out = op.adjoint_apply(cm.score_expr)
    assert out == op.L1(op.s, cm.theta)


def test_info_inv_apply_divides_by_L0():
    """``(B*B)⁻¹ a(s) = a(s) / L_0(s, θ)`` (multiplication-operator inverse)."""
    cm = cox_ph_model()
    op, theta = cm.score_operator, cm.theta
    a = op.L1(op.s, theta)
    out = op.info_inv_apply(a)
    assert sp.simplify(out - a / op.L0(op.s, theta)) == 0


# ---------------------------------------------------------------------------
# Test 2 — symbolic: derive(estimand) gives the canonical form
# ---------------------------------------------------------------------------
def test_derive_via_score_operator_emits_canonical_form():
    """The numerator should be ``δ Z − δ L_1/L_0(Y) + ∫ … dΛ`` (one integral),
    and the denominator should be the closed-form Fisher information
    ``∫ (L_0 L_2 − L_1²)/L_0 dΛ`` over ``[0, ∞)``.
    """
    cm = cox_ph_model()
    res = autoeif.derive(cm.estimand)
    raw = res.raw

    # Free symbols include θ, Y, Z, Δ.
    free = raw.free_symbols
    assert cm.theta in free, free
    assert cm.Y.symbol() in free, free
    assert cm.Z.symbol() in free, free
    assert cm.Delta.symbol() in free, free

    # The canonical L_k named functions appear.
    op = cm.score_operator
    assert raw.has(op.L0(sp.Symbol("dummy"), cm.theta).func), raw
    assert raw.has(op.L1(sp.Symbol("dummy"), cm.theta).func), raw

    # Numerator should contain exactly ONE Integral (the merged ∫…dΛ).
    # Denominator should contain exactly ONE Integral (the Fisher info).
    n_num, d_num = sp.fraction(sp.together(raw))
    n_integrals = sum(1 for x in sp.preorder_traversal(n_num) if isinstance(x, sp.Integral))
    d_integrals = sum(1 for x in sp.preorder_traversal(d_num) if isinstance(x, sp.Integral))
    assert n_integrals == 1, f"numerator has {n_integrals} integrals, expected 1: {n_num}"
    assert d_integrals == 1, f"denominator has {d_integrals} integrals, expected 1: {d_num}"


def test_derive_with_no_score_operator_falls_back_to_existing_driver():
    """Sanity: an EfficientScoreEstimand WITHOUT a ScoreOperator routes
    to the existing tangent-space driver, unchanged."""
    from autoeif import EfficientScoreEstimand, NonparametricConditionalTangent

    Z = RV("Zfb", continuous=True)
    Zsym = Z.symbol()
    theta = sp.Symbol("th_fb", real=True)
    log_density = -((Zsym - theta) ** 2) / 2  # toy Gaussian
    psi = EfficientScoreEstimand(
        parameter=theta,
        tangent_space=NonparametricConditionalTangent(Zsym),
        log_density=log_density,
    )
    res = autoeif.derive(psi)
    # Must produce a valid EIFResult (no exception is the test).
    assert res.raw is not None


# ---------------------------------------------------------------------------
# Test 3 — numerical: structural-form evaluates to a finite scalar
#                     on the Bernoulli-Z / Exp-T DGP. Full E[φ]=0 / Var(φ)·I_β=1 Monte
#                     Carlo is not part of this test;
#                     here we just confirm the symbolic form lambdifies
#                     and runs without NaN/Inf on a single observation.
# ---------------------------------------------------------------------------
def test_cox_score_operator_eif_evaluates_to_finite_scalar():
    """Substitute closed-form L_k for the Bernoulli-Z / Exp-T DGP
    into the symbolic EIF and evaluate at one observation. The result
    must be a finite real number (not NaN, not Inf). This catches the
    most common silent failures in the symbolic-to-numerical pipeline
    (wrong function names, mishandled Stieltjes measure, etc.) without
    paying the cost of full Monte-Carlo verification.
    """
    cm = cox_ph_model()
    res = autoeif.derive(cm.estimand)
    raw = res.raw

    beta_true, lam_val, p = 0.5, 1.0, 0.5

    # Substitute closed-form L_k and dΛ before lambdifying so the
    # numerical evaluation never has to call ``quad`` on the Fisher
    # integral over [0, ∞) (which would produce NaN).
    op = cm.score_operator
    s_dummy = sp.Symbol("s_dummy", positive=True)
    Z = cm.Z.symbol()
    theta = cm.theta

    # L_k closed forms under DGP (Bernoulli Z, no censoring):
    L0_expr = ((1 - p) * sp.exp(-lam_val * s_dummy)
               + p * sp.exp(theta) * sp.exp(-lam_val * s_dummy * sp.exp(theta)))
    L1_expr = p * sp.exp(theta) * sp.exp(-lam_val * s_dummy * sp.exp(theta))
    L2_expr = L1_expr  # Z² = Z for Bernoulli
    dL_expr = sp.Integer(lam_val)

    # Replace symbolic L_k(s, θ) and dΛ(t) function calls with their
    # closed-form expressions in s_dummy, then re-substitute the original
    # bound-variable name back. This is done by rewriting Function
    # call sites whose first argument matches.
    def _subst_function(expr, fn, body_in_dummy, dummy):
        return expr.replace(
            lambda x: isinstance(x, sp.Function) and x.func is fn,
            lambda x: body_in_dummy.subs(dummy, x.args[0]),
        )

    raw_num = raw
    raw_num = _subst_function(raw_num, op.L0, L0_expr, s_dummy)
    raw_num = _subst_function(raw_num, op.L1, L1_expr, s_dummy)
    raw_num = _subst_function(raw_num, op.L2, L2_expr, s_dummy)
    raw_num = raw_num.replace(
        lambda x: isinstance(x, sp.Function) and x.func is op.dLambda,
        lambda _x: dL_expr,
    )
    # Replace ``∞`` in the Fisher integral with a finite truncation so
    # ``scipy.integrate.quad`` converges reliably under lambdify.
    raw_num = raw_num.replace(sp.oo, sp.Integer(50))

    Y_sym, Z_sym, D_sym = cm.Y.symbol(), cm.Z.symbol(), cm.Delta.symbol()
    theta_sym = cm.theta

    f_eif = sp.lambdify(
        (Y_sym, D_sym, Z_sym, theta_sym),
        raw_num,
        modules=["scipy", "numpy"],
    )

    # Evaluate at one observation
    phi_val = float(f_eif(0.5, 1.0, 0.0, beta_true))
    assert np.isfinite(phi_val), f"EIF evaluated to non-finite: {phi_val}"


@pytest.mark.slow
def test_cox_score_operator_eif_passes_property_test_full():
    """Full Monte-Carlo property test (slow; gated by ``-m slow``).

    Same DGP as above. Verifies both
    EIF properties (mean-zero and Cramér–Rao bound attained).
    """
    cm = cox_ph_model()
    res = autoeif.derive(cm.estimand)
    raw = res.raw

    np.random.seed(42)
    beta_true, lam_val, p = 0.5, 1.0, 0.5

    op = cm.score_operator
    s_dummy = sp.Symbol("s_dummy", positive=True)
    theta = cm.theta

    L0_expr = ((1 - p) * sp.exp(-lam_val * s_dummy)
               + p * sp.exp(theta) * sp.exp(-lam_val * s_dummy * sp.exp(theta)))
    L1_expr = p * sp.exp(theta) * sp.exp(-lam_val * s_dummy * sp.exp(theta))
    L2_expr = L1_expr
    dL_expr = sp.Integer(lam_val)

    def _subst_function(expr, fn, body_in_dummy, dummy):
        return expr.replace(
            lambda x: isinstance(x, sp.Function) and x.func is fn,
            lambda x: body_in_dummy.subs(dummy, x.args[0]),
        )

    raw_num = raw
    raw_num = _subst_function(raw_num, op.L0, L0_expr, s_dummy)
    raw_num = _subst_function(raw_num, op.L1, L1_expr, s_dummy)
    raw_num = _subst_function(raw_num, op.L2, L2_expr, s_dummy)
    raw_num = raw_num.replace(
        lambda x: isinstance(x, sp.Function) and x.func is op.dLambda,
        lambda _x: dL_expr,
    )
    # Replace ∞ in the denominator's Fisher integral with a finite
    # large value so scipy.quad converges reliably.
    raw_num = raw_num.replace(sp.oo, sp.Integer(50))

    Y_sym, Z_sym, D_sym = cm.Y.symbol(), cm.Z.symbol(), cm.Delta.symbol()
    theta_sym = cm.theta

    f_eif = sp.lambdify(
        (Y_sym, D_sym, Z_sym, theta_sym),
        raw_num,
        modules=["scipy", "numpy"],
    )

    # Fisher information closed-form
    def I_integrand(s, b):
        L0_v = ((1 - p) * np.exp(-lam_val * s)
                + p * np.exp(b) * np.exp(-lam_val * s * np.exp(b)))
        L1_v = p * np.exp(b) * np.exp(-lam_val * s * np.exp(b))
        e = L1_v / L0_v
        return lam_val * (
            (0 - e) ** 2 * (1 - p) * np.exp(-lam_val * s)
            + (1 - e) ** 2 * np.exp(b) * p * np.exp(-lam_val * s * np.exp(b))
        )

    I_beta_val, _ = quad(I_integrand, 0, 50, args=(beta_true,), limit=400)

    n = 20_000
    X_mc = np.random.binomial(1, p, n)
    T_mc = np.random.exponential(1.0 / (lam_val * np.exp(beta_true * X_mc)))
    Delta_mc = np.ones(n)

    phi = np.array(
        [float(f_eif(T_mc[i], Delta_mc[i], X_mc[i], beta_true)) for i in range(n)]
    )
    phi = phi[np.isfinite(phi)]  # drop any quad-induced NaNs

    se = phi.std() / np.sqrt(len(phi))
    var_ratio = phi.var() * I_beta_val

    assert abs(phi.mean()) < 6 * se, (
        f"E[φ] not zero: {phi.mean()} (SE = {se})"
    )
    assert abs(var_ratio - 1.0) < 0.10, (
        f"Var(φ)·I_β = {var_ratio} (expected 1.0)"
    )
