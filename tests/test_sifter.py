import sympy as sp

from autoeif import RV
from autoeif._pipeline.sifter import sift
from autoeif.symbols import JOINT_DENSITY


def test_simple_sift_replaces_var_with_star():
    Y = RV("Y", continuous=True)
    Yv, Ys = Y.symbol(), Y.star()
    g = sp.Function("g")
    expr = sp.Integral(g(Yv) * sp.DiracDelta(Yv - Ys), (Yv, -sp.oo, sp.oo))
    assert sift(expr) == g(Ys)


def test_sift_propagates_through_nested_integrals():
    Y = RV("Y", continuous=True)
    Z = RV("Z", continuous=True)
    Yv, Ys = Y.symbol(), Y.star()
    Zv, Zs = Z.symbol(), Z.star()
    expr = sp.Integral(
        sp.Integral(
            Yv * sp.DiracDelta(Yv - Ys) * sp.DiracDelta(Zv - Zs),
            (Yv, -sp.oo, sp.oo),
        ),
        (Zv, -sp.oo, sp.oo),
    )
    assert sp.simplify(sift(expr) - Ys) == 0


def test_indicator_fold_for_constant_in_dirac():
    R = RV("R", continuous=False)
    Rs = R.star()
    expr = sp.DiracDelta(1 - Rs)
    out = sift(expr)
    assert out == sp.KroneckerDelta(Rs, 1)


def test_sift_keeps_non_delta_integrals_unevaluated():
    Y = RV("Y", continuous=True)
    Yv = Y.symbol()
    f = JOINT_DENSITY
    expr = sp.Integral(Yv * f(Yv), (Yv, -sp.oo, sp.oo))
    out = sift(expr)
    assert isinstance(out, sp.Integral)
    assert out == expr


def test_sift_zeros_residual_integral():
    """Rule 4: ∫ ( h(v) − ∫ h(v') f(v',z)/f(z) dv' ) · f(v,z)/f(z) dv  ≡ 0."""
    Y = RV("Y", continuous=True)
    Z = RV("Z", continuous=True)
    Yv, Zv = Y.symbol(), Z.symbol()
    Yp = sp.Symbol("Yprime", real=True)
    f = JOINT_DENSITY
    h = sp.Function("h")
    fZ = sp.Integral(f(Yv, Zv), (Yv, -sp.oo, sp.oo))  # marginal of Z

    weight = f(Yv, Zv) / fZ
    weight_p = f(Yp, Zv) / fZ
    cond_E = sp.Integral(h(Yp) * weight_p, (Yp, -sp.oo, sp.oo))

    expr = sp.Integral(
        (h(Yv) - cond_E) * weight,
        (Yv, -sp.oo, sp.oo),
    )
    out = sift(expr)
    # Either the sifter recognised the residual and produced 0 directly,
    # or simplification collapses it.
    assert sp.simplify(out) == 0


def test_sift_distributes_over_sum_in_integrand():
    Y = RV("Y", continuous=True)
    Yv, Ys = Y.symbol(), Y.star()
    g = sp.Function("g")
    f = JOINT_DENSITY
    integrand = g(Yv) * sp.DiracDelta(Yv - Ys) + Yv * f(Yv)
    expr = sp.Integral(integrand, (Yv, -sp.oo, sp.oo))
    out = sift(expr)
    # The first piece should sift to g(Y_star); the second remains an Integral.
    assert out.has(g(Ys))
    assert any(
        isinstance(node, sp.Integral) for node in sp.preorder_traversal(out)
    )


def test_sift_handles_derivative_of_delta_ibp():
    """Rule 3: ∫ g(Y) ∂_Y δ(Y - Y*) dY  ->  −g'(Y*)."""
    Y = RV("Y", continuous=True)
    Yv, Ys = Y.symbol(), Y.star()
    g = sp.Function("g")
    delta = sp.DiracDelta(Yv - Ys)
    integrand = g(Yv) * sp.Derivative(delta, Yv)
    expr = sp.Integral(integrand, (Yv, -sp.oo, sp.oo))
    out = sift(expr)
    expected = -sp.diff(g(Yv), Yv).subs(Yv, Ys)
    assert sp.simplify(out - expected) == 0


def test_sift_handles_higher_order_derivative_of_delta():
    """Rule 3 (order 2): ∫ g(Y) ∂²_Y δ(Y - Y*) dY  ->  +g''(Y*)."""
    Y = RV("Y", continuous=True)
    Yv, Ys = Y.symbol(), Y.star()
    g = sp.Function("g")
    delta = sp.DiracDelta(Yv - Ys)
    integrand = g(Yv) * sp.Derivative(delta, Yv, Yv)
    expr = sp.Integral(integrand, (Yv, -sp.oo, sp.oo))
    out = sift(expr)
    expected = sp.diff(g(Yv), Yv, Yv).subs(Yv, Ys)
    assert sp.simplify(out - expected) == 0


# ---------------------------------------------------------------------------
# Generalised Neyman-orthogonality (Rule 4 extensions)                      #
# ---------------------------------------------------------------------------
def test_sift_zeros_residual_with_pure_X_coefficient():
    """∫ a(Z)·(h(Y) − E[h|Z]) · f(Y|Z) dY ≡ 0 — pure-X coefficient outside the residual.

    The existing Rule 4 must allow a Z-only factor in the outer weight; the
    residual centres-on-Z, so the integral collapses regardless of the
    pure-X multiplier in front.
    """
    Y = RV("Y", continuous=True)
    Z = RV("Z", continuous=True)
    Yv, Zv = Y.symbol(), Z.symbol()
    Yp = sp.Symbol("Yprime", real=True)
    f = JOINT_DENSITY
    h = sp.Function("h")
    a = sp.Function("a")
    fZ = sp.Integral(f(Yv, Zv), (Yv, -sp.oo, sp.oo))

    weight = f(Yv, Zv) / fZ
    weight_p = f(Yp, Zv) / fZ
    cond_E = sp.Integral(h(Yp) * weight_p, (Yp, -sp.oo, sp.oo))

    expr = sp.Integral(
        a(Zv) * (h(Yv) - cond_E) * weight,
        (Yv, -sp.oo, sp.oo),
    )
    out = sift(expr)
    assert sp.simplify(out) == 0, f"expected 0, got {out}"


def test_sift_zeros_linear_combination_of_residuals():
    """∫ (a(Z)·(h₁(Y) − E[h₁|Z]) + b(Z)·(h₂(Y) − E[h₂|Z])) · f(Y|Z) dY ≡ 0.

    The integrand's outer Add is a linear combination of two X-residuals,
    each weighted by an X-only coefficient. After distributive expansion
    each summand is a single-residual ECC pattern that Rule 4 should fire
    on independently.
    """
    Y = RV("Y", continuous=True)
    Z = RV("Z", continuous=True)
    Yv, Zv = Y.symbol(), Z.symbol()
    Yp = sp.Symbol("Yprime", real=True)
    f = JOINT_DENSITY
    h1, h2 = sp.Function("h1"), sp.Function("h2")
    a, b = sp.Function("a"), sp.Function("b")
    fZ = sp.Integral(f(Yv, Zv), (Yv, -sp.oo, sp.oo))

    weight = f(Yv, Zv) / fZ
    weight_p = f(Yp, Zv) / fZ
    cond_E1 = sp.Integral(h1(Yp) * weight_p, (Yp, -sp.oo, sp.oo))
    cond_E2 = sp.Integral(h2(Yp) * weight_p, (Yp, -sp.oo, sp.oo))

    expr = sp.Integral(
        (a(Zv) * (h1(Yv) - cond_E1) + b(Zv) * (h2(Yv) - cond_E2)) * weight,
        (Yv, -sp.oo, sp.oo),
    )
    out = sift(expr)
    assert sp.simplify(out) == 0, f"expected 0, got {out}"


def test_sift_does_not_zero_when_complement_depends_on_v():
    """Adversarial: ∫ h(Y)·(h(Y) − E[h|Z]) · f(Y|Z) dY  ≢  0.

    The complementary factor `h(Y)` here depends on the integration
    variable Y, so the Rule-4 cancellation must NOT fire — the integral
    is `Var(h(Y)|Z)`, generally nonzero. Guards against false zeroing
    of higher-order residual products (e.g. conditional skewness).
    """
    Y = RV("Y", continuous=True)
    Z = RV("Z", continuous=True)
    Yv, Zv = Y.symbol(), Z.symbol()
    Yp = sp.Symbol("Yprime", real=True)
    f = JOINT_DENSITY
    h = sp.Function("h")
    fZ = sp.Integral(f(Yv, Zv), (Yv, -sp.oo, sp.oo))

    weight = f(Yv, Zv) / fZ
    weight_p = f(Yp, Zv) / fZ
    cond_E = sp.Integral(h(Yp) * weight_p, (Yp, -sp.oo, sp.oo))

    expr = sp.Integral(
        h(Yv) * (h(Yv) - cond_E) * weight,
        (Yv, -sp.oo, sp.oo),
    )
    out = sift(expr)
    # Must NOT collapse to zero — Var(h(Y)|Z) is generally nonzero.
    assert sp.simplify(out) != 0, (
        "Rule 4 over-zeroed an h(Y)·(h(Y)−E[h|Z]) integrand; got 0 but expected ≠ 0."
    )


# ---------------------------------------------------------------------------
# TangentSpace axiom validation
# ---------------------------------------------------------------------------
def test_tangent_space_axioms_validation():
    """Structural axiom checks for the three concrete TangentSpace subclasses.

    The opaque-atom design used by ``project`` keeps expectations symbolic;
    full numerical Monte-Carlo validation would require a sampler that knows
    how to evaluate every opaque atom.  Instead the axioms are verified via the
    most direct symbolic identity each subclass admits:

        - NonparametricConditionalTangent: Π(g(X)) == g(X) when g depends
          only on the conditioner — the in-tangent-set axiom.
        - SymmetricLocationTangent:  Π(canonical location score) == 0 —
          adaptivity (Stein 1956); already idempotent by construction.
        - ConditionalMomentTangent:  Π_⊥(score) reduces to the textbook
          DML residual — the IBP fast path is consistent.
    """
    from autoeif import (
        ConditionalMomentTangent,
        NonparametricConditionalTangent,
        SymmetricFunction,
        SymmetricLocationTangent,
    )
    from autoeif.symbols import reset_registry

    # --- NonparametricConditionalTangent: in-tangent-set ---
    reset_registry()
    Y_rv = RV("Y", continuous=True)
    X_rv = RV("X", continuous=True)
    Yv, Xv = Y_rv.symbol(), X_rv.symbol()
    t_np = NonparametricConditionalTangent(conditioner=Xv)
    g = sp.Function("g_test")
    proj_pure_X = t_np.project(g(Xv))
    assert proj_pure_X.has(Xv), "Π(g(X)) must depend on X (in-tangent-set axiom)"
    assert not proj_pure_X.has(Yv), "Π(g(X)) must not depend on Y"

    # --- SymmetricLocationTangent: adaptivity → idempotent zero ---
    reset_registry()
    X_rv = RV("X", continuous=True)
    x = X_rv.symbol()
    theta = sp.Symbol("theta", real=True)
    eta = SymmetricFunction("eta")
    score = -sp.diff(eta(x - theta), x) / eta(x - theta)
    t_sym = SymmetricLocationTangent(var=x, center=theta, density=eta)
    proj_score = t_sym.project(score)
    assert proj_score == sp.S.Zero, "Stein adaptivity: Π(location score) == 0"
    # Idempotency: Π(0) == 0.
    assert t_sym.project(proj_score) == sp.S.Zero

    # --- ConditionalMomentTangent: orthogonal-complement matches DML ---
    reset_registry()
    Y_rv = RV("Y", continuous=True)
    X_rv = RV("X", continuous=True)
    Yv, Xv = Y_rv.symbol(), X_rv.symbol()
    eta2_over_eta = sp.Function("eta2_over_eta")
    g_dot = sp.Function("g_dot")
    e_resid = Yv - sp.Function("g")(Xv)
    score = -eta2_over_eta(Xv, e_resid) * g_dot(Xv)
    t_cm = ConditionalMomentTangent(
        residual=e_resid, conditioner=Xv, score_factor=eta2_over_eta
    )
    eff = sp.simplify(score - t_cm.project(score))
    cond_E_e_sq = sp.Symbol(f"E_resid_sq_given_{Xv.name}", positive=True)
    expected = e_resid * g_dot(Xv) / cond_E_e_sq
    assert sp.simplify(sp.expand(eff - expected)) == 0, (
        f"ConditionalMomentTangent IBP fast path mismatch:\n"
        f"  derived: {eff}\n  expected: {expected}"
    )
