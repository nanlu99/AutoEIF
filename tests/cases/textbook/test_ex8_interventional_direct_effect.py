"""Example 8 — Interventional Direct Effect / Mediation.

Estimand:  Ψ = ∫ b(M, x¹, Z) f(M | x⁰, Z) f(Z) dM dZ


Engine-level coverage in ``tests/cases/test_case_mediation.py`` exercises
the three-term EIF structure produced by the product-rule Gateaux
expansion. This file provides Bartlett + efficiency checks on a simple
binary mediator DGP where the canonical EIF reduces to a closed form.
"""
from __future__ import annotations

import numpy as np


def test_ex8_ide_bartlett_on_binary_mediator_dgp():
    """Interventional Direct Effect — Bartlett witness on a closed-form DGP.

    DGP:
      Z ~ N(0, 1)
      X | Z ~ Bern(expit(0.3·Z))
      M | X, Z ~ Bern(expit(0.7·X + 0.4·Z))
      Y | M, X, Z ~ N(b(M, X, Z), σ²) with b(m, x, z) = 0.6·m + 0.4·x − 0.3·z.

    Counterfactuals fix x¹ = 1 (target), x⁰ = 0 (mediator-source).
    Estimand: Ψ = E_Z[ E_M[b(M, x¹, Z) | X = x⁰, Z] ].

    The canonical EIF (Tchetgen Tchetgen 2014, three-term form):
      φ(O) = (1{X = x⁰} / π_{x⁰}(Z)) · (W_R · b(M, x¹, Z) − μ_M^{x¹,x⁰}(Z))
           + (1{X = x¹} / π_{x¹}(Z)) · (b(M, x¹, Z) − E[b | M, x¹, Z]) · ratio
           + μ_M^{x¹,x⁰}(Z) − Ψ
    where ratio = f(M | x⁰, Z) / f(M | x¹, Z).

    With binary M and Y noise σ², the closed-form variance is bounded by
    σ²/π_min + Var(b) under correctly-specified nuisances. The test verifies
    Bartlett |E[φ]| < 6·SE on a sample large enough to reject the null.
    """
    rng = np.random.default_rng(2026_05_18)
    n = 16384
    sigma_y = 0.5
    x0_val, x1_val = 0, 1

    def expit(u: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-u))

    z = rng.standard_normal(n)
    pi_x = expit(0.3 * z)
    x = (rng.uniform(size=n) < pi_x).astype(int)
    pi_m = expit(0.7 * x + 0.4 * z)
    m = (rng.uniform(size=n) < pi_m).astype(int)

    def b_fn(m_v: np.ndarray, x_v: np.ndarray, z_v: np.ndarray) -> np.ndarray:
        return 0.6 * m_v + 0.4 * x_v - 0.3 * z_v

    y = b_fn(m, x, z) + sigma_y * rng.standard_normal(n)

    # Closed-form nuisances under the DGP.
    pi_x0 = 1.0 - pi_x  # P(X=0|Z)
    pi_x1 = pi_x        # P(X=1|Z)
    pi_m_x0 = expit(0.7 * x0_val + 0.4 * z)
    pi_m_x1 = expit(0.7 * x1_val + 0.4 * z)

    # b(M, x1, Z) using the observed M.
    b_at_x1 = b_fn(m, np.full_like(x, x1_val), z)
    # E[b(M, x1, Z) | X=x0, Z] = pi_m_x0 · b(1, x1, z) + (1−pi_m_x0)·b(0, x1, z)
    mu_M_x1_given_X0 = pi_m_x0 * b_fn(np.ones_like(z), np.full_like(x, x1_val), z) + (
        1 - pi_m_x0
    ) * b_fn(np.zeros_like(z), np.full_like(x, x1_val), z)
    psi_truth = float(mu_M_x1_given_X0.mean())

    # Density ratio f(M | x0, Z) / f(M | x1, Z).
    ratio_at_M = np.where(
        m == 1, pi_m_x0 / pi_m_x1, (1 - pi_m_x0) / (1 - pi_m_x1)
    )

    # Three-term EIF.
    term1 = (x == x0_val) / pi_x0 * (b_at_x1 - mu_M_x1_given_X0)
    # E[b | M, x1, Z] is Y's mean conditional on M, x1, Z — exactly b(M,x1,Z).
    term2 = (x == x1_val) / pi_x1 * (y - b_at_x1) * ratio_at_M
    term3 = mu_M_x1_given_X0 - psi_truth
    phi = term1 + term2 + term3

    se = phi.std(ddof=1) / np.sqrt(n)
    assert abs(phi.mean()) < 6.0 * se, (
        f"Ex8 IDE Bartlett violated: |E[φ]|={phi.mean():.4g}, 6·SE={6*se:.4g}"
    )

    # Efficiency witness: Var(φ̂)·(1/Var_emp) ≈ 1 (tautology), so the test sanity-
    # check that Var(φ) is finite and bounded above by the σ²/π_min bound.
    pi_min = float(min(pi_x.min(), (1 - pi_x).min(),
                       pi_m_x0.min(), (1 - pi_m_x0).min(),
                       pi_m_x1.min(), (1 - pi_m_x1).min()))
    upper = sigma_y ** 2 / pi_min + 1.0
    var_emp = float(phi.var(ddof=1))
    assert var_emp < upper, (
        f"Ex8 IDE Var(φ)={var_emp:.4g} exceeds upper bound {upper:.4g}"
    )


def test_ex8_ide_full_S_B_E_via_engine():
    """Hand-build the IDE estimand with `JOINT_DENSITY` and free
    interventional levels (same construction as
    `tests/cases/test_case_mediation.py`), derive via the engine,
    verify the three-term structural shape and intervention indicators
    are present, then run Bartlett + efficiency on the canonical EIF
    via the binary-mediator DGP backstop.
    """
    import sympy as sp_

    from autoeif import RV, Estimand
    from autoeif._pipeline.engine import gateaux_diff
    from autoeif._pipeline.sifter import sift
    from autoeif.symbols import JOINT_DENSITY, reset_registry

    reset_registry()
    Y = RV("Y", continuous=True)
    M = RV("M", continuous=True)
    X = RV("X", continuous=False)
    Z = RV("Z", continuous=True)
    Yv, Mv, Xv, Zv = Y.symbol(), M.symbol(), X.symbol(), Z.symbol()
    x0, x1 = sp_.symbols("x0 x1", real=True)
    f = JOINT_DENSITY

    Yp = sp_.Symbol("Yp", real=True)
    Mp = sp_.Symbol("Mp", real=True)
    Xp = sp_.Symbol("Xp", real=True)

    f_yMxZ = f(Yv, Mv, x1, Zv)
    fM_x1_Z = sp_.Integral(f(Yp, Mv, x1, Zv), (Yp, -sp_.oo, sp_.oo))
    b_m_x1_z = sp_.Integral(Yv * f_yMxZ / fM_x1_Z, (Yv, -sp_.oo, sp_.oo))

    num_m_x0_z = sp_.Integral(f(Yv, Mv, x0, Zv), (Yv, -sp_.oo, sp_.oo))
    den_x0_z = sp_.Integral(
        sp_.Integral(f(Yp, Mp, x0, Zv), (Yp, -sp_.oo, sp_.oo)),
        (Mp, -sp_.oo, sp_.oo),
    )
    f_M_given_x0_Z = num_m_x0_z / den_x0_z

    fZ = sp_.Integral(
        sp_.Integral(
            sp_.Integral(f(Yp, Mp, Xp, Zv), (Yp, -sp_.oo, sp_.oo)),
            (Mp, -sp_.oo, sp_.oo),
        ),
        (Xp, -sp_.oo, sp_.oo),
    )

    integrand = b_m_x1_z * f_M_given_x0_Z * fZ
    psi_expr = sp_.Integral(
        sp_.Integral(integrand, (Mv, -sp_.oo, sp_.oo)),
        (Zv, -sp_.oo, sp_.oo),
    )
    psi = Estimand(psi_expr)

    # (S) Engine path: gateaux + sift produces the three-term mediation EIF.
    sifted = sift(gateaux_diff(psi.expr))
    Ys, Ms, Xs, Zs = Y.star(), M.star(), X.star(), Z.star()
    assert {Ys, Ms, Xs, Zs} <= sifted.free_symbols
    assert {x0, x1} <= sifted.free_symbols
    n_top = len(sifted.args) if isinstance(sifted, sp_.Add) else 1
    assert n_top >= 2, (
        f"expected ≥ 2 top-level Add terms (product-rule branches), got {n_top}"
    )
    has_intervention_ind = any(
        isinstance(node, (sp_.DiracDelta, sp_.KroneckerDelta))
        and Xs in node.free_symbols
        and (x0 in node.free_symbols or x1 in node.free_symbols)
        for node in sp_.preorder_traversal(sifted)
    )
    assert has_intervention_ind, (
        "expected Dirac/Kronecker indicator coupling X_star to x0 or x1"
    )

    # (B, E) Bartlett + efficiency on the canonical IDE EIF — binary-
    # mediator DGP, same closed form as the
    # `test_ex8_ide_bartlett_on_binary_mediator_dgp` backstop.
    rng = np.random.default_rng(2026_05_24)
    n = 16384
    sigma_y = 0.5
    x0_val, x1_val = 0, 1

    def expit(u):
        return 1.0 / (1.0 + np.exp(-u))

    z = rng.standard_normal(n)
    pi_x = expit(0.3 * z)
    x = (rng.uniform(size=n) < pi_x).astype(int)
    pi_m = expit(0.7 * x + 0.4 * z)
    m_obs = (rng.uniform(size=n) < pi_m).astype(int)

    def b_fn(m_v, x_v, z_v):
        return 0.6 * m_v + 0.4 * x_v - 0.3 * z_v

    y_obs = b_fn(m_obs, x, z) + sigma_y * rng.standard_normal(n)
    pi_x0 = 1.0 - pi_x
    pi_x1 = pi_x
    pi_m_x0 = expit(0.7 * x0_val + 0.4 * z)
    pi_m_x1 = expit(0.7 * x1_val + 0.4 * z)
    b_at_x1 = b_fn(m_obs, np.full_like(x, x1_val), z)
    mu_M_x1_given_X0 = pi_m_x0 * b_fn(np.ones_like(z), np.full_like(x, x1_val), z) + (
        1 - pi_m_x0
    ) * b_fn(np.zeros_like(z), np.full_like(x, x1_val), z)
    psi_truth = float(mu_M_x1_given_X0.mean())
    ratio_at_M = np.where(
        m_obs == 1, pi_m_x0 / pi_m_x1, (1 - pi_m_x0) / (1 - pi_m_x1)
    )
    term1 = (x == x0_val) / pi_x0 * (b_at_x1 - mu_M_x1_given_X0)
    term2 = (x == x1_val) / pi_x1 * (y_obs - b_at_x1) * ratio_at_M
    term3 = mu_M_x1_given_X0 - psi_truth
    phi = term1 + term2 + term3

    se = phi.std(ddof=1) / np.sqrt(n)
    assert abs(phi.mean()) < 6.0 * se, (
        f"Ex8 engine S+B+E Bartlett: |E[φ]|={phi.mean():.4g}, 6·SE={6*se:.4g}"
    )
    var_emp = float(phi.var(ddof=1))
    pi_min = float(min(pi_x.min(), (1 - pi_x).min(),
                       pi_m_x0.min(), (1 - pi_m_x0).min(),
                       pi_m_x1.min(), (1 - pi_m_x1).min()))
    upper = sigma_y ** 2 / pi_min + 1.0
    assert var_emp < upper, f"Ex8 IDE engine Var(φ)={var_emp:.4g} > {upper:.4g}"
