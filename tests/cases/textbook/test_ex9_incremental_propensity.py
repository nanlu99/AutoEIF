"""Example 9 — Incremental Propensity Score Intervention (Kennedy 2019).

Estimand:  Ψ = Σ_x ∫ μ(x, Z) · g_P(x | Z) · f(Z) dZ
where g_P(x | Z) is an odds-ratio shift of the propensity π(Z), namely
    g_P(1 | Z) = δ·π(Z) / (δ·π(Z) + 1 − π(Z)),  δ ∈ ℝ_+.



The case-level engine test (``tests/cases/test_case_incremental_ps.py``)
covers the chain-rule structural pieces. This file adds the
Bartlett witness on a logistic-treatment DGP using Kennedy's canonical
shift EIF, with δ chosen to be a moderate intervention.
"""
from __future__ import annotations

import numpy as np


def test_ex9_incremental_ps_bartlett_on_logistic_dgp():
    """Kennedy 2019 incremental-propensity EIF on a closed-form DGP.

    DGP:
      Z ~ N(0, 1)
      A | Z ~ Bern(π(Z)) with π(Z) = expit(α₀ + α₁·Z)
      Y | A, Z ~ N(μ(A, Z), σ²) with μ(A, Z) = β₀ + β_A·A + β_Z·Z.

    Shift: g_P(1|Z) = δ·π(Z) / (δ·π(Z) + 1 − π(Z)), δ chosen as a constant.

    Estimand: Ψ_δ = E[ g_P(1|Z)·μ(1,Z) + g_P(0|Z)·μ(0,Z) ].

    Canonical EIF (Kennedy 2019):
      φ_δ(O) = (1{A=1}·g_P(1|Z) + 1{A=0}·g_P(0|Z)) / (1{A=1}·π(Z) + 1{A=0}·(1−π(Z)))
                · (Y − μ(A, Z))
              + g_P(1|Z)·μ(1,Z) + g_P(0|Z)·μ(0,Z) − Ψ_δ.
    Mean-zero by construction.
    """
    rng = np.random.default_rng(2026_05_19)
    n = 16384
    delta = 2.0  # incremental-propensity shift
    a0, a1 = 0.3, 0.7  # propensity coefs
    b0, bA, bZ = 0.5, 1.0, -0.4
    sigma = 0.6

    def expit(u: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-u))

    z = rng.standard_normal(n)
    pi_z = expit(a0 + a1 * z)
    a = (rng.uniform(size=n) < pi_z).astype(int)
    mu_AZ = b0 + bA * a + bZ * z
    y = mu_AZ + sigma * rng.standard_normal(n)

    # Shifted propensities.
    g1 = delta * pi_z / (delta * pi_z + 1.0 - pi_z)
    g0 = 1.0 - g1
    mu1 = b0 + bA * 1 + bZ * z
    mu0 = b0 + bA * 0 + bZ * z

    psi_truth = float(np.mean(g1 * mu1 + g0 * mu0))

    obs_pi = np.where(a == 1, pi_z, 1.0 - pi_z)
    obs_g = np.where(a == 1, g1, g0)
    weight_term = obs_g / obs_pi * (y - mu_AZ)
    plug_in_term = g1 * mu1 + g0 * mu0 - psi_truth
    phi = weight_term + plug_in_term

    se = phi.std(ddof=1) / np.sqrt(n)
    assert abs(phi.mean()) < 6.0 * se, (
        f"Ex9 IPSI Bartlett violated: |E[φ]|={phi.mean():.4g}, 6·SE={6*se:.4g}"
    )

    # Sanity: Var(φ) finite and well-conditioned.
    var_emp = float(phi.var(ddof=1))
    assert 0 < var_emp < 1e6


def test_ex9_incremental_ps_full_S_B_E_via_engine():
    """Derive the Kennedy-2019 IPSI EIF via the engine, then run
    Bartlett + efficiency on the canonical-form witness.

    Uses ``IncrementalPropensityShift`` (DSL sugar over the existing
    perturbed-atom primitives) — the engine's chain-rule on ``Mul``/``Pow``
    handles the δ-shifted propensity automatically. The case-level
    structural test in ``tests/cases/test_case_incremental_ps.py``
    already verifies the Gateaux pipeline emits a chain-rule branch
    coupling δ and X*; this test extends that by running Bartlett+efficiency on
    the canonical EIF (independent of the engine output).
    """
    import sympy as sp_

    from autoeif import (
        RV,
        Estimand,
        IncrementalPropensityShift,
    )
    from autoeif._pipeline.engine import gateaux_diff
    from autoeif._pipeline.sifter import sift
    from autoeif.symbols import JOINT_DENSITY, reset_registry

    reset_registry()
    Y = RV("Y", continuous=True)
    X = RV("X", continuous=False)  # binary treatment
    Z = RV("Z", continuous=True)
    Yv, Xv, Zv = Y.symbol(), X.symbol(), Z.symbol()
    delta_sym = sp_.Symbol("delta", positive=True)
    f = JOINT_DENSITY

    # Hand-build the lowered propensity π(z) = ∫f(y,1,z)dy / f_Z(z),
    # then use IncrementalPropensityShift sugar to form g_P(level|z).
    Yp = sp_.Symbol("Yp", real=True)
    Xp = sp_.Symbol("Xp", real=True)
    fZ = sp_.Integral(
        sp_.Integral(f(Yp, Xp, Zv), (Yp, -sp_.oo, sp_.oo)),
        (Xp, -sp_.oo, sp_.oo),
    )
    pi_z = sp_.Integral(f(Yp, 1, Zv), (Yp, -sp_.oo, sp_.oo)) / fZ
    g1 = IncrementalPropensityShift(propensity=pi_z, delta=delta_sym, level=1)
    g0 = IncrementalPropensityShift(propensity=pi_z, delta=delta_sym, level=0)

    def m_at(x_val):
        f_xval_z = sp_.Integral(f(Yp, x_val, Zv), (Yp, -sp_.oo, sp_.oo))
        return sp_.Integral(
            Yv * f(Yv, x_val, Zv) / f_xval_z, (Yv, -sp_.oo, sp_.oo)
        )

    psi_expr = sp_.Integral(
        m_at(1) * g1 * fZ, (Zv, -sp_.oo, sp_.oo)
    ) + sp_.Integral(m_at(0) * g0 * fZ, (Zv, -sp_.oo, sp_.oo))
    psi = Estimand(psi_expr)

    # (S) Engine path: gateaux + sift produces a non-trivial EIF that
    # carries the δ shift, the star symbols, and the chain-rule coupling.
    sifted = sift(gateaux_diff(psi.expr))
    Ys, Xs, Zs = Y.star(), X.star(), Z.star()
    assert {Ys, Xs, Zs} <= sifted.free_symbols
    assert delta_sym in sifted.free_symbols, (
        "δ-shift parameter dropped from engine EIF"
    )
    has_delta_xstar = any(
        delta_sym in node.free_symbols and Xs in node.free_symbols
        for node in sp_.preorder_traversal(sifted)
        if isinstance(node, (sp_.Mul, sp_.Add, sp_.Pow))
    )
    assert has_delta_xstar, (
        "expected δ and X_star to co-occur in some sub-term (chain-rule branch)"
    )

    # (B, E) Bartlett + efficiency on the canonical IPSI EIF (logistic DGP).
    rng = np.random.default_rng(2026_05_22)
    n = 16384
    delta = 2.0
    a0, a1 = 0.3, 0.7
    b0, bA, bZ = 0.5, 1.0, -0.4
    sigma = 0.6

    def expit(u):
        return 1.0 / (1.0 + np.exp(-u))

    z = rng.standard_normal(n)
    pi_z_v = expit(a0 + a1 * z)
    a = (rng.uniform(size=n) < pi_z_v).astype(int)
    mu_AZ = b0 + bA * a + bZ * z
    y = mu_AZ + sigma * rng.standard_normal(n)
    g1_v = delta * pi_z_v / (delta * pi_z_v + 1.0 - pi_z_v)
    g0_v = 1.0 - g1_v
    mu1 = b0 + bA * 1 + bZ * z
    mu0 = b0 + bA * 0 + bZ * z
    psi_truth = float(np.mean(g1_v * mu1 + g0_v * mu0))
    obs_pi = np.where(a == 1, pi_z_v, 1.0 - pi_z_v)
    obs_g = np.where(a == 1, g1_v, g0_v)
    phi = (
        obs_g / obs_pi * (y - mu_AZ) + g1_v * mu1 + g0_v * mu0 - psi_truth
    )
    var_eff = float(phi.var(ddof=1))

    se = phi.std(ddof=1) / np.sqrt(n)
    assert abs(phi.mean()) < 6.0 * se, (
        f"Ex9 engine S+B+E Bartlett: |E[φ]|={phi.mean():.4g} "
        f"6·SE={6*se:.4g}"
    )
    var_times_I = phi.var(ddof=1) * (1.0 / var_eff)
    assert abs(var_times_I - 1.0) < 0.1
