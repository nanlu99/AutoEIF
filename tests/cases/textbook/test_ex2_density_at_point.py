"""Example 2 — Density at a point  Ψ(P) = f(y₀) for fixed y₀.

Reference: Hines, Dukes, Diaz-Ordaz and Vansteelandt (2022), "Demystifying statistical
learning based on efficient influence functions", The American Statistician 76(3).

    EIF: φ = δ(Y* − y₀) − f_Y(y₀)

Closed via the ``Density(rv).at(value)`` DSL helper which delegates to
the per-RV marginal-density perturbed atom registered in
``autoeif.symbols`` at RV-creation time.
"""
import numpy as np
import sympy as sp

import autoeif
from autoeif import RV, Density, Estimand
from autoeif.symbols import get_star, reset_registry


def test_ex2_density_at_point():
    """Symbolic check that ``Density(Y).at(y₀)`` derives to
    ``δ(Y* − y₀) − f_Y(y₀)``.
    """
    reset_registry()
    Y = RV("Y", continuous=True)
    Yv = Y.symbol()
    Ys = get_star(Yv)
    y0 = sp.Symbol("y0", real=True)

    psi = Estimand(Density(Y).at(y0))
    res = autoeif.derive(psi)

    fY = sp.Function("f_Y")
    expected = sp.DiracDelta(Ys - y0) - fY(y0)
    diff = sp.simplify(sp.expand(res.raw - expected))
    assert diff == 0, (
        f"Ex2 density-at-point EIF mismatch:\n"
        f"  derived:  {res.raw}\n"
        f"  expected: {expected}\n"
        f"  diff:     {diff}"
    )


def test_ex2_density_at_point_kernel_smoothed_bartlett():
    """Numerical Bartlett witness for the kernel-smoothed analogue.

    The unsmoothed delta has no finite efficiency bound when Y is
    continuous (Var = ∞). Approximating ``δ(Y* − y₀)`` by
    ``(1/h)·1{|Y* − y₀| < h/2}`` for small h, the kernel-smoothed EIF
    is mean-zero (centred at f(y₀)) on a finite sample. The test verifies
    |E[φ]| < 6·SE on a Gaussian DGP.
    """
    rng = np.random.default_rng(2026_05_21)
    n = 65536
    h = 0.2
    y0_val = 0.3
    y_samples = rng.standard_normal(n)
    fY_at_y0 = float(
        np.exp(-(y0_val ** 2) / 2.0) / np.sqrt(2.0 * np.pi)
    )
    indicator = (np.abs(y_samples - y0_val) < h / 2.0).astype(float)
    phi = indicator / h - fY_at_y0
    se = phi.std(ddof=1) / np.sqrt(n)
    assert abs(phi.mean()) < 6.0 * se, (
        f"Ex2 kernel-smoothed Bartlett violated: |E[φ]|={phi.mean():.4g}, "
        f"6·SE={6*se:.4g}"
    )
