"""Three-witness EIF verification helper.

Combines three independent correctness witnesses:

  (S) Symbolic equivalence to the textbook EIF (via ``assert_canonical``).
  (B) Bartlett identity   |E[φ]| < bartlett_se_tol · SE(φ).
  (E) Efficiency bound    |Var(φ)·Ĩ_analytic − 1| < efficiency_tol.

The Fisher / efficient-information factor ``Ĩ_analytic`` MUST be supplied
externally (typically computed from the closed-form DGP), never from the
sample variance of the EIF itself — otherwise the efficiency check
collapses to an algebraic identity instead of an independent witness.

Optionally the caller may pass ``var_eff_analytic`` to additionally check
that ``Var(φ)`` matches a closed-form variance up to ``variance_tol``.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import sympy as sp
from _eif_equiv import assert_canonical  # type: ignore[import-not-found]


def assert_eif_witnesses(
    *,
    derived: sp.Expr,
    expected: sp.Expr | None = None,
    phi_values: np.ndarray | None = None,
    sample: Mapping[str, np.ndarray] | None = None,
    lambdify_args: Sequence[sp.Expr] | None = None,
    lambdify_inputs: Sequence[np.ndarray | float] | None = None,
    fisher_eff: float | None = None,
    var_eff_analytic: float | None = None,
    bartlett_se_tol: float = 6.0,
    efficiency_tol: float = 0.1,
    variance_tol: float = 0.1,
    msg: str = "",
) -> None:
    """Run the (S, B, E) witness combo on a derived EIF.

    Parameters
    ----------
    derived
        SymPy expression for the EIF as produced by the autoeif pipeline,
        with centring atoms already substituted by scalar symbols.
    expected
        Textbook EIF as a SymPy expression. If provided, ``assert_canonical``
        is called first.
    phi_values
        Optional pre-computed array of ``φ(O_i)`` evaluations. If supplied
        directly, ``lambdify_args``/``lambdify_inputs`` are ignored.
    sample
        Optional dict containing the random sample used to evaluate
        ``derived``; only used if ``phi_values`` is None.
    lambdify_args, lambdify_inputs
        SymPy symbols and matching numeric arrays/scalars passed to
        ``sp.lambdify`` to evaluate ``derived`` if ``phi_values`` is None.
    fisher_eff
        Analytic efficient information from the DGP (NOT estimated from
        ``phi_values``). Required for the efficiency-bound witness.
    var_eff_analytic
        Optional closed-form ``Var(φ)``; if given, Var(φ̂) must match it
        to within ``variance_tol``.
    bartlett_se_tol, efficiency_tol, variance_tol
        Tolerance knobs.
    msg
        Context for failure messages.
    """
    if expected is not None:
        assert_canonical(derived, expected, msg=f"{msg} [S]")

    if phi_values is None:
        if lambdify_args is None or lambdify_inputs is None:
            raise ValueError(
                "either phi_values or (lambdify_args, lambdify_inputs) "
                "must be supplied"
            )
        f = sp.lambdify(tuple(lambdify_args), derived, modules="numpy")
        phi_values = np.asarray(f(*lambdify_inputs), dtype=float)

    phi = np.asarray(phi_values, dtype=float)
    n = phi.size
    if n < 16:
        raise ValueError(f"need at least 16 samples, got {n}")

    # (B) Bartlett: E[φ] ≈ 0.
    se = phi.std(ddof=1) / np.sqrt(n)
    bartlett_residual = abs(phi.mean())
    assert bartlett_residual < bartlett_se_tol * se, (
        f"{msg} [B] Bartlett violated: |E[φ]|={bartlett_residual:.4g}, "
        f"{bartlett_se_tol}·SE={bartlett_se_tol*se:.4g}"
    )

    # (E) Efficiency: Var(φ) · Ĩ_analytic ≈ 1.
    if fisher_eff is not None:
        var_phi = float(phi.var(ddof=1))
        var_times_I = var_phi * float(fisher_eff)
        assert abs(var_times_I - 1.0) < efficiency_tol, (
            f"{msg} [E] Var(φ)·Ĩ_analytic={var_times_I:.4g} deviates from 1 "
            f"by more than {efficiency_tol*100:.0f}% (Var={var_phi:.4g}, "
            f"Ĩ_analytic={fisher_eff:.4g})"
        )

    # Optional closed-form variance witness.
    if var_eff_analytic is not None:
        var_phi = float(phi.var(ddof=1))
        rel = abs(var_phi - float(var_eff_analytic)) / float(var_eff_analytic)
        assert rel < variance_tol, (
            f"{msg} [Var] empirical Var(φ)={var_phi:.4g} deviates from "
            f"closed form {var_eff_analytic:.4g} by {rel*100:.1f}%"
        )


def no_star_integrals(expr: sp.Expr) -> list[sp.Integral]:
    """Return all ``Integral`` atoms in ``expr`` whose limits/integrand
    do not depend on any ``*_star`` symbol — these are the centring
    integrals the IFT/explicit pipelines leave behind.
    """
    return [
        it for it in expr.atoms(sp.Integral)
        if not any(s.name.endswith("_star") for s in it.free_symbols)
    ]


__all__ = ["assert_eif_witnesses", "no_star_integrals"]
