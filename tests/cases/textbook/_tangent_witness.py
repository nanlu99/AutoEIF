"""Projection-property witnesses for tangent-space tests.

These helpers assert mathematically meaningful properties of a projection:

  (P) Numerical projection orthogonality:  E[(s − Π(s)) · t] ≈ 0  for any
      ``t`` inside the tangent set Ṗ_η.
  (I) Symbolic idempotency:                 Π(Π(s)) ≡ Π(s).
  (A) Symbolic adaptivity:                  Π(canonical_score) == 0  for
      adaptive models (e.g. vdV §25.27).
  (V) Variance reduction:                   Var(Π_⊥(s)) ≤ Var(s).

The (P) witness is the only one that cannot be silently faked by an
overzealous simplifier — it draws samples from a parametric submodel and
checks the L²(P) inner product directly.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import sympy as sp


def assert_projection_orthogonality(
    *,
    score_minus_proj: sp.Expr,
    test_function: sp.Expr,
    sample: Mapping[str, np.ndarray],
    symbol_to_key: Mapping[sp.Symbol, str],
    se_tol: float = 6.0,
    msg: str = "",
) -> None:
    """(P) Numerically verify that ``E[(s − Π(s)) · t]`` is statistically
    indistinguishable from zero on a finite sample.

    ``test_function`` should be a function known to live inside the
    tangent set Ṗ_η; the orthogonal complement of the projection is
    therefore L²-orthogonal to it. The inner product is approximated by
    the empirical mean of the pointwise product.
    """
    free = score_minus_proj.free_symbols | test_function.free_symbols
    args, inputs = [], []
    for sym in sorted(free, key=lambda s: s.name):
        if sym not in symbol_to_key:
            continue
        args.append(sym)
        inputs.append(sample[symbol_to_key[sym]])

    f_sp = sp.lambdify(tuple(args), score_minus_proj, modules="numpy")
    g_sp = sp.lambdify(tuple(args), test_function, modules="numpy")
    fvals = np.asarray(f_sp(*inputs), dtype=float)
    gvals = np.asarray(g_sp(*inputs), dtype=float)
    product = fvals * gvals
    n = product.size
    se = product.std(ddof=1) / np.sqrt(n)
    inner = float(product.mean())
    assert abs(inner) < se_tol * se, (
        f"{msg} [P] orthogonality violated: <s − Π(s), t>={inner:.4g}, "
        f"{se_tol}·SE={se_tol*se:.4g}"
    )


def assert_projection_idempotent(
    tangent,
    score: sp.Expr,
    *,
    msg: str = "",
) -> None:
    """(I) Symbolic / structural idempotency check.

    For most tangent spaces the projection is computed via opaque
    expectation atoms (``Expectation(...)``). When that is the case,
    ``project(project(s))`` returns the same atom — i.e. the second
    projection is structurally idempotent. The check therefore compares via
    ``sp.simplify`` of the difference.
    """
    once = tangent.project(score)
    twice = tangent.project(once)
    diff = sp.simplify(sp.expand(twice - once))
    assert diff == 0, (
        f"{msg} [I] projection not idempotent: "
        f"Π(Π(s)) − Π(s) = {diff}\n  once: {once}\n  twice: {twice}"
    )


def assert_adaptivity(tangent, score: sp.Expr, *, msg: str = "") -> None:
    """(A) Symbolic adaptivity: Π(canonical_score) == 0.

    For adaptive models (vdV §25.27 symmetric location), Stein's identity
    forces the projection of the canonical score onto the nuisance
    tangent set to be exactly zero.
    """
    proj = tangent.project(score)
    assert proj == sp.S.Zero, (
        f"{msg} [A] adaptivity violated: Π(canonical_score)={proj}, expected 0"
    )


def assert_projection_variance_reduces(
    *,
    score_array: np.ndarray,
    proj_complement_array: np.ndarray,
    msg: str = "",
) -> None:
    """(V) ``Var(Π_⊥(s)) ≤ Var(s) + sampling_slack``.

    Projection is variance-non-increasing; the orthogonal complement of
    the score onto a *non-trivial* tangent set strictly reduces the
    variance unless the score is already in the orthocomplement.
    """
    var_full = float(np.var(score_array, ddof=1))
    var_proj = float(np.var(proj_complement_array, ddof=1))
    slack = 0.05 * var_full
    assert var_proj <= var_full + slack, (
        f"{msg} [V] variance not reduced: Var(Π_⊥(s))={var_proj:.4g}, "
        f"Var(s)={var_full:.4g} (slack={slack:.4g})"
    )


__all__ = [
    "assert_projection_orthogonality",
    "assert_projection_idempotent",
    "assert_adaptivity",
    "assert_projection_variance_reduces",
]
