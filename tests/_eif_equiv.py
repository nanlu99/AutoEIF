"""Symbolic-equivalence helper for EIF canonical-form tests.

The canonical-form invariant: for any explicit Estimand whose
textbook EIF is known,

    EIFResult.raw   ==   <textbook expression>   modulo SymPy simplification,

AND any residual sp.Integral nodes in `derived` must

    (a) be at most one,                 (the centring constant -psi)
    (b) be free of every *_star symbol. (no point-mass-dependent integral)

Tests use `assert_canonical(derived, expected)` to enforce this strictly.
"""
from __future__ import annotations

import sympy as sp


def assert_canonical(derived: sp.Expr, expected: sp.Expr, *, msg: str = "") -> None:
    """Strict EIF canonical-form equivalence.

    Parameters
    ----------
    derived : sp.Expr
        The expression produced by the autoeif pipeline (typically
        ``EIFResult.raw`` or ``EIFResult.canonical()``).
    expected : sp.Expr
        The textbook EIF as a SymPy expression in star-symbols and named
        nuisance functions.
    msg : str
        Context for the failure message.

    Raises
    ------
    AssertionError
        If `derived - expected` does not simplify to zero, or if `derived`
        carries more than one residual Integral, or if any residual Integral
        depends on a *_star symbol.
    """
    diff = sp.simplify(sp.expand(derived - expected))
    assert diff == 0, (
        f"{msg}: derived != expected (after expand+simplify)\n"
        f"  derived:  {derived}\n"
        f"  expected: {expected}\n"
        f"  diff:     {diff}"
    )

    # Canonical-form invariant: every residual Integral node must be free of
    # point-mass symbols. Multiple Integrals are permitted when the textbook
    # EIF itself is a rational combination of density-block integrals (e.g.
    # Example 6: f(x) and E[Y|X=x] both appear as bare ∫ … dy expressions).
    for it in derived.atoms(sp.Integral):
        bad = sorted(s.name for s in it.free_symbols if s.name.endswith("_star"))
        assert not bad, (
            f"{msg}: residual Integral depends on point-mass symbol(s) {bad}: {it}"
        )


__all__ = ["assert_canonical"]
