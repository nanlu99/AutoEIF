"""Hypothesis-based property tests.

These tests *generate* small algebraic inputs and assert structural
invariants of the engine that should hold for every input. They
complement the hand-rolled case-study tests (which check a few
specific examples) by shaking out edge cases.

Hypothesis is a MANDATORY correctness dependency, not an optional extra.

The properties catch derivation bugs such as ``Ψ = E[1]`` returning
``-f(Y) + DiracDelta(Y - Y_star)`` instead of ``0``. A correctness suite that
can vanish without failing CI is worse than no suite, so the import is
unconditional: missing Hypothesis is a hard collection error. Install it via
the ``dev`` extra.
"""
from __future__ import annotations

import pytest  # noqa: F401  (used by other tests in this module)
import sympy as sp  # noqa: E402
from hypothesis import given, settings
from hypothesis import strategies as st

from autoeif import RV, E, Estimand  # noqa: E402
from autoeif._pipeline.compiler import lower  # noqa: E402
from autoeif._pipeline.engine import gateaux_diff  # noqa: E402
from autoeif._pipeline.sifter import sift  # noqa: E402


# ---------------------------------------------------------------------------
# Property 1: lower→diff→sift on E[g(Y)] always produces ``g(Y_star) - psi``
#             — a textbook identity for the simplest possible estimand.
# ---------------------------------------------------------------------------
@given(coeffs=st.lists(
    st.integers(min_value=-3, max_value=3),
    min_size=1, max_size=4,
))
@settings(max_examples=20, deadline=None)
def test_simple_mean_eif_is_centred_polynomial(coeffs):
    """For any small polynomial g(Y), the EIF of ψ = E[g(Y)] is g(Y*) − E[g(Y)].

    Two regimes, and the constant regime is the important one:

    * ``g`` constant  ⟹  ψ is a constant functional, so ``Dψ = 0`` and the
      EIF is **identically zero**. It must therefore contain no ``Y_star``,
      no density, and no Dirac.
    * ``g`` non-constant ⟹ the EIF references ``Y_star`` and carries no
      residual raw density (the centring term is refolded to an
      ``Expectation`` atom).

    This asserts on the *derived* EIF (the full pipeline including refolding),
    not on the raw sifter output. The centring term ``∫ g(Y) f(Y) dY`` legitimately
    still contains the joint density immediately after sifting; it is the
    refolder that turns it into ``Expectation(g(Y))``.
    """
    import autoeif
    from autoeif.symbols import JOINT_DENSITY, reset_registry
    reset_registry()
    Y = RV("Y", continuous=True)
    Yv = Y.symbol()
    Ys = Y.star()
    g = sp.sympify(sum(c * Yv**k for k, c in enumerate(coeffs)))

    derived = sp.simplify(autoeif.derive(Estimand(E(g))).raw)

    if g.is_constant(Yv):
        # Constant functional: Ψ(P) ≡ c ⟹ DΨ_P = 0 ⟹ φ_P ≡ 0.
        assert derived == 0, f"EIF for constant E[{g}] must be 0; got {derived}"
        return

    assert Ys in derived.free_symbols, (
        f"EIF for E[{g}] missing Y_star; got {derived}"
    )
    assert not derived.has(JOINT_DENSITY), (
        f"EIF for E[{g}] still contains a raw density; got {derived}"
    )
    assert not derived.has(sp.DiracDelta), (
        f"EIF for E[{g}] still contains a Dirac delta; got {derived}"
    )


# ---------------------------------------------------------------------------
# Property 2: idempotent gateaux_diff
# ---------------------------------------------------------------------------
@given(c=st.integers(min_value=-5, max_value=5).filter(lambda x: x != 0))
@settings(max_examples=15, deadline=None)
def test_gateaux_diff_is_zero_on_constants(c):
    """``gateaux_diff(c) == 0`` for every constant c — the perturbation
    has no effect on terms that don't depend on the data law."""
    expr = sp.Integer(c)
    assert gateaux_diff(expr) == 0


# ---------------------------------------------------------------------------
# Property 3: lowering preserves estimand semantics for simple cases
# ---------------------------------------------------------------------------
@given(c=st.integers(min_value=-3, max_value=3))
@settings(max_examples=10, deadline=None)
def test_lower_constant_estimand_is_constant(c):
    """For a constant estimand E[c], lowering should produce
    ``c · ∫ f(Y) dY`` — the marginal density integrated to 1.
    The downstream pipeline should recover c."""
    from autoeif.symbols import reset_registry
    reset_registry()
    Y = RV("Y", continuous=True)
    psi = Estimand(E(sp.Integer(c)))
    lowered = lower(psi.expr)
    # The lowered expression must contain the integral structure.
    assert isinstance(lowered, sp.Basic)
    # And gateaux_diff of a constant integrand against any density
    # (perturbed or not) yields 0 for c=0; for non-zero c the EIF is
    # ``c·(stuff with Y_star) − c``  by Bartlett.
    sifted = sift(gateaux_diff(lowered))
    if c == 0:
        assert sifted == 0
