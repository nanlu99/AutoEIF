"""Constant functionals have a zero EIF.

The mathematical invariant under test is completely general::

    Ψ(P) ≡ c   ⟹   DΨ_P = 0   ⟹   φ_P ≡ 0

``Ψ = E[1]`` and ``Ψ = E[2]`` must not return an unintegrated Gâteaux integrand
(``-f(Y) + DiracDelta(Y - Y_star)`` and twice that) dressed as an influence
function, with no exception and no warning.

An unconditional expectation (``_pipeline/compiler.py``) is lowered by
integrating over *every* registered RV, matching what the conditional branch
does, not only over the RVs that appear *free in the integrand*. For a constant
integrand that set is empty, so no ``Integral`` node would be built and the
Gâteaux engine would differentiate a bare density; and model RVs would dangle
whenever the integrand mentioned only some of them (``E[Y]`` in a model with
RVs ``(Y, Z)`` would lower to ``∫ Y·f(Y,Z) dY``, a function of ``Z`` rather
than a scalar).
"""
from __future__ import annotations

import pytest
import sympy as sp
from hypothesis import given, settings
from hypothesis import strategies as st

import autoeif
from autoeif import RV, E, Estimand
from autoeif.symbols import JOINT_DENSITY, reset_registry


def _derive_unconditional(body_fn, n_rvs: int = 1):
    """Declare a fresh ``n_rvs``-variable model and derive ``E[body]``."""
    reset_registry()
    rvs = [RV(name, continuous=True) for name in ("Y", "Z", "W")[:n_rvs]]
    syms = [v.symbol() for v in rvs]
    body = body_fn(*syms)
    return sp.simplify(autoeif.derive(Estimand(E(body))).raw)


def _assert_zero_eif(derived, label: str):
    """A constant functional's EIF must be exactly 0 — and in particular must
    carry no residual density, Dirac delta, or starred-observation symbol."""
    assert derived == 0, f"{label}: expected EIF 0, got {derived}"
    assert not derived.has(JOINT_DENSITY), f"{label}: residual density in {derived}"
    assert not derived.has(sp.DiracDelta), f"{label}: residual Dirac in {derived}"
    stars = {s for s in derived.free_symbols if s.name.endswith("_star")}
    assert not stars, f"{label}: residual starred symbols {stars} in {derived}"


# ---------------------------------------------------------------------------
# Explicit constants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("value", [0, 1, 2, -1, 7])
def test_integer_constant_has_zero_eif(value):
    derived = _derive_unconditional(lambda y: sp.Integer(value))
    _assert_zero_eif(derived, f"E[{value}]")


def test_symbolic_constant_has_zero_eif():
    """``E[c]`` for a free scalar symbol ``c`` that is not a model RV."""
    c = sp.Symbol("c", real=True)
    derived = _derive_unconditional(lambda y: c)
    _assert_zero_eif(derived, "E[c]")


def test_rational_constant_has_zero_eif():
    derived = _derive_unconditional(lambda y: sp.Rational(3, 5))
    _assert_zero_eif(derived, "E[3/5]")


# ---------------------------------------------------------------------------
# Expressions that only *simplify* to a constant
# ---------------------------------------------------------------------------
def test_cancelling_expression_has_zero_eif():
    """``E[Y - Y + 1]`` — constant only after cancellation."""
    derived = _derive_unconditional(lambda y: y - y + 1)
    _assert_zero_eif(derived, "E[Y - Y + 1]")


def test_ratio_cancelling_to_constant_has_zero_eif():
    """``E[(Y + 1) - Y]`` reduces to ``E[1]``."""
    derived = _derive_unconditional(lambda y: (y + 1) - y)
    _assert_zero_eif(derived, "E[(Y+1) - Y]")


# ---------------------------------------------------------------------------
# Multi-RV models: the constant must integrate against the FULL joint
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_rvs", [1, 2, 3])
def test_constant_has_zero_eif_in_multi_rv_models(n_rvs):
    derived = _derive_unconditional(lambda *s: sp.Integer(1), n_rvs=n_rvs)
    _assert_zero_eif(derived, f"E[1] with {n_rvs} RVs")


# ---------------------------------------------------------------------------
# No model RV may dangle out of an unconditional E[...]
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_rvs", [1, 2, 3])
def test_no_model_rv_dangles_from_unconditional_expectation(n_rvs):
    """``E[Y]`` must be a scalar functional regardless of how many other RVs
    the model declares: ``E[Y]`` in a ``(Y, Z)`` model is not ``∫ Y·f(Y,Z) dY``,
    which leaves ``Z`` free — a function, not a number."""
    from autoeif._pipeline.compiler import lower
    from autoeif.symbols import all_rvs

    reset_registry()
    rvs = [RV(name, continuous=True) for name in ("Y", "Z", "W")[:n_rvs]]
    syms = [v.symbol() for v in rvs]
    lowered = lower(E(syms[0]))

    bound = {lim[0] for node in lowered.atoms(sp.Integral) for lim in node.limits}
    dangling = (lowered.free_symbols & set(all_rvs())) - bound
    assert not dangling, (
        f"E[Y] in a {n_rvs}-RV model left {dangling} unintegrated: {lowered}"
    )


# ---------------------------------------------------------------------------
# Hypothesis: randomly generated constants
# ---------------------------------------------------------------------------
@given(value=st.integers(min_value=-20, max_value=20))
@settings(max_examples=25, deadline=None)
def test_random_integer_constant_has_zero_eif(value):
    derived = _derive_unconditional(lambda y: sp.Integer(value))
    _assert_zero_eif(derived, f"E[{value}]")


@given(
    num=st.integers(min_value=-12, max_value=12),
    den=st.integers(min_value=1, max_value=12),
)
@settings(max_examples=25, deadline=None)
def test_random_rational_constant_has_zero_eif(num, den):
    derived = _derive_unconditional(lambda y: sp.Rational(num, den))
    _assert_zero_eif(derived, f"E[{num}/{den}]")


@given(
    coeffs=st.lists(st.integers(min_value=-4, max_value=4), min_size=1, max_size=4)
)
@settings(max_examples=25, deadline=None)
def test_polynomial_that_cancels_to_constant_has_zero_eif(coeffs):
    """``E[g(Y) - g(Y) + c]`` is constant for every polynomial ``g``."""
    c = coeffs[0]

    def body(y):
        g = sum(k * y**i for i, k in enumerate(coeffs))
        return g - g + c

    derived = _derive_unconditional(body)
    _assert_zero_eif(derived, f"E[g-g+{c}]")
