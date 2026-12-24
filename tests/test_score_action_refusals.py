"""Refusals of the score-action reduction: what it has not encoded, it declines."""
from __future__ import annotations

import pytest
import sympy as sp

from autoeif.score_calculus import NotReducible
from autoeif.score_calculus._algebra import Trace
from autoeif.score_calculus.score_action import canonical_coefficient, recognise_kernels
from autoeif.symbols import reset_registry

XS, RS, YS = (sp.Symbol(n + "_star", real=True) for n in ("X", "R", "Y"))


@pytest.fixture(autouse=True)
def _isolate_registry():
    """The suite's conftest resets the symbol registry around every test."""
    reset_registry()
    yield
    reset_registry()


def _xry():
    return (sp.Symbol("X", real=True), sp.Symbol("R", real=True), sp.Symbol("Y", real=True))


def test_lifting_a_continuous_frozen_coordinate_is_refused():
    """A level on a continuous coordinate is a null set, not a sum."""
    X, R, Y = _xry()
    stars = {"X": XS, "R": RS, "Y": YS}
    f, s = sp.Function("f"), sp.Function("s")
    term = sp.Integral(f(X, 1, Y) * s(X, 1, Y), (Y, -sp.oo, sp.oo),
                       (X, -sp.oo, sp.oo))
    with pytest.raises(NotReducible, match="CONTINUOUS"):
        canonical_coefficient(term, rvs=(X, R, Y), stars=stars, score=s,
                              is_continuous=lambda v: True, trace=Trace())
    # Declared discrete, the same term lifts cleanly.
    coefficient, limits = canonical_coefficient(
        term, rvs=(X, R, Y), stars=stars, score=s,
        is_continuous=lambda v: v.name != "R", trace=Trace())
    assert coefficient == sp.KroneckerDelta(R, 1)
    assert [lim[0].name for lim in limits] == ["X", "R", "Y"]


def test_a_kernel_on_an_unbound_density_head_is_refused():
    X, R, Y = _xry()
    stars = {"X": XS, "R": RS, "Y": YS}
    bogus = (-sp.Function("g")(X)
             + sp.DiracDelta(X - XS) * sp.DiracDelta(R - RS) * sp.DiracDelta(Y - YS))
    with pytest.raises(NotReducible, match="unbound density head"):
        recognise_kernels(bogus, rvs=(X, R, Y), stars=stars, bindings={},
                          is_continuous=lambda v: v.name != "R")


def test_a_derivative_with_no_kernel_is_refused():
    X, R, Y = _xry()
    with pytest.raises(NotReducible, match="nothing to reinterpret"):
        recognise_kernels(sp.Function("f")(X, R, Y), rvs=(X, R, Y),
                          stars={"X": XS, "R": RS, "Y": YS}, bindings={},
                          is_continuous=lambda v: True)
