"""The Gateaux engine must not differentiate a P-dependent node to zero.

`sp.Max` is not an `sp.Function` -- it subclasses `MinMaxBase`/`Application` --
so `gateaux_diff` must handle it explicitly rather than fall through to the
final `return sp.S.Zero`. Discarding both branches' derivatives would turn the
optimal-rule value E[max(mu_1(X), mu_0(X))] into a constant and drop the entire
outcome-regression residual from its influence function.

These tests pin three things separately:

* the residual term comes back, and equals the published formula at a concrete
  law (the `2R(Y-1)` diagnostic below);
* a zero derivative is still returned for genuinely distribution-independent
  terms, so the engine does not simply make everything loud;
* an unsupported node whose children *do* depend on P raises instead of
  returning zero.
"""
from __future__ import annotations

import pytest
import sympy as sp

import autoeif
from autoeif._pipeline.engine import (
    UnsupportedNode,
    depends_on_distribution,
    gateaux_diff,
    pending_obligations,
)
from autoeif.symbols import reset_registry


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


def _optimal_rule_value():
    """E_X[max(mu_1(X), mu_0(X))] on an unrestricted model."""
    from autoeif import RV, E, Estimand, Nuisance

    X = RV("X", continuous=True)
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)
    mu1 = Nuisance("mu1", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    mu0 = Nuisance("mu0", E(Y | (sp.Eq(R.symbol(), 0), X.symbol())))
    value = sp.Max(mu1(X.symbol()), mu0(X.symbol()))
    return autoeif.derive(Estimand(E(value, over=[X])))


def test_max_branch_derivatives_are_not_discarded():
    """The outcome-regression residual term is present."""
    res = _optimal_rule_value()
    printed = str(res.raw)
    # Y_star can only appear via a branch derivative; without it the whole
    # expression would be max(mu) - Psi with no outcome dependence whatsoever.
    assert "Y_star" in printed, f"outcome residual missing from: {printed}"
    assert sp.count_ops(res.raw) > 10


def test_diagnostic_law_reproduces_2R_times_Y_minus_1():
    """mu_1 = 1, mu_0 = 0, pi_1 = 1/2  =>  EIF = 2R(Y-1).

    The published EIF at a non-exceptional law is
        1{R=d*(X)}/pi_{d*(X)}(X) * [Y - mu_{d*(X)}(X)] + mu_{d*(X)}(X) - V*.
    Here d* == 1 everywhere (1 > 0, no ties), pi_1 = 1/2 and V* = 1, so it
    collapses to 2R(Y-1), not 0.
    """
    res = _optimal_rule_value()
    # Bind to the symbol OBJECTS in the expression, matched by name. A freshly
    # constructed `sp.symbols("R_star")` carries different assumptions and so is
    # a different key -- substituting it silently does nothing.
    by_name = {s.name: s for s in res.raw.free_symbols}
    Y_star = by_name["Y_star"]
    R_star = by_name["R_star"]

    subs = {}
    for node in sp.preorder_traversal(res.raw):
        if not isinstance(node, sp.Function):
            continue
        head = type(node).__name__
        if head == "f_X":
            subs[node] = sp.Integer(1)                    # X degenerate
        elif head == "f_X_R":
            subs[node] = sp.Rational(1, 2)                # P(X, R=r) = 1/2
        elif head == "mu1":
            subs[node] = sp.Integer(1)
        elif head == "mu0":
            subs[node] = sp.Integer(0)
        elif head == "Expectation":
            subs[node] = sp.Integer(1)                    # V* = E[max(1,0)] = 1
    got = sp.simplify(res.raw.subs(subs))

    # Evaluate each arm separately rather than rewriting KroneckerDelta into a
    # Piecewise: R is binary, so pinning R_star to each of its two values is
    # both exact and easier to read than a symbolic indicator identity.
    for r_value, expected in ((1, 2 * (Y_star - 1)), (0, sp.Integer(0))):
        arm = sp.simplify(got.subs(R_star, r_value))
        assert sp.simplify(sp.expand(arm - expected)) == 0, (
            f"at R={r_value}: got {arm}, want {expected}")


def test_tie_is_not_broken_by_averaging():
    """At a tie the selector contributes 0, never SymPy's default Heaviside(0)=1/2.

    Averaging the two branches would be inventing a derivative exactly where
    the functional has none.
    """
    res = _optimal_rule_value()
    for node in sp.preorder_traversal(res.raw):
        if isinstance(node, sp.Heaviside):
            assert len(node.args) == 2 and node.args[1] == 0, (
                f"Heaviside without an explicit 0 at the tie: {node}")


def test_scope_is_reported_not_assumed():
    """The uniqueness-of-argmax condition must reach the caller."""
    res = _optimal_rule_value()
    joined = " ".join(res.assumptions).lower()
    assert res.assumptions, "a conditional derivative was returned with no scope"
    assert "unique" in joined or "ties" in joined
    assert any(k.startswith("[model]") for k in res.assumptions)


def test_equal_branch_derivatives_need_no_condition():
    """Max(u, u)-style: if both branches move alike, the tie set is irrelevant.

    No obligation should be recorded, because none is needed.
    """
    from autoeif import RV, E, Estimand, Nuisance

    X = RV("X", continuous=True)
    Y = RV("Y", continuous=True)
    mu = Nuisance("mu", E(Y | (X.symbol(),)))
    expr = sp.Max(mu(X.symbol()), mu(X.symbol()))      # collapses to mu(X)
    autoeif.derive(Estimand(E(expr, over=[X])))
    joined = " ".join(s for _k, s in pending_obligations())
    assert "unique branch" not in joined


def test_distribution_independent_zero_is_preserved():
    """Not every unmatched node is loud."""
    reset_registry()
    a, b = sp.symbols("a b")
    plain = sp.Max(a, b)                     # no perturbed atoms anywhere
    assert not depends_on_distribution(plain)
    assert gateaux_diff(sp.Integer(3)) == 0
    assert gateaux_diff(a) == 0


def test_unsupported_node_with_p_dependence_raises():
    """A relational over P-dependent children must not silently be zero."""
    from autoeif import RV, E
    from autoeif._pipeline.compiler import lower

    X = RV("X", continuous=True)
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)
    # `lower` does not descend into a relational, so build the relational over
    # already-lowered operands: that is the state the walker actually meets.
    hi = lower(E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    lo = lower(E(Y | (sp.Eq(R.symbol(), 0), X.symbol())))
    lowered = sp.Lt(hi, lo)
    assert depends_on_distribution(lowered), "test set-up failed to embed P-dependence"
    with pytest.raises(UnsupportedNode):
        gateaux_diff(lowered)


def test_min_is_handled_too():
    """Min has the same node type as Max and is handled the same way."""
    from autoeif import RV, E, Estimand, Nuisance

    X = RV("X", continuous=True)
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)
    mu1 = Nuisance("mu1", E(Y | (sp.Eq(R.symbol(), 1), X.symbol())))
    mu0 = Nuisance("mu0", E(Y | (sp.Eq(R.symbol(), 0), X.symbol())))
    res = autoeif.derive(Estimand(E(sp.Min(mu1(X.symbol()), mu0(X.symbol())), over=[X])))
    assert "Y_star" in str(res.raw)
