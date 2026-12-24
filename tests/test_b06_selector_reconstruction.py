"""The lowered ``Max`` must survive substitution, not just construction.

`compiler._unfold_nuisance_atoms` already repairs the lowering itself: it
rebuilds the selector over the exact lowered operands instead of letting SymPy
refuse them. `tests/test_b06_scalar_extremum.py` covers what that produces for
B06.

This module covers the part that repair does not reach. `evaluate=False`
suppresses SymPy's filter for one construction; the expression handed back is
still a stock `Max`, so the next `xreplace`/`subs` into it -- performed by the
identity loop, the refolder, and any caller who manipulates the lowered form --
rebuilds it through `self.func(*args)` with evaluation back on and raises the
original `ValueError`. `derive` happens to escape only because
`_selector_derivative` consumes the node by recursing into its arguments first.

So these tests pin the diagnosis, the fragility, and what the class-level
tolerance deliberately keeps: an operand SymPy can *prove* non-real is still
rejected, and every lattice decision SymPy *can* make is still made.
"""
from __future__ import annotations

import pytest
import sympy as sp

from autoeif import RV, E, Estimand, Nuisance
from autoeif._pipeline import selector as sel
from autoeif._pipeline.compiler import lower
from autoeif.symbols import reset_registry


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


def _two_arm_max():
    """The actual B06 input: max{E(Y|R=1), E(Y|R=0)}, no covariate."""
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)
    mu1 = Nuisance("mu1", E(Y | sp.Eq(R.symbol(), 1)))
    mu0 = Nuisance("mu0", E(Y | sp.Eq(R.symbol(), 0)))
    return Estimand(sp.Max(mu1(), mu0()))


def _bound_integrals():
    Y = sp.Symbol("Y")
    f = sp.Function("f")
    return (sp.Integral(Y * f(1, Y), (Y, -sp.oo, sp.oo)),
            sp.Integral(Y * f(0, Y), (Y, -sp.oo, sp.oo)), f, Y)


# --------------------------------------------------------------------------
# the diagnosis
# --------------------------------------------------------------------------

def test_the_rejected_operand_is_a_number_not_a_non_real():
    """SymPy is not asking whether the operand is real. It is asking the CAS
    to order the operands now -- which is the derivation's own question."""
    Y = sp.Symbol("Y")
    f = sp.Function("f")
    operand = sp.Integral(
        Y * f(1, Y) / sp.Integral(f(1, Y), (Y, -sp.oo, sp.oo)),
        (Y, -sp.oo, sp.oo),
    )
    assert operand.is_extended_real is None      # not the realness branch
    assert operand.is_number is True             # every symbol is bound
    assert operand.is_comparable is False        # but it never evalf's
    with pytest.raises(ValueError, match="not comparable"):
        sp.Max(operand, operand + 1)


# --------------------------------------------------------------------------
# why the tolerance lives on the class
# --------------------------------------------------------------------------

def test_evaluate_false_does_not_survive_a_later_substitution():
    a, b, f, Y = _bound_integrals()
    t = sp.Symbol("t")

    stock = sp.Max(a, b, evaluate=False)          # constructing it is fine
    with pytest.raises(ValueError, match="not comparable"):
        stock.xreplace({f(1, Y): f(1, Y) * (1 - t)})
    with pytest.raises(ValueError, match="not comparable"):
        stock.subs(f(1, Y), f(1, Y) * (1 - t))

    tolerant = sel.ModelMax(a, b)
    again = tolerant.xreplace({f(1, Y): f(1, Y) * (1 - t)})
    assert isinstance(again, sel.ModelMax) and len(again.args) == 2
    assert isinstance(tolerant.subs(f(1, Y), f(1, Y) * (1 - t)), sel.ModelMax)


def test_the_lowered_b06_expression_can_be_substituted_into():
    """The value `lower` hands back has to be usable, not merely constructible."""
    from sympy.core.function import AppliedUndef

    lowered = lower(_two_arm_max().expr)
    assert isinstance(lowered, sp.Max)

    density = next(c for c in lowered.atoms(AppliedUndef)
                   if c.func.__name__ == "f")
    t = sp.Symbol("t")
    perturbed = lowered.xreplace({density: density * (1 - t)})
    assert isinstance(perturbed, sp.Max)
    assert perturbed.has(t)


def test_a_min_target_lowers_and_substitutes_too():
    R = RV("R", continuous=False)
    Y = RV("Y", continuous=True)
    mu1 = Nuisance("mu1", E(Y | sp.Eq(R.symbol(), 1)))
    mu0 = Nuisance("mu0", E(Y | sp.Eq(R.symbol(), 0)))
    lowered = lower(Estimand(sp.Min(mu1(), mu0())).expr)

    assert isinstance(lowered, sp.Min) and not isinstance(lowered, sp.Max)
    from sympy.core.function import AppliedUndef
    density = next(c for c in lowered.atoms(AppliedUndef)
                   if c.func.__name__ == "f")
    assert isinstance(lowered.xreplace({density: 2 * density}), sp.Min)


# --------------------------------------------------------------------------
# what the tolerance deliberately keeps
# --------------------------------------------------------------------------

def test_a_provably_non_real_operand_is_still_rejected():
    """Deferring an ordering SymPy cannot make is not the same as accepting an
    operand SymPy has already proved meaningless inside a maximum."""
    z = sp.Integer(1) + sp.I
    assert z.is_extended_real is False
    with pytest.raises(ValueError, match="provably not real"):
        sel.ModelMax(z, sp.Integer(1))


def test_identity_and_zero_short_circuits_are_preserved():
    x = sp.Symbol("x", real=True)
    assert sel.ModelMax(x, -sp.oo) == x          # identity absorbed
    assert sel.ModelMax(x, sp.oo) is sp.oo       # zero short-circuits
    assert sel.ModelMin(x, sp.oo) == x
    assert sel.ModelMin(x, -sp.oo) is -sp.oo


def test_an_ordering_sympy_can_decide_is_still_decided():
    """SymPy's lattice helpers dispatch on class identity (`cls == Max`, and the
    class object returned by `_is_connected`), so a naive subclass silently
    degrades; the helpers are routed through the stock class, and this returns
    `x`."""
    x = sp.Symbol("x", real=True)
    assert sel.ModelMax(x, x) == x
    assert sel.ModelMax(sp.Integer(2), sp.Integer(5)) == sp.Integer(5)
    assert sel.ModelMin(sp.Integer(2), sp.Integer(5)) == sp.Integer(2)
    assert sel.ModelMax(sp.Integer(2), sp.Integer(5), sp.Integer(3)) == sp.Integer(5)


def test_a_collapse_never_leaves_a_stock_selector_behind():
    """A stock node surviving inside the result would raise on the next
    substitution -- the exact failure this module exists to prevent."""
    a, b, _f, _Y = _bound_integrals()
    x = sp.Symbol("x", real=True)
    node = sel.ModelMin(sel.ModelMax(x, a), sel.ModelMax(x, b))
    for sub in sp.preorder_traversal(node):
        if isinstance(sub, (sp.Max, sp.Min)):
            assert isinstance(sub, sel._ModelSelector), sub


def test_it_is_a_max_or_a_min_to_every_consumer_that_asks():
    a, b, _f, _Y = _bound_integrals()
    assert isinstance(sel.ModelMax(a, b), sp.Max)
    assert not isinstance(sel.ModelMax(a, b), sp.Min)
    assert isinstance(sel.ModelMin(a, b), sp.Min)
    assert not isinstance(sel.ModelMin(a, b), sp.Max)


def test_display_is_an_ordinary_max_but_srepr_stays_honest():
    x, y = sp.Symbol("x", real=True), sp.Symbol("y", real=True)
    node = sel.ModelMax(x, y)
    assert sp.latex(node).startswith(r"\max")
    assert r"\modelmax" not in sp.latex(node)
    assert sp.sstr(node).startswith("Max(")
    assert "ModelMax" in sp.srepr(node)      # provenance still sees the class
