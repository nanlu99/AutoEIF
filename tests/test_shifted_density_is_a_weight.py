"""A density evaluated at a SHIFTED coordinate is a weight, not the measure.

Criterion
---------
The recogniser folds ``∫ g · ρ dv`` to ``E_ρ[g | ...]`` when ``ρ`` is a density
call whose bound positions are exactly the integration variables. A position of
``ρ`` that is neither bound nor the coordinate's own symbol is a LEVEL the
density is evaluated at -- ``f(Y', a*, L)`` -- and the fold conditions on it.
That reading is sound only when the level is genuinely fixed from the point of
view of the integral: free of every registered coordinate and of every
integration variable. ``f_{A,L}(A - δ, L)``, the shifted density of a modified
treatment policy, fails that test: conditioning ``A`` on ``A - δ`` is not an
event (SymPy reduces ``Eq(A, A - δ)`` to ``False`` for signed ``δ``), and the
call is the weight the integrand carries.

Member and near-miss
--------------------
* member (must NOT fold): ``∫∫ E[Y | A, L] f_{A,L}(A - δ, L) dA dL`` stays an
  integral, and no atom in the result carries a Boolean-constant condition;
* pure marginalisation still happens: ``∫ f(Y', A - δ, L) dY'`` is
  ``f_{A,L}(A - δ, L)``, because integrating the BOUND position out needs no
  conditioning;
* near-miss (must fold): the same density at a starred point,
  ``∫ Y' f(Y', a* + δ, l*) dY'``, conditions on ``A = a* + δ`` -- a level.

Consequence of folding anyway: a continuous shift would emit
``Expectation(Y, False)``, and nothing downstream would refuse it.
"""
from __future__ import annotations

import pytest
import sympy as sp

from autoeif import RV
from autoeif.identities.expectation_recognition import (
    recognise_expectations,
    recognise_expectations_peeling,
    unfold_iterated_expectations,
)
from autoeif.symbols import JOINT_DENSITY, MARGINAL_DENSITY, Expectation, Held, reset_registry


@pytest.fixture(autouse=True)
def _clean_registry():
    reset_registry()
    yield
    reset_registry()


def _world():
    Y = RV("Y", continuous=True)
    A = RV("A", continuous=True)
    L = RV("L", continuous=True)
    return Y.symbol(), A.symbol(), L.symbol()


def _has_boolean_condition(expr) -> bool:
    for atom in expr.atoms(sp.Function):
        if isinstance(atom, Expectation) and any(
                isinstance(c, sp.logic.boolalg.BooleanAtom) for c in atom.args[1:]):
            return True
    return False


def test_a_shifted_density_is_not_taken_as_the_measure():
    y, a, l = _world()
    delta = sp.Symbol("delta", positive=True)
    f_A_L = sp.Function("f_A_L")
    m = Expectation(y, a, l)                       # E[Y | A, L], a leaf atom
    integral = sp.Integral(m * f_A_L(a - delta, l), (a, -sp.oo, sp.oo), (l, -sp.oo, sp.oo))
    for rec in (recognise_expectations, recognise_expectations_peeling):
        out = rec(integral)
        assert not _has_boolean_condition(out), out
        # the shifted density is still there as a factor; nothing was
        # "conditioned on A = A - delta"
        assert out.has(f_A_L(a - delta, l)), out
        assert isinstance(out, sp.Integral), out


def test_a_shifted_density_still_marginalises_its_bound_position():
    y, a, l = _world()
    delta = sp.Symbol("delta", positive=True)
    yp = sp.Symbol("Yprime", real=True)
    integral = sp.Integral(JOINT_DENSITY(yp, a - delta, l), (yp, -sp.oo, sp.oo))
    out = recognise_expectations(integral)
    assert not isinstance(out, sp.Integral), out
    assert out.func.__name__ == "f_A_L", out
    assert out.args == (a - delta, l), out


def test_a_level_at_a_starred_point_still_conditions():
    y, a, l = _world()
    delta = sp.Symbol("delta", positive=True)
    a_star, l_star = sp.Symbol("A_star", real=True), sp.Symbol("L_star", real=True)
    yp = sp.Symbol("Yprime", real=True)
    integral = sp.Integral(yp * JOINT_DENSITY(yp, a_star + delta, l_star), (yp, -sp.oo, sp.oo))
    out = recognise_expectations(integral)
    exps = [x for x in out.atoms(sp.Function) if isinstance(x, Expectation)]
    assert exps, out
    conds = set().union(*(set(e.args[1:]) for e in exps))
    assert sp.Eq(a, a_star + delta) in conds, out
    assert not _has_boolean_condition(out)


def test_the_peel_respects_a_weight_too():
    # the continuous-shift shape, with the joint still carrying Y': the peel may integrate
    # Y' out (nothing else mentions it) but must not condition on A - delta
    y, a, l = _world()
    delta = sp.Symbol("delta", positive=True)
    yp = sp.Symbol("Yprime", real=True)
    m = Expectation(y, a, l)
    integral = sp.Integral(m * JOINT_DENSITY(yp, a - delta, l),
                           (yp, -sp.oo, sp.oo), (a, -sp.oo, sp.oo), (l, -sp.oo, sp.oo))
    out = recognise_expectations_peeling(integral)
    assert not _has_boolean_condition(out), out
    assert isinstance(out, sp.Integral), out
    assert not out.has(yp), out                    # Y' was marginalised
    assert out.has(sp.Function("f_A_L")(a - delta, l)), out


# ---------------------------------------------------------------------------
# the definitional unfold of ITERATED expectations (the comparator's level B)
# ---------------------------------------------------------------------------

def test_iterated_marginal_expectations_unfold_to_the_product_measure_integral():
    y, a, l = _world()
    m = Expectation(y, a, l)
    nested = Expectation(Expectation(m, Held(l)))       # E[ E[ m ; L held ] ]
    out = unfold_iterated_expectations(nested)
    f_A, f_L = MARGINAL_DENSITY[a], MARGINAL_DENSITY[l]
    expected = sp.Integral(m * f_A(a) * f_L(l), (a, -sp.oo, sp.oo), (l, -sp.oo, sp.oo))
    assert out == expected, out
    # and it prints byte-identically, which is what a notation map keys on
    assert str(out) == str(expected)


def test_a_leaf_conditional_mean_is_left_alone():
    y, a, l = _world()
    m = Expectation(y, a, l)
    assert unfold_iterated_expectations(m) == m
    # even inside ordinary algebra
    expr = 3 * m + sp.Symbol("Y_star", real=True)
    assert unfold_iterated_expectations(expr) == expr


def test_an_iterated_expectation_at_a_level_unfolds_against_the_marginal_at_that_level():
    y, a, l = _world()
    l_star = sp.Symbol("L_star", real=True)
    inner = Expectation(y, a, sp.Eq(l, l_star))         # E[Y | A, L = l*]
    outer = Expectation(inner)                          # E_A[ . ]
    out = unfold_iterated_expectations(outer)
    f_A = MARGINAL_DENSITY[a]
    assert out == sp.Integral(inner * f_A(a), (a, -sp.oo, sp.oo)), out
