"""Soundness tests for the DSL lowering and the conditional-moment identities: an
unrepresentable condition, a target with a free coordinate, `over` combined with
`given` and an expression conditioner are each refused or lowered to a
verified-correct value, never released as a wrong target or an unsound zeroing.
"""
from fractions import Fraction as F

import pytest
import sympy as sp

import autoeif
from autoeif import RV, E, Estimand
from autoeif._pipeline.compiler import lower
from autoeif.identities import ModelIdentity
from autoeif.symbols import reset_registry

REFUSAL = (ValueError, NotImplementedError, TypeError)


def _rvs(*names):
    reset_registry()
    rvs = [RV(n, continuous=False) for n in names]
    return rvs, [r.symbol() for r in rvs]


# A condition that cannot be represented must never be dropped.
@pytest.mark.parametrize("make", [
    lambda y, a, z: sp.Eq(a + z, 1),
    lambda y, a, z: sp.And(a >= 1, z >= 1),
    lambda y, a, z: 2 * a,
    lambda y, a, z: (a == 1),                      # Python bool, not sp.Eq
])
def test_unrepresentable_condition_is_refused_not_dropped(make):
    _, (y, a, z) = _rvs("Y", "A", "Z")
    with pytest.raises(REFUSAL):
        lower(E(y, given=(make(y, a, z),)))


def test_contradictory_equalities_are_refused():
    _, (y, a, z) = _rvs("Y", "A", "Z")
    with pytest.raises(REFUSAL):
        lower(E(y, given=(sp.Eq(a, 1), sp.Eq(a, 0))))


def test_representable_conditions_still_lower():
    _, (y, a, z) = _rvs("Y", "A", "Z")
    assert lower(E(y, given=(sp.Eq(a, 1), z))).has(sp.Integral)
    assert lower(E(y, given=(a >= 1,))).has(sp.Integral)
    assert lower(E(y, given=(sp.Eq(a, 1), sp.Eq(a, 1)))).has(sp.Integral)


# Lowering keeps nested open forms; the top-level closedness helper refuses.
def test_closed_target_helper_refuses_free_coordinate_only():
    (Y, A, Z), (y, a, z) = _rvs("Y", "A", "Z")
    from autoeif._pipeline.compiler import check_closed_target
    with pytest.raises(REFUSAL):
        check_closed_target(lower(E(y * z, over=(Z,))))
    with pytest.raises(REFUSAL):
        check_closed_target(lower(y))
    check_closed_target(lower(E(E(y, given=(z,)), over=(Z,))))


# derive() must refuse targets that are not functionals of P (Estimand(Y);
# E(Y*Z, over=Z) with a free Y).
@pytest.mark.parametrize("make", [
    lambda y, z, Z: y,
    lambda y, z, Z: E(y * z, over=(Z,)),
])
def test_derive_refuses_a_target_with_a_free_coordinate(make):
    (Y, A, Z), (y, a, z) = _rvs("Y", "A", "Z")
    with pytest.raises(REFUSAL):
        autoeif.derive(Estimand(make(y, z, Z)))


def test_derive_still_accepts_a_closed_nested_target():
    (Y, A, Z), (y, a, z) = _rvs("Y", "A", "Z")
    result = autoeif.derive(Estimand(E(E(y, given=(z,)), over=(Z,))))
    assert not (result.lowered.free_symbols & {y, a, z})


# over combined with given has no documented meaning (the joint E[Z 1{A=1}] is
# not E[Z | A=1]): refuse.
def test_over_with_given_is_refused():
    (Y, A, Z), (y, a, z) = _rvs("Y", "A", "Z")
    with pytest.raises(REFUSAL):
        lower(E(z, given=(sp.Eq(a, 1),), over=(Z,)))
    with pytest.raises(REFUSAL):
        lower(E(Y | (sp.Eq(a, 1), z), over=(Z,)))


# E[Y | X1+X2] = 0 implies nothing about E[Y X1].
def test_expression_conditioner_does_not_zero_cofactor_of_a_coordinate():
    _, (x1, x2, y) = _rvs("X1", "X2", "Y")
    pmf = {(0, 0, -1): F(1, 8), (0, 0, 1): F(1, 8), (1, 1, -1): F(1, 8),
           (1, 1, 1): F(1, 8), (1, 0, 1): F(2, 8), (0, 1, -1): F(2, 8)}
    for s in (0, 1, 2):   # the law satisfies the declaration
        assert sum(p * yy for (u, v, yy), p in pmf.items() if u + v == s) == 0
    assert sum(p * yy * u for (u, v, yy), p in pmf.items()) == F(1, 4)
    try:
        ident = ModelIdentity.conditional_moment_zero(
            residual=y, conditioner=x1 + x2, description="E[Y | X1+X2] = 0")
    except REFUSAL:
        return
    try:
        raw = autoeif.derive(Estimand(E(y * x1)), identities=[ident]).raw
    except Exception:
        return
    env = lambda u, v, yy: {sp.Symbol("X1_star", real=True): u,
                            sp.Symbol("X2_star", real=True): v,
                            sp.Symbol("Y_star", real=True): yy}
    assert sum(p * raw.subs(env(*pt)) for pt, p in pmf.items()) == 0


def test_bare_symbol_conditioner_identity_still_zeroes():
    _, (x, y) = _rvs("X", "Y")
    ident = ModelIdentity.conditional_moment_zero(residual=y, conditioner=x)
    from autoeif.symbols import JOINT_DENSITY, all_rvs
    rvs = all_rvs()
    integral = sp.Integral(y * x * JOINT_DENSITY(*rvs), *[(v, -sp.oo, sp.oo) for v in rvs])
    assert ident.apply(integral) == 0
