import sympy as sp

from autoeif import RV, E
from autoeif._pipeline.compiler import lower
from autoeif.symbols import JOINT_DENSITY


def test_lower_simple_expectation_over_var():
    Y = RV("Y", continuous=True)
    expr = lower(E(Y.symbol(), over=(Y,)))
    assert isinstance(expr, sp.Integral)
    Yv = Y.symbol()
    assert expr.limits == ((Yv, -sp.oo, sp.oo),)
    assert expr.function == Yv * JOINT_DENSITY(Yv)


def test_lower_conditional_expectation_R_eq_1():
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    inner = E(Y | (sp.Eq(R.symbol(), 1), Z.symbol()))
    expr = lower(inner)
    assert isinstance(expr, sp.Integral)
    integrand = expr.function
    # Numerator: Y * f(Y, 1, Z); denominator: marginal over (Y) of f(Y, 1, Z)
    assert any(
        isinstance(node, sp.Function)
        and node.func is JOINT_DENSITY
        and 1 in tuple(node.args)
        for node in sp.preorder_traversal(integrand)
    )


def test_lower_nested_aipw_estimand():
    Y = RV("Y", continuous=True)
    R = RV("R", continuous=False)
    Z = RV("Z", continuous=True)
    psi_expr = E(E(Y | (sp.Eq(R.symbol(), 1), Z.symbol())), over=(Z,))
    expr = lower(psi_expr)
    assert isinstance(expr, sp.Integral)
    # Outer integration is over Z.
    assert expr.limits[0][0] == Z.symbol()
    f_calls = [
        node
        for node in sp.preorder_traversal(expr)
        if isinstance(node, sp.Function) and node.func is JOINT_DENSITY
    ]
    assert any(1 in tuple(call.args) for call in f_calls)


def test_lower_E_over_population_mean():
    Y = RV("Y", continuous=True)
    expr = lower(E(Y.symbol()))
    assert isinstance(expr, sp.Integral)
    assert expr.function == Y.symbol() * JOINT_DENSITY(Y.symbol())
