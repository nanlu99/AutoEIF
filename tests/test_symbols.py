import pytest
import sympy as sp

from autoeif.symbols import (
    JOINT_DENSITY,
    PERTURB_T,
    all_rvs,
    get_star,
    register_rv,
)


def test_joint_density_is_undefined_function():
    assert isinstance(JOINT_DENSITY, sp.core.function.UndefinedFunction)
    assert JOINT_DENSITY.__name__ == "f"


def test_perturb_t_is_a_symbol():
    assert isinstance(PERTURB_T, sp.Symbol)
    assert PERTURB_T.name == "t"


def test_register_rv_creates_symbol_and_star():
    Y = register_rv("Y", continuous=True)
    assert isinstance(Y, sp.Symbol) and Y.name == "Y"
    Ys = get_star(Y)
    assert isinstance(Ys, sp.Symbol) and Ys.name == "Y_star"


def test_all_rvs_returns_registered_in_insertion_order():
    Y = register_rv("Y", continuous=True)
    R = register_rv("R", continuous=False)
    Z = register_rv("Z", continuous=True)
    assert all_rvs() == (Y, R, Z)


def test_register_rv_is_idempotent():
    Y = register_rv("Y", continuous=True)
    Y2 = register_rv("Y", continuous=True)
    assert Y is Y2 or Y == Y2


def test_register_rv_rejects_star_suffix():
    with pytest.raises(ValueError, match="_star"):
        register_rv("Y_star", continuous=True)


def test_expr_cache_memoises():
    from autoeif._cache import expr_cache
    calls = []

    @expr_cache()
    def f(expr):
        calls.append(expr)
        return expr * 2

    x = sp.Symbol("x")
    assert f(x) == 2 * x
    assert f(x) == 2 * x
    assert len(calls) == 1
