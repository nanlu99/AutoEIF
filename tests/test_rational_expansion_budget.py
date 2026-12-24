"""Exact, structural work deferral in the expectation recogniser."""
from concurrent.futures import ThreadPoolExecutor

import pytest
import sympy as sp

from autoeif.identities import expectation_recognition as er
from autoeif.symbols import Expectation


@pytest.mark.parametrize("power", [1, 2, 3, 4])
def test_small_normal_form_is_byte_identical(power):
    x, y, z = sp.symbols("x y z")
    f = sp.Function("density")
    expr = (x + y) ** power / (f(z) * (x - y)) + y / f(z)
    old = sp.cancel(sp.together(expr))
    assert sp.srepr(er._simplify_partial_density_ratios(expr)) == sp.srepr(old)


def test_tractable_collected_polynomial_keeps_existing_normal_form():
    # An uncollected estimate can greatly exceed the eventual polynomial.
    # Avoid premature deferral that pushes normalization into later passes.
    x, y = sp.symbols("x y")
    expr = (x + y) ** 20 / (x - y)
    old = sp.cancel(sp.together(expr))
    assert old != expr  # This control has far more uncollected terms than a 4096-term budget but is
    # tractable once collected.
    assert er._simplify_partial_density_ratios(expr) == old


def test_large_product_is_retained_without_calling_cancel(monkeypatch, caplog):
    pairs = [sp.symbols(f"u{i} v{i}") for i in range(24)]
    z = sp.Symbol("z")
    expr = sp.Mul(*(a + b for a, b in pairs)) / (z + 1)

    def forbidden(*args, **kwargs):
        pytest.fail("global polynomial cancellation must be deferred")

    monkeypatch.setattr(sp, "cancel", forbidden)
    with caplog.at_level("INFO", logger=er.__name__):
        result = er._simplify_partial_density_ratios(expr)
    assert result is expr
    assert "retaining exact factored input" in caplog.text
    assert er._simplify_partial_density_ratios(result) is expr


def test_denominator_and_binding_scopes_are_preserved(monkeypatch):
    x, y, t = sp.symbols("x y t")
    integral = sp.Integral((t + x) ** 4, (t, 0, 1))
    expectation = Expectation(y, sp.Eq(x, 1))
    expr = (integral + expectation) / (x + y) ** 5
    monkeypatch.setattr(er, "_CANCEL_EXPANSION_LIMIT", 8)
    assert er._simplify_partial_density_ratios(expr) is expr
    assert expr.has(integral, expectation)


@pytest.mark.parametrize("power", [4, 5, 6])
def test_deferred_result_agrees_with_exact_small_oracle(monkeypatch, power):
    x, y, z = sp.symbols("x y z")
    expr = ((x + y) ** power + z * (x + y)) / (x + y)
    oracle = sp.cancel(sp.together(expr))
    monkeypatch.setattr(er, "_CANCEL_EXPANSION_LIMIT", 8)
    result = er._simplify_partial_density_ratios(expr)
    assert result is expr
    assert sp.cancel(result - oracle) == 0
    for values in [(1, 2, 3), (-2, 5, 7), (sp.Rational(1, 3), 2, -1)]:
        subs = dict(zip((x, y, z), values))
        assert result.subs(subs) == oracle.subs(subs)


def test_estimate_saturates_without_expanding_or_large_integer_power():
    x, y, z = sp.symbols("x y z")
    assert er._expansion_terms((x + y) * (z + 1), 4) == 4
    assert er._expansion_terms((x + y) ** 1000000, 4096) == 4097
    assert er._expansion_terms(sp.Integral((x + y) ** 20, x), 4096) == 4097


def test_cache_is_call_local_and_reentrant():
    x, y = sp.symbols("x y")
    expr = (x + y) ** 10
    limits = [7, 4096, 31, 1024] * 8
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda limit: er._expansion_terms(expr, limit), limits))
    assert results == [min(limit + 1, 1024) for limit in limits]


def test_interrupt_propagates(monkeypatch):
    class Deadline(BaseException):
        pass

    def interrupted(*args, **kwargs):
        raise Deadline

    monkeypatch.setattr(sp, "cancel", interrupted)
    with pytest.raises(Deadline):
        er._simplify_partial_density_ratios(sp.Symbol("x"))
