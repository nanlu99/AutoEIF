"""General cancellation controls; no benchmark-item identifiers or answers."""
from concurrent.futures import ThreadPoolExecutor

import pytest
import sympy as sp

from autoeif import RV
from autoeif.identities import expectation_recognition as er
from autoeif.identities.expectation_recognition import _cancel_commutative_parts
from autoeif.symbols import Expectation, Held


def _expressions():
    x, y, z = sp.symbols("x y z")
    a, b = sp.symbols("a b", commutative=False)
    density = sp.Function("density")
    event = Expectation(y, sp.Eq(x, 1), Held(z))
    nested = Expectation(event / (x + z), sp.Eq(x, 0))
    integral = sp.Integral(density(x, y), (y, 0, 1))
    ratio = (x**2 - y**2) / (x - y)
    return [
        sp.S.Zero, sp.Rational(2, 3), ratio,
        ratio * a, ratio * a * b, a * b - b * a,
        ratio * (a + b) / (x + z),
        (a / (x + y) + b / (x - y)) / (x + z),
        event * ratio, nested * ratio,
        (event + nested) * (integral + x) / (x + y),
        sp.Piecewise((ratio * a, x > 0), (ratio * b, True)),
        sp.sqrt(2) * (x**2 - 1) * event / (x - 1),
    ]


@pytest.mark.parametrize("expr", _expressions())
def test_matches_sympy_cancel_normal_form(expr):
    combined = sp.together(expr)
    expected = sp.cancel(combined)
    actual = _cancel_commutative_parts(combined)
    assert sp.srepr(actual) == sp.srepr(expected)


def test_skips_discarded_polynomial_expansion(monkeypatch):
    a, b = sp.symbols("a b", commutative=False)
    expr = a + b
    original = sp.Expr.expand

    def reject_discarded_expansion(self, *args, **kwargs):
        if self == expr:
            raise RuntimeError("expanding a known noncommutative sum")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(sp.Expr, "expand", reject_discarded_expansion)
    # The control establishes that ordinary cancel attempts the discarded work.
    with pytest.raises(RuntimeError, match="known noncommutative"):
        sp.cancel(expr)
    assert _cancel_commutative_parts(expr) == expr


def test_noncommuting_order_and_exact_cancellation_are_preserved():
    x, y = sp.symbols("x y")
    a, b = sp.symbols("a b", commutative=False)
    expr = ((x**2 - y**2) / (x - y)) * (a * b - b * a)
    actual = _cancel_commutative_parts(expr)
    assert sp.expand(actual - (x + y) * (a * b - b * a)) == 0
    assert actual != 0  # Never impose scalar commutativity on arbitrary inputs.


def test_expansion_can_remove_noncommutative_terms_without_changing_value():
    a, b = sp.symbols("a b", commutative=False)
    expr = (a + b) * (a - b) - a**2 + a*b - b*a + b**2
    assert sp.cancel(expr) == 0
    assert sp.expand(_cancel_commutative_parts(expr)) == 0


def test_reentrant_calls_leave_sympy_and_event_bindings_unchanged():
    expressions = _expressions()
    original = sp.cancel
    expected = [sp.srepr(sp.cancel(expr)) for expr in expressions]
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = list(pool.map(_cancel_commutative_parts, expressions * 2))
    assert [sp.srepr(expr) for expr in actual] == expected * 2
    assert sp.cancel is original


def test_deadline_is_not_cached_or_swallowed(monkeypatch):
    class Deadline(BaseException):
        pass

    original = sp.cancel

    def interrupted(*args, **kwargs):
        raise Deadline

    monkeypatch.setattr(sp, "cancel", interrupted)
    with pytest.raises(Deadline):
        _cancel_commutative_parts(sp.Symbol("x"))
    monkeypatch.setattr(sp, "cancel", original)
    assert _cancel_commutative_parts(sp.Symbol("x")) == sp.Symbol("x")


@pytest.mark.parametrize("dimension,power", [(3, 3), (5, 2)])
def test_event_functionals_through_recognizer(monkeypatch, dimension, power):
    coords = [RV(f"cancellation_coord_{i}").symbol() for i in range(dimension)]
    x, y = coords[:2]
    p = sp.Symbol("cancellation_scale", positive=True)
    body = sum((i + 1) * c**power for i, c in enumerate(coords))
    event = Expectation(body, sp.Eq(x, p), Held(y))
    other = Expectation(body + y, sp.Eq(x, 2*p), Held(y))
    # The original rational expression requires p != 2 (p + 3 > 0).
    expr = ((p**3 - 8)/(p-2)) * (event + p*other) / (p+3)
    original = er._cancel_commutative_parts
    calls = []

    def observed(node):
        calls.append(node)
        return original(node)

    with monkeypatch.context() as m:
        m.setattr(er, "_cancel_commutative_parts", observed)
        actual = er.recognise_expectations(expr)
    assert calls and calls[0].is_commutative is False
    with monkeypatch.context() as m:
        m.setattr(er, "_cancel_commutative_parts", sp.cancel)
        oracle = er.recognise_expectations(expr)
    assert sp.expand(actual - oracle) == 0
    assert actual.atoms(Expectation) == oracle.atoms(Expectation)
    assert actual.has(event, other)
    # Detect changed event levels, erased Held bindings and added constants.
    assert actual.xreplace({event: Expectation(body, sp.Eq(x, 3*p), Held(y))}) != actual
    assert actual.xreplace({event: Expectation(body, sp.Eq(x, p))}) != actual
    assert sp.expand(actual - oracle - 1) != 0


@pytest.mark.parametrize("power", [1, 2, 3, 4])
def test_ordered_word_differential_control(power):
    x = sp.Symbol("cancellation_x", positive=True)
    a, b, c = sp.symbols("cancellation_a cancellation_b cancellation_c", commutative=False)
    # The original ratio requires x != 1 (x + 2 > 0).
    ratio = (x**(power+1) - 1)/(x-1)
    expr = ratio*(a*b*c - c*b*a) + (a+b)*(b+c)/(x+2)
    actual = er.recognise_expectations(expr)
    oracle = sp.cancel(sp.together(expr))
    assert sp.expand(actual - oracle) == 0
    mutant = ratio*(a*b*c - a*b*c) + (a+b)*(b+c)/(x+2)
    assert sp.expand(actual - mutant) != 0
