"""Exact raw cancellation preserves semantics, domains and plain-cancel identities."""
import random

import pytest
import sympy as sp
from sympy.polys import modulargcd, rings
from sympy.polys.polyerrors import PolynomialError

from autoeif.score_calculus._algebra import _raw_cancel, raw_ring_normalise


def _fraction(scale=sp.S.One, sign=1):
    a, b, c = sp.symbols("a b c")
    numerator = sp.expand(scale * (a + b) * (a * c + c + 1))
    denominator = sp.expand(sign * (a + b) * (b * c + 1))
    return sp.Mul(numerator, sp.Pow(denominator, -1), evaluate=False)


@pytest.mark.parametrize("seed", [0, 1, 42])
@pytest.mark.parametrize("scale,sign", [(sp.S.One, 1), (sp.Rational(3, 5), -1)])
def test_modular_cancellation_matches_exact_plain_cancel_normal_form(seed, scale, sign):
    source = _fraction(scale, sign)
    expected = sp.cancel(sp.expand(sp.together(source)), _signsimp=False)
    state = random.getstate()
    try:
        random.seed(seed)
        assert _raw_cancel(source) == expected
        assert raw_ring_normalise(source) == expected
    finally:
        random.setstate(state)


def test_wrong_modular_cofactors_are_not_silently_accepted(monkeypatch):
    def wrong(num, den):
        return num.ring.one, num + num.ring.one, den

    monkeypatch.setattr(modulargcd, "modgcd_multivariate", wrong)
    with pytest.raises(ArithmeticError, match="exact cofactor reconstruction"):
        _raw_cancel(_fraction())


def test_selected_modular_failure_does_not_fall_back_to_an_unchecked_result(monkeypatch):
    def unavailable(*args):
        raise RuntimeError("deliberate modular backend failure")

    monkeypatch.setattr(modulargcd, "modgcd_multivariate", unavailable)
    with pytest.raises(RuntimeError, match="deliberate modular backend failure"):
        _raw_cancel(_fraction())


def test_noninteger_domain_delegates_unchanged_to_plain_cancel(monkeypatch):
    a, b = sp.symbols("a b")
    source = (sp.Float("0.5") * a + b) / (a - b)
    ring, _ = rings.sring(source.as_numer_denom())
    assert not ring.domain.is_ZZ
    calls = []

    def plain_cancel(expression, **kwargs):
        assert expression is source and kwargs == {"_signsimp": False}
        calls.append(expression)
        return expression

    def forbidden(*args):
        raise AssertionError("noninteger domain entered integer modular GCD")

    monkeypatch.setattr(sp, "cancel", plain_cancel)
    monkeypatch.setattr(modulargcd, "modgcd_multivariate", forbidden)
    assert _raw_cancel(source) is source
    assert calls == [source]


def test_polynomial_conversion_failure_only_delegates_to_plain_cancel(monkeypatch):
    source = _fraction()
    calls = []

    def unrepresentable(*args):
        raise PolynomialError("deliberate conversion failure")

    def plain_cancel(expression, **kwargs):
        assert expression is source and kwargs == {"_signsimp": False}
        calls.append(expression)
        return expression

    monkeypatch.setattr(rings, "sring", unrepresentable)
    monkeypatch.setattr(sp, "cancel", plain_cancel)
    assert _raw_cancel(source) is source
    assert calls == [source]


@pytest.mark.parametrize("source", [sp.S.Zero, sp.Rational(3, 5),
                                   (sp.Symbol("a") ** 2 - 1) / (sp.Symbol("a") - 1),
                                   (sp.Symbol("a") + sp.Symbol("b")) / sp.Symbol("b")])
def test_trivial_univariate_and_monomial_cases_keep_plain_route(source, monkeypatch):
    def forbidden(*args):
        raise AssertionError("plain/trivial case entered multivariate modular GCD")

    monkeypatch.setattr(modulargcd, "modgcd_multivariate", forbidden)
    assert _raw_cancel(source) == sp.cancel(source, _signsimp=False)


def test_modular_path_keeps_complete_integral_atoms_and_free_scopes(monkeypatch):
    x, held = sp.symbols("x held")
    p, q = sp.Function("p"), sp.Function("q")
    one = sp.Integral(p(x) * (x - held), (x, 0, 1))
    two = sp.Integral(q(x) * (x - held), (x, 0, 2))
    three = sp.Integral(p(x) * x, (x, 0, 2))
    a, b, c = sp.symbols("a b c")
    source = _fraction().xreplace({a: one, b: two, c: three})
    expected = (one * three + three + 1) / (two * three + 1)

    def forbidden(*args, **kwargs):
        raise AssertionError("raw cancellation evaluated an integral")

    monkeypatch.setattr(sp.Integral, "doit", forbidden)
    monkeypatch.setattr(sp.Integral, "evalf", forbidden)
    actual = raw_ring_normalise(source)
    assert actual == expected
    assert actual.free_symbols == source.free_symbols == {held}
    assert all(any(atom is original for original in (one, two, three))
               for atom in actual.atoms(sp.Integral))
