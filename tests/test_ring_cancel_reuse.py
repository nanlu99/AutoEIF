"""Exact fallback cancellation reuses its existing sparse ring, not its parse."""
from __future__ import annotations

import pytest
import sympy as sp
from sympy.polys import modulargcd, rings
from sympy.polys.domains import QQ, ZZ
from sympy.polys.polyerrors import PolynomialError

from autoeif.score_calculus._algebra import _raw_cancel


def _quotient(numerator, denominator):
    return sp.Mul(sp.expand(numerator), sp.Pow(sp.expand(denominator), -1, evaluate=False),
                  evaluate=False)


def _case(name, *, clear_rational=False):
    x, y = sp.symbols("x y")
    rational_num = sp.Rational(3, 2)*x + sp.Rational(5, 7)
    rational_den = -sp.Rational(2, 3)*x + sp.Rational(1, 5)
    # A shared multiple of 2, 7, 3 and 5 makes BOTH polynomials integral
    # without changing the rational function used by the exact-domain test.
    scale = 210 if clear_rational else 1
    return {
        "univariate": _quotient((x + 1)*(x + 2), (x + 1)*(x + 3)),
        "signed": _quotient(2*x**2 - 2, 1 - x),
        "monomials": _quotient(6*x**2, -9*x),
        "multivariate-denominator-monomial": _quotient(2*x**2 + 4*x*y, -6*x*y),
        "multivariate-numerator-monomial": _quotient(6*x*y, 4*x + 8*y),
        "rational": _quotient(scale*rational_num, scale*rational_den),
        "zero-numerator": _quotient(sp.S.Zero, x + 1),
    }[name]


@pytest.mark.parametrize("domain", [ZZ, QQ], ids=["ZZ", "QQ"])
@pytest.mark.parametrize("name", [
    "univariate", "signed", "monomials", "multivariate-denominator-monomial",
    "multivariate-numerator-monomial", "rational", "zero-numerator",
])
def test_exact_ring_reuse_matches_plain_structure_and_crossproduct(name, domain, monkeypatch):
    source = _case(name, clear_rational=(name == "rational" and domain == ZZ))
    if name == "rational" and domain == ZZ:
        original_num, original_den = _case(name).as_numer_denom()
        cleared_num, cleared_den = source.as_numer_denom()
        assert sp.expand(cleared_num*original_den - original_num*cleared_den) == 0
    expected = sp.cancel(source, _signsimp=False)
    original_sring, original_cancel = rings.sring, rings.PolyElement.cancel
    conversions, cancellations = [], []

    def converted(expressions, *args, **kwargs):
        # Use the actual converter; QQ explicitly exercises the exact field API.
        result = original_sring(expressions, *args, domain=domain, **kwargs)
        ring, (num, den) = result
        assert ring.domain == domain and ring.ngens > 0 and den
        assert all(isinstance(symbol, sp.Symbol) for symbol in ring.symbols)
        assert not (domain.is_ZZ and ring.ngens > 1 and len(num) > 1 and len(den) > 1)
        conversions.append(result)
        return result

    def cancelled(num, den):
        assert conversions and num is conversions[-1][1][0] and den is conversions[-1][1][1]
        cancellations.append((num, den))
        return original_cancel(num, den)

    def forbidden(*args, **kwargs):
        raise AssertionError("eligible exact fallback repeated generic cancellation/modular dispatch")

    monkeypatch.setattr(rings, "sring", converted)
    monkeypatch.setattr(rings.PolyElement, "cancel", cancelled)
    monkeypatch.setattr(sp, "cancel", forbidden)
    monkeypatch.setattr(modulargcd, "modgcd_multivariate", forbidden)
    actual = _raw_cancel(source)
    assert actual == expected
    assert len(conversions) == len(cancellations) == 1
    numerator, denominator = source.as_numer_denom()
    reduced_num, reduced_den = actual.as_numer_denom()
    assert sp.expand(numerator*reduced_den - reduced_num*denominator) == 0


@pytest.mark.parametrize("reason", ["inexact", "non-symbol", "no-generators", "zero-denominator"])
def test_ineligible_rings_still_delegate_original_expression(reason, monkeypatch):
    x = sp.Symbol("x")
    source = {
        "inexact": _quotient(sp.Float("0.5")*x + 1, x + 2),
        "non-symbol": _quotient(sp.sin(x) + 1, sp.sin(x) + 2),
        "no-generators": sp.Rational(3, 5),
        "zero-denominator": sp.Mul(x, sp.Pow(sp.S.Zero, -1, evaluate=False), evaluate=False),
    }[reason]
    ring, (num, den) = rings.sring(source.as_numer_denom())
    if reason == "inexact":
        assert not ring.domain.is_ZZ and not ring.domain.is_QQ
    elif reason == "non-symbol":
        assert any(not isinstance(symbol, sp.Symbol) for symbol in ring.symbols)
    elif reason == "no-generators":
        assert ring.ngens == 0
    else:
        assert ring.ngens > 0 and not den
    calls = []

    def plain_cancel(expression, **kwargs):
        assert expression is source and kwargs == {"_signsimp": False}
        calls.append(expression)
        return expression

    def forbidden(*args, **kwargs):
        raise AssertionError("ineligible ring selected exact cancellation")

    monkeypatch.setattr(sp, "cancel", plain_cancel)
    monkeypatch.setattr(rings.PolyElement, "cancel", forbidden)
    monkeypatch.setattr(modulargcd, "modgcd_multivariate", forbidden)
    assert _raw_cancel(source) is source
    assert calls == [source]


def test_conversion_failure_keeps_plain_fallback(monkeypatch):
    source = _case("univariate")
    calls = []

    def unrepresentable(*args, **kwargs):
        raise PolynomialError("deliberate conversion refusal")

    def plain_cancel(expression, **kwargs):
        assert expression is source and kwargs == {"_signsimp": False}
        calls.append(expression)
        return expression

    monkeypatch.setattr(rings, "sring", unrepresentable)
    monkeypatch.setattr(sp, "cancel", plain_cancel)
    assert _raw_cancel(source) is source
    assert calls == [source]


def test_nontrivial_multivariate_integer_modular_branch_is_unchanged(monkeypatch):
    x, y = sp.symbols("x y")
    source = _quotient((x + y)*(x + 1), (x + y)*(y + 2))
    expected = sp.cancel(source, _signsimp=False)
    original_modular = modulargcd.modgcd_multivariate
    calls = []

    def modular(num, den):
        calls.append((num, den))
        return original_modular(num, den)

    def forbidden(*args, **kwargs):
        raise AssertionError("existing modular branch selected another cancellation path")

    monkeypatch.setattr(modulargcd, "modgcd_multivariate", modular)
    monkeypatch.setattr(rings.PolyElement, "cancel", forbidden)
    monkeypatch.setattr(sp, "cancel", forbidden)
    assert _raw_cancel(source) == expected
    assert len(calls) == 1
