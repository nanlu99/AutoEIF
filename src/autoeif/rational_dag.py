"""Bounded exact rational arithmetic on a shared expression DAG.

This is CAS arithmetic outside the Lean kernel, not a Lean certificate. No point
evaluation, randomness, floating arithmetic, or statistical identities are used.
Soundness scope: every atom is treated as an algebraically independent
indeterminate over QQ, so an equality decided here is an identity of rational
functions and holds wherever both sides are defined; a nonzero difference says
nothing about equality under relations among the atoms. Exceeding a resource
bound (:class:`RationalDAGLimits`) raises :class:`RationalDAGLimit` and decides
nothing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import sympy as sp
from sympy.polys.domains import QQ
from sympy.polys.fields import field


class RationalDAGLimit(ValueError):
    """No equality was established within the supported grammar/work bounds."""


@dataclass(frozen=True)
class RationalDAGLimits:
    """Resource bounds; exceeding any one raises :class:`RationalDAGLimit`.

    ``nodes`` unique memoised nodes, ``generators`` indeterminates, ``terms``,
    ``degree`` and ``coefficient_bits`` of every reduced numerator/denominator,
    ``products`` cumulative term pairs multiplied (charged before each sparse
    product), ``power`` the largest integer exponent expanded.
    """
    nodes: int = 20_000
    generators: int = 128
    terms: int = 4096
    degree: int = 64
    coefficient_bits: int = 4096
    products: int = 2_000_000
    power: int = 16


class RationalDAG:
    """Memoise reduced QQ rational functions at every arithmetic node.

    All symbols are algebraically independent. ``stop`` is checked before and
    after each field operation; product work is bounded before multiplication,
    and term/degree/coefficient sizes after reduction. A limit raises, never
    returns a probabilistic verdict.
    Instances may be shared across support cases with the same atom alphabet.
    """

    def __init__(self, symbols: Iterable[sp.Symbol], *,
                 limits: RationalDAGLimits = RationalDAGLimits(),
                 stop: Callable[[], bool] = lambda: False):
        symbols = tuple(symbols)
        if len(symbols) > limits.generators:
            raise RationalDAGLimit("generator limit")
        self.limits, self.stop = limits, stop
        # A dummy generator also handles a constant-only comparison.
        self.field, *gens = field(symbols or (sp.Dummy("constant_ring"),), QQ)
        self.symbols = dict(zip(symbols, gens))
        self.memo: dict[sp.Basic, object] = {}
        self.products = 0
        self.operations = 0
        self.max_terms = 0

    def check(self):
        if self.stop():
            raise RationalDAGLimit("deadline")

    def _poly(self, p):
        self.max_terms = max(self.max_terms, len(p))
        if len(p) > self.limits.terms:
            raise RationalDAGLimit("polynomial term limit")
        for monomial, coefficient in p.items():
            if sum(monomial) > self.limits.degree:
                raise RationalDAGLimit("polynomial degree limit")
            if (int(coefficient.numerator).bit_length() > self.limits.coefficient_bits
                    or int(coefficient.denominator).bit_length() > self.limits.coefficient_bits):
                raise RationalDAGLimit("coefficient size limit")

    def _binary(self, a, b, add=False):
        self.check()
        if not a or not b:
            return (a or b) if add else self.field.zero
        if add:
            # Use the LCM, not the product, of denominators. In particular,
            # repeated conditional layers usually have identical denominators.
            _, adiv, bdiv = a.denom.cofactors(b.denom)
            pairs = [(a.numer, bdiv), (b.numer, adiv), (a.denom, bdiv)]
        else:
            # Cancel across factors BEFORE multiplying the sparse polynomials.
            an, bd = a.numer.cancel(b.denom)
            bn, ad = b.numer.cancel(a.denom)
            pairs = [(an, bn), (ad, bd)]
        self.check()
        # The work of the sparse products below (term pairs) is charged BEFORE
        # they run, so one oversized product is refused instead of attempted.
        # The sizes of the reduced results are bounded after (``_poly``).
        work = sum(len(p) * len(q) for p, q in pairs)
        self.products += work
        if self.products > self.limits.products:
            raise RationalDAGLimit("cumulative multiplication limit")
        if add:
            result = self.field.new(a.numer*bdiv + b.numer*adiv, a.denom*bdiv)
        else:
            result = self.field.new(an*bn, ad*bd)
        self.operations += 1
        self.check()
        self._poly(result.numer)
        self._poly(result.denom)
        return result

    def convert(self, expr):
        self.check()
        if expr in self.memo:
            return self.memo[expr]
        if len(self.memo) >= self.limits.nodes:
            raise RationalDAGLimit("DAG node limit")
        if expr.is_Rational:
            result = self.field(QQ(int(expr.p), int(expr.q)))
        elif expr.is_Symbol:
            if expr not in self.symbols:
                raise RationalDAGLimit("undeclared generator")
            result = self.symbols[expr]
        elif expr.is_Add or expr.is_Mul:
            # A balanced reduction keeps a large expanded polynomial's work
            # near n log(n), instead of repeatedly copying its growing prefix.
            values = [self.convert(arg) for arg in expr.args]
            while len(values) > 1:
                values = [self._binary(values[i], values[i+1], add=expr.is_Add)
                          if i+1 < len(values) else values[i]
                          for i in range(0, len(values), 2)]
            result = values[0]
        elif expr.is_Pow and expr.exp.is_Integer:
            exponent = int(expr.exp)
            if abs(exponent) > self.limits.power:
                raise RationalDAGLimit("integer power limit")
            base = self.convert(expr.base)
            if exponent < 0:
                if not base:
                    raise RationalDAGLimit("zero denominator")
                base, exponent = 1 / base, -exponent
            result = self.field.one
            for _ in range(exponent):
                result = self._binary(result, base)
        else:
            raise RationalDAGLimit("outside exact rational grammar")
        self._poly(result.numer)
        self._poly(result.denom)
        if len(self.memo) >= self.limits.nodes:
            raise RationalDAGLimit("DAG node limit")
        self.memo[expr] = result
        return result

    def equal(self, left, right) -> bool:
        """``left - right`` is the zero rational function.

        Decided on the difference, through the same bounded field addition:
        a fraction is zero iff its numerator is the zero polynomial, which
        does not rely on the uniqueness of normalised denominators.
        """
        a, b = self.convert(left), self.convert(right)
        self.check()
        if a == b:   # identical representations are equal elements
            return True
        return not self._binary(a, -b, add=True).numer


def dag_xreplace(expr: sp.Basic, rule: dict, memo: dict) -> sp.Basic:
    """Exact xreplace with one visit per shared node (caller owns the cache)."""
    if expr in rule:
        return rule[expr]
    if expr in memo:
        return memo[expr]
    args = tuple(dag_xreplace(a, rule, memo) for a in expr.args)
    result = expr if args == expr.args else expr.func(*args)
    memo[expr] = result
    return result
