"""Symbolic (not Lean-proved) normalization of raw counting IR to selected conditional IR.

This is a symbolic step that Lean does not check (``docs/trust-model.md``): it relates the actual retained
raw compiler IR to an expression over the selected source's conditional
moments. Lean does not prove this equality. Lean receives only the normalized
expression and must still prove centering, the a.e. identities with the source
gradient, and every literal centering integral.

Supported family (driven by constructors and binding metadata only)
--------------------------------------------------------------------
Every :class:`RawDensity` must be the one current-law joint density ``f`` over
exactly the selected observation coordinates, each declared DISCRETE, with a
counting reference measure. A law with a density against counting measure is
purely atomic with countable support; nothing here assumes the support of any
numerical fixture. Under that declared model the normalization uses only:

* ``Σ_y f(y, a, w) = P(X=a, Z=w)``, ``Σ_y y f(y, a, w) = E[1{X=a} Y; Z=w]``
  and ``Σ_x Σ_y f(y, x, w) = P(Z=w)`` (marginalization of a counting density);
* ``P(X=a, Z=w) = P(Z=w) D_a(w)`` and ``E[1{X=a} Y; Z=w] = P(Z=w) A_a(w)``,
  with ``D_a = E_P[1{X=a} | σ(Z)]`` and ``A_a = E_P[1{X=a} Y | σ(Z)]`` read at
  an atom of positive mass (elementary conditional probability on atoms);
* ``Σ_z P(Z=z) h(z) = E_P[h(Z)]`` for the counting sum over ``Z``;
* linearity of absolutely convergent sums and field algebra under the
  recorded nonzero denominators.

Anything else -- a Lebesgue coordinate, a bounded or finite integration
domain, a second density head, a fixed law, a coordinate outside the source,
a level without a selected leaf, an integrand that is not exactly linear in
the redrawn ``P(Z=z)``, or an observation-level quantity that does not cancel
``P(Z=Z*)`` -- is refused. A refusal is a missing interpretation, never a
mathematical verdict about the candidate.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import sympy as sp

from ..density_binding import JOINT, DensityBinding
from ..ir import (
    Add,
    Const,
    Expectation,
    Indicator,
    IRNode,
    Mul,
    Obs,
    Pow,
    RawBound,
    RawDensity,
    RawIntegral,
    candidate_hash,
)
from .selected_target_codegen import (
    SelectedBindings,
    SelectedProgram,
    SelectedSource,
    SelectedSourceUnsupported,
)

#: Version of the rule set below. Bump on any semantic change.
NORMALIZATION_VERSION = "selected-counting-raw-v1"

RULES = (
    "counting marginalization over the outcome: Σ_y f(y,a,w) = P(X=a,Z=w); "
    "Σ_y y·f(y,a,w) = E[1{X=a}Y; Z=w]",
    "counting marginalization over the selected coordinate: Σ_x Σ_y f(y,x,w) = P(Z=w)",
    "atom factorization: P(X=a,Z=w) = P(Z=w)·E[1{X=a}|σ(Z)](w), "
    "E[1{X=a}Y; Z=w] = P(Z=w)·E[1{X=a}Y|σ(Z)](w)",
    "outer counting sum: Σ_z P(Z=z)·h(z) = E_P[h(Z)]",
    "linearity and field algebra (expand/cancel) under recorded nonzero denominators",
)

CONDITIONS = (
    "Every coordinate of the joint density is declared discrete with a counting "
    "reference measure, so the law is purely atomic with countable support. "
    "No finite support or fixture support is assumed.",
    "P(Z = Z*) > 0 at the observation (an atom of positive mass, P-almost surely) "
    "and E_P[1{X=a}|σ(Z)] is nonzero wherever it divides.",
    "Each raw counting sum is absolutely convergent, as recorded on every raw "
    "integral node; splitting a sum of such terms uses this convergence.",
)


@dataclass(frozen=True)
class NormalizedSelectedIR:
    """A normalized node and the provenance of the symbolic step producing it."""

    node: IRNode
    record: dict


def contains_raw(node: IRNode) -> bool:
    if isinstance(node, (RawDensity, RawIntegral, RawBound)):
        return True
    return any(contains_raw(child) for child in node.children())


def _leaves(bindings: SelectedBindings) -> Tuple[SelectedSource, ...]:
    source = bindings.source
    if isinstance(source, SelectedProgram):
        return tuple(leaf for _, leaf in source.leaves)
    return (source,)


class _Normalizer:
    def __init__(self, bindings: SelectedBindings):
        leaves = _leaves(bindings)
        shapes = {(leaf.outcome, leaf.indicator, leaf.given, leaf.observation) for leaf in leaves}
        if len(shapes) != 1:
            raise SelectedSourceUnsupported(
                "raw normalization requires one outcome/indicator/given scope across leaves")
        self.outcome, self.indicator, given, self.observation = next(iter(shapes))
        if len(given) != 1:
            raise SelectedSourceUnsupported("raw normalization requires one conditioning coordinate")
        self.given = given[0]
        if set(self.observation) != {self.outcome, self.indicator, self.given}:
            raise SelectedSourceUnsupported(
                "raw normalization requires the observation to be exactly outcome, "
                "indicator and conditioning coordinate")
        self.leaves = {leaf.level: leaf for leaf in leaves}
        if len(self.leaves) != len(leaves):
            raise SelectedSourceUnsupported("two selected leaves share one fixed level")
        self.joint: Optional[DensityBinding] = None
        # symbol -> metadata. Kinds: ("F", y, x, z) joint density atom;
        # ("N"|"S", a, w); ("M", w); ("D"|"A", a, w); ("E", node) expectation;
        # ("event", a); ("Yobs",). An expectation is closed: it never depends
        # on an enclosing binder (nested outer sums are refused). Arguments are Fraction levels, "obs", or
        # ("bound", binder).
        self.meta: Dict[sp.Symbol, tuple] = {}
        self.names: Dict[tuple, sp.Symbol] = {}
        self.bound: Dict[str, sp.Symbol] = {}

    # -- symbols ------------------------------------------------------------
    def _symbol(self, key: tuple) -> sp.Symbol:
        found = self.names.get(key)
        if found is None:
            found = sp.Symbol(f"q{len(self.names)}")
            self.names[key] = found
            self.meta[found] = key
        return found

    def _depends(self, expr: sp.Expr, binder: str) -> bool:
        target = ("bound", binder)
        for symbol in expr.free_symbols:
            if symbol == self.bound.get(binder):
                return True
            if target in self.meta.get(symbol, ()):
                return True
        return False

    # -- reduction ----------------------------------------------------------
    def _argument(self, node: IRNode, coordinate: str, scope: Tuple[str, ...]):
        if isinstance(node, Const):
            return node.value
        if isinstance(node, Obs):
            if node.name != coordinate:
                raise SelectedSourceUnsupported(
                    f"raw density reads observation {node.name!r} in its {coordinate!r} slot")
            return "obs"
        if isinstance(node, RawBound):
            if node.coordinate != coordinate or node.binder not in scope:
                raise SelectedSourceUnsupported("raw bound variable outside its coordinate/scope")
            return ("bound", node.binder)
        raise SelectedSourceUnsupported(
            f"raw density argument {type(node).__name__} is outside this normalization")

    def _density(self, node: RawDensity, scope: Tuple[str, ...]) -> sp.Symbol:
        binding, source = node.binding, node.source_binding
        if (node.source_law != "P" or binding != source or binding.role != JOINT
                or binding.perturbed is not True
                or set(binding.coordinates) != set(self.observation)
                or any(m != "discrete" for m in binding.modality)
                or any(m != "counting" for m in binding.reference_measure())):
            raise SelectedSourceUnsupported(
                "raw normalization requires the current-law joint density over the "
                "selected coordinates, every coordinate discrete with counting measure")
        if self.joint is None:
            self.joint = binding
        elif binding != self.joint:
            raise SelectedSourceUnsupported("raw IR mixes more than one joint density")
        slots = dict(zip(binding.coordinates,
                         (self._argument(arg, c, scope)
                          for arg, c in zip(node.args, binding.coordinates))))
        return self._symbol(("F", slots[self.outcome], slots[self.indicator], slots[self.given]))

    def reduce(self, node: IRNode, scope: Tuple[str, ...] = ()) -> sp.Expr:
        if isinstance(node, Const):
            return sp.Rational(node.value.numerator, node.value.denominator)
        if isinstance(node, Add):
            return sp.Add(*(self.reduce(child, scope) for child in node.args))
        if isinstance(node, Mul):
            return sp.Mul(*(self.reduce(child, scope) for child in node.args))
        if isinstance(node, Pow):
            return self.reduce(node.base, scope) ** int(node.exp)
        if isinstance(node, Obs):
            if node.name != self.outcome:
                raise SelectedSourceUnsupported(
                    f"raw observation {node.name!r} appears outside a source event/density")
            # Binder-free inside a sum: split out as a coefficient before any
            # outer counting sum becomes an expectation (see ``to_ir`` scope).
            return self._symbol(("Yobs",))
        if isinstance(node, Indicator):
            if node.target != Obs(self.indicator) or node.value not in self.leaves:
                raise SelectedSourceUnsupported("indicator is not an original selected event")
            return self._symbol(("event", node.value))
        if isinstance(node, RawBound):
            if node.binder not in scope:
                raise SelectedSourceUnsupported("raw bound variable outside its binder")
            return self.bound[node.binder]
        if isinstance(node, RawDensity):
            return self._density(node, scope)
        if isinstance(node, RawIntegral):
            return self._integral(node, scope)
        raise SelectedSourceUnsupported(
            f"raw normalization does not interpret {type(node).__name__}")

    def _integral(self, node: RawIntegral, scope: Tuple[str, ...]) -> sp.Expr:
        if (node.reference_measure != "counting" or node.lower is not None
                or node.upper is not None or node.finite_domain is not None
                or node.binder in scope or node.binder in self.bound):
            raise SelectedSourceUnsupported(
                "raw normalization requires an unbounded counting sum with a fresh binder")
        binder = node.binder
        self.bound[binder] = sp.Symbol(f"b_{binder}")
        body = sp.expand(self.reduce(node.body, scope + (binder,)))
        coordinate = node.coordinate
        terms = []
        for term in sp.Add.make_args(body):
            coefficient: List[sp.Expr] = []
            inner: List[sp.Expr] = []
            for factor in sp.Mul.make_args(term):
                (inner if self._depends(factor, binder) else coefficient).append(factor)
            if not inner:
                raise SelectedSourceUnsupported(
                    "a counting sum of a binder-free term is not a finite law quantity")
            if coordinate == self.outcome:
                reduced = self._sum_outcome(inner, binder)
            elif coordinate == self.indicator:
                reduced = self._sum_indicator(inner, binder)
            elif coordinate == self.given:
                reduced = self._sum_given(inner, binder)
            else:
                raise SelectedSourceUnsupported(f"counting sum over undeclared coordinate {coordinate!r}")
            terms.append(sp.Mul(*coefficient) * reduced)
        return sp.Add(*terms)

    def _sum_outcome(self, factors: List[sp.Expr], binder: str) -> sp.Expr:
        bound = self.bound[binder]
        densities = [f for f in factors if self.meta.get(f, ("",))[0] == "F"]
        others = [f for f in factors if f not in densities]
        if len(densities) != 1 or others not in ([], [bound]):
            raise SelectedSourceUnsupported(
                "outcome sum must be Σ_y f(y,·,·) or Σ_y y·f(y,·,·)")
        _, y, x, z = self.meta[densities[0]]
        if y != ("bound", binder) or ("bound", binder) in (x, z):
            raise SelectedSourceUnsupported("outcome binder is not the density's outcome slot")
        return self._symbol(("S" if others else "N", x, z))

    def _sum_indicator(self, factors: List[sp.Expr], binder: str) -> sp.Expr:
        if len(factors) != 1 or self.meta.get(factors[0], ("",))[0] != "N":
            raise SelectedSourceUnsupported("selected-coordinate sum must be Σ_x P(X=x, Z=w)")
        _, x, z = self.meta[factors[0]]
        if x != ("bound", binder) or z == ("bound", binder):
            raise SelectedSourceUnsupported("selected-coordinate binder is not the density's slot")
        return self._symbol(("M", z))

    def _factorize(self, expr: sp.Expr, where) -> Tuple[sp.Expr, sp.Symbol]:
        """Substitute N = M·D and S = M·A at one location ``where``."""
        mass = self._symbol(("M", where))
        replace = {}
        for symbol in expr.free_symbols:
            key = self.meta.get(symbol)
            if not key:
                continue
            if key[0] in {"N", "S"} and key[2] == where:
                level = key[1]
                if not isinstance(level, Fraction) or level not in self.leaves:
                    raise SelectedSourceUnsupported(
                        "selected cell mass has no fixed level with an original leaf")
                kind = "D" if key[0] == "N" else "A"
                replace[symbol] = mass * self._symbol((kind, level, where))
            elif key[0] == "F" and where in key[1:]:
                raise SelectedSourceUnsupported("an unreduced joint density atom remains")
        return sp.expand(expr.xreplace(replace)), mass

    def _sum_given(self, factors: List[sp.Expr], binder: str) -> sp.Expr:
        where = ("bound", binder)
        integrand, mass = self._factorize(sp.Mul(*factors), where)
        pieces = []
        for term in sp.Add.make_args(integrand):
            _, exponent = term.as_coeff_exponent(mass)
            if exponent != 1:
                raise SelectedSourceUnsupported(
                    "outer counting sum is not exactly linear in the redrawn P(Z=z)")
            rest = sp.cancel(term / mass)
            if rest.has(mass):
                raise SelectedSourceUnsupported("outer counting sum retains P(Z=z)")
            pieces.append(rest)
        body = self.to_ir(sp.Add(*pieces), scope_binder=binder)
        # Keyed by the bound body only: after the sum the binder is gone, and
        # equal expectations must be one symbol so that algebra can combine them.
        return self._symbol(("E", body))

    # -- reconstruction -----------------------------------------------------
    def _atom(self, key: tuple, scope_binder: str | None) -> IRNode:
        kind = key[0]
        if kind == "E":
            if scope_binder is not None:
                raise SelectedSourceUnsupported("nested outer counting sums are outside this normalization")
            return Expectation(key[1])
        if kind == "event" and scope_binder is None:
            return self.leaves[key[1]].event
        if kind == "Yobs" and scope_binder is None:
            return Obs(self.outcome)
        if kind in {"D", "A"}:
            expected = "obs" if scope_binder is None else ("bound", scope_binder)
            if key[2] != expected:
                raise SelectedSourceUnsupported("conditional moment read at the wrong scope")
            leaf = self.leaves[key[1]]
            return leaf.propensity if kind == "D" else leaf.numerator
        raise SelectedSourceUnsupported(
            f"normalized expression retains an uninterpreted {kind!r} quantity")

    def to_ir(self, expr: sp.Expr, *, scope_binder: str | None = None) -> IRNode:
        expr = sp.expand(expr)
        terms: List[IRNode] = []
        for term in sp.Add.make_args(expr):
            if term == 0:
                continue
            coefficient, rest = term.as_coeff_Mul()
            if not coefficient.is_Rational:
                raise SelectedSourceUnsupported("normalized coefficient is not an exact rational")
            factors: List[IRNode] = []
            if coefficient != 1 or rest == 1:
                factors.append(Const(Fraction(int(coefficient.p), int(coefficient.q))))
            if rest != 1:
                for factor in sp.Mul.make_args(rest):
                    base, exponent = factor.as_base_exp()
                    if base not in self.meta or not exponent.is_Integer or exponent == 0:
                        raise SelectedSourceUnsupported(
                            "normalized factor is not an integer power of a source atom")
                    atom = self._atom(self.meta[base], scope_binder)
                    factors.append(atom if exponent == 1 else Pow(atom, int(exponent)))
            terms.append(factors[0] if len(factors) == 1 else Mul(tuple(factors)))
        if not terms:
            return Const(Fraction(0))
        return terms[0] if len(terms) == 1 else Add(tuple(terms))

    def normalize(self, node: IRNode) -> IRNode:
        expr = self.reduce(node)
        expr, mass = self._factorize(expr, "obs")
        expr = sp.cancel(expr)
        if expr.has(mass):
            raise SelectedSourceUnsupported(
                "observation-level expression does not cancel P(Z=Z*); it is not a "
                "function of the selected conditional moments")
        return self.to_ir(expr)


def _digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def normalize_selected_raw(bindings: SelectedBindings, node: IRNode) -> NormalizedSelectedIR:
    """Normalize ``node`` if it contains raw constructors; otherwise return it.

    The record names the input and output canonical hashes, the rule set, the
    joint density binding and the conditions on which the unproved symbolic
    equality rests. It is provenance, not proof.
    """
    if not isinstance(bindings, SelectedBindings) or not isinstance(node, IRNode):
        raise SelectedSourceUnsupported("supply selected bindings and an actual IR node")
    if not contains_raw(node):
        return NormalizedSelectedIR(node, {})
    normalizer = _Normalizer(bindings)
    normalized = normalizer.normalize(node)
    if contains_raw(normalized):  # defensive; reconstruction emits no raw node
        raise SelectedSourceUnsupported("normalization left a raw constructor")
    joint = normalizer.joint
    record = {
        "status": "TRUSTED_SYMBOLIC_NORMALIZATION",
        "version": NORMALIZATION_VERSION,
        "input_sha256": candidate_hash(node),
        "output_sha256": candidate_hash(normalized),
        "rules": list(RULES),
        "conditions": list(CONDITIONS),
        "joint_density": None if joint is None else joint.to_json(),
        "selected_scope": {"outcome": normalizer.outcome, "indicator": normalizer.indicator,
                           "given": normalizer.given,
                           "levels": [str(level) for level in sorted(normalizer.leaves)]},
        "lean_proved": False,
    }
    record["record_sha256"] = _digest(record)
    return NormalizedSelectedIR(normalized, record)
