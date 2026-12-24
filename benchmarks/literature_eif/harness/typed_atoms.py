"""Layer 4 for typed-surface candidates: exact meaning of AutoEIF's printed atoms.

What this is for
----------------
A typed-surface candidate is rendered for the harness by ``autoeif.ir.to_sympy``
(``PipelineResult.candidate_sympy``). On a restricted model that candidate is a
projection, a sum of conditional expectations, and on an all-discrete program it
may be a raw counting expression over the joint pmf. Neither
``specs/_atoms.AtomEvaluator`` (unconditional expectations only) nor
``specs/E00_common.FiniteEvaluator`` (the DSL surface: conditioning on bound
coordinates by name, ``Held`` parameters) reads that alphabet, so such rows had
no pointwise comparison at all. This module gives every atom of the typed
canonical printed form an exact value under a finite law, by direct finite sums,
and declines -- with a reason -- every shape it does not know.

The printed alphabet, and what each piece means here
----------------------------------------------------
Read off the rendering contract in ``autoeif.ir.to_sympy`` (the printed form is
the interface; nothing here imports ``autoeif``), under the harness's one
convention for a finite law: every coordinate is discrete and the dominating
measure is counting measure on the coordinate's listed values.

``Y_star``
    the observation's coordinate ``Y`` (any scope).
``Y`` (a plain coordinate symbol)
    the coordinate of the observation integrated by the innermost enclosing
    ``Expectation`` (or the value an enclosing ``Integral`` over ``Y`` assigns);
    outside every binder it means nothing and is declined.
``Expectation(g)``
    ``E_P[g]``.
``Expectation(g, C1, ..., Ck)`` (coordinate symbols, starred or plain)
    ``E_P[g | σ(C1..Ck)]`` read at the CURRENT values of ``C1..Ck`` -- the
    observation's for ``C_star``, the enclosing binding's for a plain ``C``.
``Expectation(g, Eq(A, a), ..., C...)``
    the conditional law evaluated at the event ``A = a`` (the level ``a`` is
    read in the current scope), optionally also given ``σ(C...)``.
``Integral(g, (v, -oo, oo), ...)`` with ``v`` a ``Dummy`` named after a
coordinate (or a plain coordinate symbol)
    ``Σ_v g`` over the coordinate's listed values. Admitted only when the
    integrand carries, as a multiplicative factor, a pmf head with ``v`` in that
    coordinate's slot: that factor vanishes off the law's support, so the
    counting sum over the whole line equals the finite sum. Otherwise the sum
    has no finite meaning and the atom is declined.
``f(a1, ..., an)`` and ``f_C1_..._Ck(a1, ..., ak)``
    the joint pmf ``P(O = a)`` in the law's coordinate order, and the marginal
    pmf ``P(C1 = a1, ..., Ck = ak)``. A marginal head must name the law's
    coordinates unambiguously. The joint head's order is CHECKED against the
    candidate itself: every argument that is a coordinate-named symbol must sit
    in that coordinate's slot, and at most one slot may go unpinned (it is then
    fixed by elimination); otherwise the atom is declined.
``KroneckerDelta(a, b)``, ``Heaviside(x, 1)``, ``Heaviside(x, 0)``, ``Max``/``Min``
    ``1{a = b}``, ``1{x >= 0}``, ``1{x > 0}``, the pointwise selector.

Scalars and named functions are read only from what the caller declares.

Why this is not circular
------------------------
It interprets notation; it never consults a derivation. If AutoEIF emitted the
wrong body inside a conditional expectation, this computes the wrong number
exactly and the comparison with the paper's reference fails.

Never a silent pass
-------------------
:meth:`TypedAtomInterpreter.outcome` returns ``EVALUATED`` with an exact
``Fraction`` only when the whole atom was evaluated; anything else -- an unknown
head, a ``DiracDelta``, a ``Held`` parameter, an unbounded counting sum, a
probability-zero conditioning event, a division by zero, a float -- is
``NOT_ATTEMPTED`` with the reason. :meth:`TypedAtomInterpreter.mapping` (the
``NumericPlan.atom_values`` contract) leaves such atoms out, so the runner
reports them unmapped, and carries the reasons in ``AtomValues.refusals``.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

import sympy as sp

from .compare import _segment_head

__all__ = [
    "EVALUATED",
    "NOT_ATTEMPTED",
    "AtomNotInterpreted",
    "AtomOutcome",
    "AtomValues",
    "TypedAtomInterpreter",
    "typed_atom_values",
    "typed_atom_values_with",
]

EVALUATED = "EVALUATED"
NOT_ATTEMPTED = "NOT_ATTEMPTED"

_STAR = "_star"


class AtomNotInterpreted(Exception):
    """An atom (or a piece of one) with no declared exact finite-law meaning."""


@dataclass(frozen=True)
class AtomOutcome:
    """One atom's reading: an exact value, or ``NOT_ATTEMPTED`` with the reason."""

    status: str
    value: Optional[Fraction] = None
    reason: str = ""

    @property
    def evaluated(self) -> bool:
        return self.status == EVALUATED


class AtomValues(dict):
    """``{printed atom: Fraction}`` as ``NumericPlan.atom_values`` returns it.

    Declined atoms are absent (so the runner reports them unmapped and never
    substitutes anything for them); ``refusals`` maps their printed form to the
    reason they were declined.
    """

    def __init__(self, values: Iterable[Tuple[str, Fraction]] = (),
                 refusals: Optional[Mapping[str, str]] = None) -> None:
        super().__init__(values)
        self.refusals: Dict[str, str] = dict(refusals or {})


def _F(x: Any) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(x)


def _head(expr: sp.Basic) -> str:
    return str(getattr(getattr(expr, "func", None), "__name__", ""))


def _is_pmf_head(head: str) -> bool:
    return head == "f" or head.startswith("f_")


def _symbol_coordinate(sym: sp.Basic) -> Optional[str]:
    """The coordinate name a symbol spells (``Y``, ``Y_star`` or a ``Dummy`` ``_Y``)."""
    if not isinstance(sym, sp.Symbol):
        return None
    name = sym.name
    if not isinstance(sym, sp.Dummy) and name.endswith(_STAR):
        return name[: -len(_STAR)]
    return name


def _same_variable(arg: sp.Basic, var: sp.Symbol) -> bool:
    """Is ``arg`` the integration variable ``var`` itself?

    A ``Dummy`` is matched by identity (two integrals over one coordinate bind
    distinct dummies with the same name); a plain coordinate symbol by name, so
    assumption metadata cannot make the match silently fail.
    """
    if isinstance(var, sp.Dummy):
        return arg == var
    return (isinstance(arg, sp.Symbol) and not isinstance(arg, sp.Dummy)
            and arg.name == var.name)


#: ``(law, scalars) -> {(node, reference values): value}``. Values are exact and
#: depend only on the law, the declared scalars and the references a node reads
#: from its scope, which are part of the key; equal laws share entries because
#: they give equal values. Bounded and process-local.
_MEMO: Dict[Tuple[Any, ...], Dict[Any, Fraction]] = {}
_MEMO_LIMIT = 200_000
#: ``(coordinate set, node) -> the scope references the node reads``.
_REFS: Dict[Tuple[FrozenSet[str], sp.Basic], FrozenSet[Tuple[str, Any]]] = {}
#: ``(coordinates, atom) -> "" or the reason the joint pmf order is not checked``.
_JOINT_ORDER: Dict[Tuple[Tuple[str, ...], sp.Basic], str] = {}
_CACHE_LIMIT = 50_000
_MISSING = object()
#: Key prefix of memoised pmf cells (never equal to a SymPy node).
_PMF_CELL = object()


def _fixed_value(value: Any) -> Any:
    """Refuse field-valued event decisions in a generic-law evaluation.

    A rational function is generically unequal to a constant even if it equals
    it at some interior laws. Treating that comparison as a boolean would lose
    those laws and make a universal comparison unsound. Ordinary finite-law
    values pass through unchanged; conservative refusal also covers constants
    still represented as field elements.
    """
    from sympy.polys.fields import FracElement

    if isinstance(value, FracElement):
        raise AtomNotInterpreted("law-dependent event or branch is not a rational-in-masses evaluation")
    return value


class TypedAtomInterpreter:
    """Evaluate typed-surface printed atoms under one finite law at one observation.

    Parameters
    ----------
    law
        A :class:`~benchmarks.literature_eif.harness.dgp.FiniteLaw`.
    obs
        The observation the ``*_star`` symbols refer to.
    scalars
        ``{symbol name: value}`` for declared scalar parameters of the problem.
    functions
        ``{head: fn(law, [argument values]) -> value}`` for named functions the
        caller declares. Undeclared heads are declined.
    """

    def __init__(self, law: Any, obs: Mapping[str, Any], *,
                 scalars: Optional[Mapping[str, Any]] = None,
                 functions: Optional[Mapping[str, Callable[..., Any]]] = None) -> None:
        self.law = law
        self.coords: Tuple[str, ...] = tuple(law.coords)
        self._coord_set = frozenset(self.coords)
        self.obs = {str(k): _F(v) for k, v in obs.items()}
        self.scalars = {str(k): _F(v) for k, v in (scalars or {}).items()}
        self.functions = dict(functions or {})
        # A law whose masses lie in a field without an order (rational functions,
        # ``restricted.ExactFieldLaw``) lists its support itself: ``m > 0`` is
        # undefined there. Every other law's support is its atoms with ``m > 0``.
        exact_support = getattr(law, "exact_positive_support", None)
        self._positive: List[Tuple[Dict[str, Fraction], Fraction]] = (
            list(exact_support()) if callable(exact_support) else [
                ({c: _F(v) for c, v in o.items()}, _F(m)) for o, m in law.support() if m > 0])
        if self.functions:
            # Named functions are opaque callables: never share their values.
            self._memo: Dict[Any, Fraction] = {}
        else:
            key = (law, tuple(sorted(self.scalars.items())))
            store = _MEMO.get(key)
            if store is None or len(store) > _MEMO_LIMIT:
                if len(_MEMO) > 64:
                    _MEMO.clear()
                store = _MEMO[key] = {}
            self._memo = store

    # ------------------------------------------------------------- public

    def outcome(self, atom: Any) -> AtomOutcome:
        """The exact value of ``atom``, or ``NOT_ATTEMPTED`` with the reason."""
        try:
            if isinstance(atom, sp.Basic):
                reason = self._joint_order_problem(atom)
                if reason:
                    raise AtomNotInterpreted(reason)
            value = self._value(atom, {}, {})
        except AtomNotInterpreted as exc:
            return AtomOutcome(NOT_ATTEMPTED, reason=str(exc))
        except ZeroDivisionError as exc:
            return AtomOutcome(NOT_ATTEMPTED,
                               reason=f"undefined under this law (division by zero): {exc}")
        except RecursionError:
            return AtomOutcome(NOT_ATTEMPTED, reason="expression nested too deeply to evaluate")
        except (TypeError, ValueError, AttributeError, IndexError, KeyError) as exc:
            return AtomOutcome(NOT_ATTEMPTED, reason=f"{type(exc).__name__}: {exc}")
        return AtomOutcome(EVALUATED, value=value)

    def value(self, atom: Any) -> Fraction:
        """Like :meth:`outcome`, raising :class:`AtomNotInterpreted` when declined."""
        result = self.outcome(atom)
        if not result.evaluated or result.value is None:
            raise AtomNotInterpreted(result.reason)
        return result.value

    def mapping(self, atoms: Iterable[Any]) -> AtomValues:
        """``{printed form: value}`` for every evaluated atom, refusals recorded."""
        values: Dict[str, Fraction] = {}
        refusals: Dict[str, str] = {}
        for atom in atoms:
            printed = str(atom)
            result = self.outcome(atom)
            if result.evaluated and result.value is not None:
                values[printed] = result.value
            else:
                refusals[printed] = result.reason
        return AtomValues(values.items(), refusals)

    # ------------------------------------------------------------- scopes

    def _refs(self, expr: sp.Basic) -> FrozenSet[Tuple[str, Any]]:
        """The scope references ``expr`` reads: observation coordinates,
        plain names (bound coordinates or scalars) and free dummies."""
        key = (self._coord_set, expr)
        hit = _REFS.get(key)
        if hit is not None:
            return hit
        out: set = set()
        if isinstance(expr, sp.Dummy):
            out.add(("dummy", expr))
        elif isinstance(expr, sp.Symbol):
            if expr.name.endswith(_STAR):
                out.add(("obs", expr.name[: -len(_STAR)]))
            else:
                out.add(("var", expr.name))
        elif isinstance(expr, sp.Integral):
            out |= self._refs(expr.function)
            for limit in expr.limits:
                variable = limit[0]
                out.discard(("dummy", variable) if isinstance(variable, sp.Dummy)
                            else ("var", getattr(variable, "name", None)))
            for limit in expr.limits:
                for bound in limit[1:]:
                    out |= self._refs(bound)
        elif _head(expr) == "Expectation" and expr.args:
            out |= {ref for ref in self._refs(expr.args[0])
                    if not (ref[0] == "var" and ref[1] in self._coord_set)}
            for cond in expr.args[1:]:
                out |= self._refs(cond.rhs if isinstance(cond, sp.Equality) else cond)
        else:
            for arg in expr.args:
                out |= self._refs(arg)
        frozen = frozenset(out)
        if len(_REFS) > _CACHE_LIMIT:
            _REFS.clear()
        _REFS[key] = frozen
        return frozen

    def _ref_value(self, ref: Tuple[str, Any], env: Mapping[str, Fraction],
                   dummies: Mapping[sp.Symbol, Fraction]) -> Any:
        kind, name = ref
        if kind == "obs":
            return self.obs.get(name)
        if kind == "var":
            return env.get(name, self.scalars.get(name))
        return dummies.get(name)

    def _memoised(self, expr: sp.Basic, env: Mapping[str, Fraction],
                  dummies: Mapping[sp.Symbol, Fraction],
                  compute: Callable[..., Fraction]) -> Fraction:
        key = (expr, frozenset((ref, self._ref_value(ref, env, dummies))
                               for ref in self._refs(expr)))
        hit = self._memo.get(key, _MISSING)
        if hit is not _MISSING:
            return hit  # type: ignore[return-value]
        value = compute(expr, env, dummies)
        self._memo[key] = value
        return value

    # ------------------------------------------------------------- values

    def _value(self, expr: Any, env: Mapping[str, Fraction],
               dummies: Mapping[sp.Symbol, Fraction]) -> Fraction:
        if isinstance(expr, bool):
            raise AtomNotInterpreted(f"the boolean {expr} is not a number")
        if isinstance(expr, (int, Fraction)):
            return _F(expr)
        if not isinstance(expr, sp.Basic):
            raise AtomNotInterpreted(f"{expr!r} is not a SymPy expression")
        if isinstance(expr, sp.Rational):
            return Fraction(int(expr.p), int(expr.q))
        if expr.is_Number or isinstance(expr, sp.NumberSymbol):
            raise AtomNotInterpreted(
                f"the number {expr} has no exact rational value; the comparison is exact")
        if isinstance(expr, sp.Symbol):
            return self._symbol(expr, env, dummies)
        if isinstance(expr, sp.Add):
            return sum((self._value(a, env, dummies) for a in expr.args), Fraction(0))
        if isinstance(expr, sp.Mul):
            product = Fraction(1)
            for a in expr.args:
                product *= self._value(a, env, dummies)
            return product
        if isinstance(expr, sp.Pow):
            base = self._value(expr.base, env, dummies)
            exponent = _fixed_value(self._value(expr.exp, env, dummies))
            if exponent.denominator != 1:
                raise AtomNotInterpreted(f"{expr}: non-integer power has no exact value")
            if base == 0 and exponent < 0:
                raise ZeroDivisionError(f"{expr}: zero base with a negative power")
            return base ** int(exponent)
        if isinstance(expr, sp.Integral):
            return self._memoised(expr, env, dummies, self._integral)
        if isinstance(expr, (sp.Max, sp.Min)):
            values = [_fixed_value(self._value(a, env, dummies)) for a in expr.args]
            return max(values) if isinstance(expr, sp.Max) else min(values)
        head = _head(expr)
        if head == "Expectation":
            return self._memoised(expr, env, dummies, self._expectation)
        if head == "KroneckerDelta":
            if len(expr.args) != 2:
                raise AtomNotInterpreted(f"{expr}: KroneckerDelta with a range is not read")
            left, right = (_fixed_value(self._value(a, env, dummies)) for a in expr.args)
            return Fraction(1) if left == right else Fraction(0)
        if head == "Heaviside":
            return self._heaviside(expr, env, dummies)
        if head in self.functions:
            # A declared function wins over the pmf reading of an ``f_`` name.
            args = [self._value(a, env, dummies) for a in expr.args]
            return _F(self.functions[head](self.law, args))
        if _is_pmf_head(head):
            return self._pmf(expr, env, dummies)
        if head == "Held":
            raise AtomNotInterpreted(
                f"{expr}: a Held (cross-world) parameter is DSL notation, not part of "
                f"the typed canonical form")
        raise AtomNotInterpreted(
            f"{expr} ({head or type(expr).__name__}) has no declared exact meaning on a "
            f"finite law")

    def _symbol(self, sym: sp.Symbol, env: Mapping[str, Fraction],
                dummies: Mapping[sp.Symbol, Fraction]) -> Fraction:
        if isinstance(sym, sp.Dummy):
            if sym in dummies:
                return dummies[sym]
            raise AtomNotInterpreted(
                f"integration variable {sym} is used outside the integral that binds it")
        name = sym.name
        if name.endswith(_STAR):
            coord = name[: -len(_STAR)]
            if coord in self._coord_set and coord in self.obs:
                return self.obs[coord]
            raise AtomNotInterpreted(f"symbol {name!r} names no coordinate of the observation")
        if name in env:
            return env[name]
        if name in self.scalars:
            return self.scalars[name]
        if name in self._coord_set:
            raise AtomNotInterpreted(
                f"coordinate {name!r} appears outside every expectation or integral that "
                f"binds it")
        raise AtomNotInterpreted(f"symbol {name!r} has no declared meaning")

    def _heaviside(self, expr: sp.Basic, env: Mapping[str, Fraction],
                   dummies: Mapping[sp.Symbol, Fraction]) -> Fraction:
        x = _fixed_value(self._value(expr.args[0], env, dummies))
        if x > 0:
            return Fraction(1)
        if x < 0:
            return Fraction(0)
        if len(expr.args) > 1 and isinstance(expr.args[1], sp.Rational):
            at_zero = Fraction(int(expr.args[1].p), int(expr.args[1].q))
            if at_zero in (0, 1):
                return at_zero
        raise AtomNotInterpreted(
            f"{expr} is evaluated at its tie with no 0/1 convention; the typed IR "
            f"emits only Heaviside(x, 1) and Heaviside(x, 0)")

    # ---------------------------------------------------------- averages

    def _expectation(self, expr: sp.Basic, env: Mapping[str, Fraction],
                     dummies: Mapping[sp.Symbol, Fraction]) -> Fraction:
        if not expr.args:
            raise AtomNotInterpreted(f"{expr}: an expectation of nothing")
        body, conds = expr.args[0], expr.args[1:]
        fixed: Dict[str, Fraction] = {}
        for cond in conds:
            if isinstance(cond, sp.Equality):
                lhs = cond.lhs
                if (not isinstance(lhs, sp.Symbol) or isinstance(lhs, sp.Dummy)
                        or lhs.name not in self._coord_set):
                    raise AtomNotInterpreted(
                        f"{expr}: event {cond} does not fix a coordinate of the law")
                coord, level = lhs.name, self._value(cond.rhs, env, dummies)
            elif isinstance(cond, sp.Symbol) and not isinstance(cond, sp.Dummy):
                coord = _symbol_coordinate(cond) or ""
                if coord not in self._coord_set:
                    raise AtomNotInterpreted(
                        f"{expr}: conditioning argument {cond} is not a coordinate")
                level = self._value(cond, env, dummies)
            else:
                raise AtomNotInterpreted(
                    f"{expr}: conditioning argument {cond} is neither a coordinate nor "
                    f"an equality event")
            if coord in fixed:
                raise AtomNotInterpreted(f"{expr}: coordinate {coord} is conditioned twice")
            fixed[coord] = _fixed_value(level)
        mass = Fraction(0)
        total = Fraction(0)
        for point, probability in self._positive:
            if any(point[c] != v for c, v in fixed.items()):
                continue
            mass += probability
            # Inside the average every coordinate is the integrated one.
            total += probability * self._value(body, point, dummies)
        if mass == 0:
            raise ZeroDivisionError(
                f"{expr}: conditioning on a probability-zero event "
                f"{ {c: str(v) for c, v in fixed.items()} }")
        return total / mass

    def _integral(self, expr: sp.Basic, env: Mapping[str, Fraction],
                  dummies: Mapping[sp.Symbol, Fraction]) -> Fraction:
        body = expr.function
        bindings: List[Tuple[sp.Symbol, List[Fraction]]] = []
        for limit in expr.limits:
            if len(limit) != 3:
                raise AtomNotInterpreted(f"{expr}: an integral without both limits")
            variable, lower, upper = limit
            coord = _symbol_coordinate(variable)
            if (coord is None or coord not in self._coord_set
                    or (isinstance(variable, sp.Symbol) and not isinstance(variable, sp.Dummy)
                        and variable.name.endswith(_STAR))):
                raise AtomNotInterpreted(
                    f"{expr}: integration variable {variable} is not a coordinate of the "
                    f"law, so the counting sum has no finite meaning")
            if not self._support_bounded(body, variable, coord):
                raise AtomNotInterpreted(
                    f"{expr}: counting integral over {coord} whose integrand carries no "
                    f"pmf factor in that coordinate's slot; nothing bounds its support, so "
                    f"it has no finite meaning")
            low = None if lower == -sp.oo else _fixed_value(self._value(lower, env, dummies))
            high = None if upper == sp.oo else _fixed_value(self._value(upper, env, dummies))
            values = [v for v in self.law.values(coord)
                      if (low is None or v >= low) and (high is None or v <= high)]
            bindings.append((variable, values))

        def accumulate(i: int, scope: Mapping[str, Fraction],
                       bound: Mapping[sp.Symbol, Fraction]) -> Fraction:
            if i == len(bindings):
                return self._value(body, scope, bound)
            variable, values = bindings[i]
            total = Fraction(0)
            for v in values:
                if isinstance(variable, sp.Dummy):
                    total += accumulate(i + 1, scope, {**bound, variable: _F(v)})
                else:
                    total += accumulate(i + 1, {**scope, variable.name: _F(v)}, bound)
            return total

        return accumulate(0, env, dummies)

    def _support_bounded(self, expr: sp.Basic, variable: sp.Symbol, coord: str) -> bool:
        """Does ``expr`` vanish whenever ``coord``'s pmf slot leaves the support?

        Sufficient structural evidence only: a pmf factor with ``variable`` in
        ``coord``'s slot, through products, sums of bounded terms, positive
        integer powers and inner integrals that do not rebind ``variable``.
        """
        if isinstance(expr, sp.Rational):
            return expr == 0
        if isinstance(expr, sp.Mul):
            return any(self._support_bounded(a, variable, coord) for a in expr.args)
        if isinstance(expr, sp.Add):
            return all(self._support_bounded(a, variable, coord) for a in expr.args)
        if isinstance(expr, sp.Pow):
            return (isinstance(expr.exp, sp.Integer) and expr.exp > 0
                    and self._support_bounded(expr.base, variable, coord))
        if isinstance(expr, sp.Integral):
            if any(_same_variable(limit[0], variable) for limit in expr.limits):
                return False
            return self._support_bounded(expr.function, variable, coord)
        if _is_pmf_head(_head(expr)):
            try:
                slots = self._pmf_slots(expr)
            except AtomNotInterpreted:
                return False
            return any(c == coord and _same_variable(a, variable)
                       for c, a in zip(slots, expr.args))
        return False

    # -------------------------------------------------------------- pmfs

    def _pmf_slots(self, expr: sp.Basic) -> Tuple[str, ...]:
        head, arity = _head(expr), len(expr.args)
        if head == "f":
            if arity != len(self.coords):
                raise AtomNotInterpreted(
                    f"{expr}: the joint pmf head f has {arity} arguments but the law has "
                    f"{len(self.coords)} coordinates")
            return self.coords
        slots = _segment_head(head[2:], arity, {c: () for c in self.coords})
        if slots is None:
            raise AtomNotInterpreted(
                f"{expr}: pmf head {head} does not name {arity} distinct coordinates of the "
                f"law unambiguously")
        return slots

    def _pmf(self, expr: sp.Basic, env: Mapping[str, Fraction],
             dummies: Mapping[sp.Symbol, Fraction]) -> Fraction:
        slots = self._pmf_slots(expr)
        cell = tuple((c, _fixed_value(self._value(a, env, dummies)))
                     for c, a in zip(slots, expr.args))
        key = (_PMF_CELL, cell)
        hit = self._memo.get(key, _MISSING)
        if hit is not _MISSING:
            return hit  # type: ignore[return-value]
        value = sum((probability for point, probability in self._positive
                     if all(point[c] == v for c, v in cell)), Fraction(0))
        self._memo[key] = value
        return value

    def _joint_order_problem(self, atom: sp.Basic) -> str:
        """"" when every joint-pmf occurrence in ``atom`` agrees with the law's
        coordinate order (at most one slot unpinned), else the reason."""
        key = (self.coords, atom)
        hit = _JOINT_ORDER.get(key)
        if hit is not None:
            return hit
        reason = ""
        pinned: set = set()
        seen = False
        for node in sp.preorder_traversal(atom):
            if not (isinstance(node, sp.Basic) and _head(node) == "f"
                    and isinstance(node, sp.Function)):
                continue
            seen = True
            if len(node.args) != len(self.coords):
                reason = (f"the joint pmf occurrence {node} has {len(node.args)} arguments "
                          f"but the law has {len(self.coords)} coordinates")
                break
            for slot, arg in enumerate(node.args):
                coord = _symbol_coordinate(arg)
                if coord is None or coord not in self._coord_set:
                    continue
                if coord != self.coords[slot]:
                    reason = (f"the joint pmf occurrence {node} has {arg} in the slot of "
                              f"{self.coords[slot]}: its argument order disagrees with the "
                              f"law's coordinate order {self.coords}")
                    break
                pinned.add(slot)
            if reason:
                break
        if not reason and seen:
            unpinned = [self.coords[i] for i in range(len(self.coords)) if i not in pinned]
            if len(unpinned) > 1:
                reason = (f"the joint pmf's argument order cannot be read off the candidate: "
                          f"the slots of {unpinned} never hold a coordinate-named argument")
        if len(_JOINT_ORDER) > _CACHE_LIMIT:
            _JOINT_ORDER.clear()
        _JOINT_ORDER[key] = reason
        return reason


def typed_atom_values(law: Any, obs: Mapping[str, Any], atoms: Iterable[Any]) -> AtomValues:
    """The ``NumericPlan.atom_values`` hook for a typed-surface candidate.

    No case-specific reading: every atom is interpreted from its structure.
    """
    return TypedAtomInterpreter(law, obs).mapping(atoms)


def typed_atom_values_with(
        *, scalars: Optional[Any] = None,
        functions: Optional[Mapping[str, Callable[..., Any]]] = None,
) -> Callable[[Any, Mapping[str, Any], Iterable[Any]], AtomValues]:
    """:func:`typed_atom_values` with declared scalars and named functions.

    ``scalars`` is a mapping or a callable ``law -> mapping`` (for a scalar that
    is a functional of the law, such as a plug-in value).
    """
    def atom_values(law: Any, obs: Mapping[str, Any], atoms: Iterable[Any]) -> AtomValues:
        declared = scalars(law) if callable(scalars) else scalars
        return TypedAtomInterpreter(law, obs, scalars=declared,
                                    functions=functions).mapping(atoms)

    return atom_values
