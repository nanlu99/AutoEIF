"""Name a raw derivative's conditional-mean atoms by their DEFINITIONS.

A raw Gâteaux derivative of a sequential target comes back as a rational
function of recognised :class:`~autoeif.symbols.Expectation` atoms and
generated density heads. When the estimand was stated through registered
nuisances whose definitions are conditional means, every one of those atoms
is, by definition, a piece of a registered nuisance or of the target -- but
the engine names only nuisances declared with ``params``
(:func:`autoeif._pipeline.refolder.name_parameterised_nuisances`). This
module closes the remaining atoms using nothing but the declared definitions
and thirteen rules, each an equality of RANDOM VARIABLES (definitional, or almost
sure under the declared binary coordinates), never an equality in
expectation:

``leaf``
    ``E[V | C]`` with ``V`` one coordinate and ``C`` exactly a registered
    nuisance's conditioning coordinates -- each either free (bound by an
    enclosing average) or fixed at a value -- IS that nuisance at those
    values.                                                   [definition]
``binary``
    For a binary ``A`` with a registered propensity ``π = E[A | C]``:
    ``f_{C,A}(c, 1) = π(c) f_C(c)``, ``f_{C,A}(c, 0) = (1 − π(c)) f_C(c)``;
    ``1{A* = 1} = A*``, ``1{A* = 0} = 1 − A*`` and ``A*² = A*``. The density
    heads are found by their recorded MEANING (``density_bindings``), never by
    name.                       [definition of a conditional pmf; A ∈ {0, 1}]
``refine``
    ``E[g | S = s] = E[ E[g | S = s, V] · f_{S,V}(s, V) / (f_S(s) f_V(V)) ]``
    for an atom whose conditioning ``S`` is all fixed levels, refined towards
    the conditioning set of a registered nuisance.   [tower property + Bayes]
``tower``
    ``E[T k(B) + r(B) | C] = E[N(B, C) k(B) + r(B) | C]`` for an atom whose
    conditioning ``C`` is all fixed levels, an integrand linear in a
    coordinate ``T`` the atom integrates, and a registered
    ``N := E[T | B', C]`` with ``B ⊆ B'`` among the integrated coordinates.
                                                          [tower property]
``bayes``
    ``E[h(B) | V = v, C] = E[h(B) P(V = v | B, C) | C] / P(V = v | C)`` for a
    declared binary ``V`` fixed at a level, when both pmfs are registered (or,
    with ``C`` empty, ``P(V = v)`` is the recorded marginal density head).
                                [Bayes' rule; P(V = v | C) > 0 where divided]
``linear``
    ``Σ c_i E[g_i | S] = E[Σ c_i g_i | S]`` for coefficients free of the
    atom's integration variables -- refused otherwise, which is the binder
    capture check.                                               [linearity]
``recognise``
    ``E[k · h_N | S] = k · N(s)`` when ``k`` is free of the integration
    variables, for a registered ``N := E[h_N | S]`` (a parameter the scope does
    not fix is read off the matched call, and a sum is recognised term by term
    only if EVERY term is); and ``E[k · T] = k · ψ`` for the estimand's own
    integrand ``T``. A mean over fixed levels only (no free coordinate, no
    parameter) is a constant, named by a symbol -- ``ψ`` itself when it carries
    the estimand's name.                            [linearity + definition]
``held``
    ``E[h(V, x) | C]`` with ``x`` HELD (``Held(x)``: neither integrated nor
    conditioned on -- the integrand is read at the enclosing scope's ``x``) is
    ``N(x, c)`` for a registered ``N(x; C) := E[h(V, x) | C]``: the atom's
    genuine conditioning is ``N``'s exactly, so a definition that CONDITIONS on
    ``x`` never matches (that would replace a held marginal by a conditional
    law), and ``x`` may be read off as ``N``'s parameter because the atom does
    not integrate it.                                          [definition]
``held_family``
    An UNCONDITIONAL average ``E[h(V; a)]`` whose integrand is a registered
    family's integrand at held values -- ``N(t) := E[h(V; t)]`` indexed by a
    parameter INSIDE the integrand (a risk-set threshold, a covariate level), the
    values ``a`` held at the enclosing scope (the observation's starred values, or
    a ``Held`` alias) and never an integrated coordinate -- is ``N(a)``. Exact
    symbolic equality of the integrands; every assignment of the parameters to
    the held values is tried and exactly one must match.        [definition]
``tower_named``
    ``E[H k(B) + r(B) | C] = E[N(B) k(B) + r(B) | C]`` for a registered
    NON-LEAF ``N := E[H | B, C]`` whose fixed levels are exactly the atom's
    conditioning ``C`` (same population, same arm), ``B`` integrated by the
    atom, ``H`` entering linearly.                       [tower property]
``population``
    A pmf registered for ONE population, ``P(V = v | C, S = s₀)``, factorises a
    joint head ``f_{S,C,V}(s, c, v) = P(V = v | C = c, S = s₀) f_{S,C}(s₀, c)``
    only where the head's ``S`` IS ``s₀`` -- never across populations -- and
    only when exactly one registered pmf does. A pmf with no conditioning names
    the marginal head of its coordinate.   [definition of a conditional pmf]
``selection``
    For a binary population indicator ``S`` (fixed at one level ``s₀`` by the
    population-specific pmfs) and the registered selection model
    ``P(S = 1 | C)``: ``f_{S,C}(1 − s₀, c) = [P(S = 1 − s₀ | c) / P(S = s₀ | c)]
    f_{S,C}(s₀, c)``. The ONLY rule that relates the populations, and only
    through the selection model's own definition.
                                       [definition of a pmf; P(S = s₀ | c) > 0]
``fubini``
    Two registered iterated means over the SAME product measure --
    ``N₁(f) = E[D₁(X, f) | f, C₁]`` with ``D₁(x; f) = E[h(Y, x) | f, C₂]`` and
    ``N₂(f) = E[D₂(Y, f) | f, C₂]`` with ``D₂(y; f) = E[h(X, y) | f, C₁]``,
    neither law conditioning on the other's variable -- are one function; every
    call is spelled by the name that sorts first (checked on the DEFINITIONS,
    never on an expression).                  [Fubini–Tonelli; integrability]

When a pmf factorisation ``f_{C,V}(c, v) = P(V = v | C = c) f_C(c)`` needs a
marginal head the derivation did not record, one is introduced under the name
``f_<C>``; it must cancel, and one left in the closed form is reported as
unrecognised. So must a definition declared ``auxiliary`` (not one of the
source's objects -- e.g. ``P(A = a | S = s₀)`` for Bayes' denominator).

Order: atoms are NAMED by their definitions (``leaf``, ``held``, then
``recognise`` atom by atom) before ``tower``/``bayes`` rewrite them -- Bayes'
rule turns ``E[b | S = 0, W, A = 0]`` into a valid ratio that no definition
matches any more.

Atoms that match nothing are left exactly as they are and reported, so a
caller can never mistake a partial closure for a complete one.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import sympy as sp

from .symbols import JOINT_DENSITY, Expectation, Held

__all__ = ["ClosureResult", "NuisanceDefinition", "close_conditional_means",
           "definitions_from_nuisances", "instantiate_calls", "RULES"]

#: The rules, by name, with the assumption each needs. A caller records the
#: names that fired and these assumptions next to the closed form.
RULES: Dict[str, str] = {
    "leaf": "definition of a registered conditional mean",
    "binary": "the declared binary coordinates take values in {0, 1}; "
              "definition of a conditional pmf (which sums to one over {0, 1})",
    "refine": "tower property; Bayes' rule for the conditional law of the "
              "refining coordinates (densities positive where divided)",
    "linear": "linearity of conditional expectation (integrability)",
    "recognise": "definition of a registered conditional mean / of the target",
    "tower": "tower property: E[T k(B) | C] = E[E[T | B, C] k(B) | C] for a registered "
             "N := E[T | B, C] (integrability)",
    "bayes": "Bayes' rule for a binary conditioning coordinate V: E[h(B) | V = v, C] = "
             "E[h(B) P(V = v | B, C) | C] / P(V = v | C) (P(V = v | C) > 0)",
    "held": "definition of a registered conditional mean read at a HELD coordinate: "
            "E[h(V, x) | C] with x held (neither integrated nor conditioned on) is "
            "N(x, c) for N(x; C) := E[h(V, x) | C], x not among N's conditioning coordinates",
    "held_family": "definition of a registered mean family indexed by parameters inside its "
                   "integrand: E[h(V; a)] with a held (the observation's values or a Held "
                   "alias, never integrated) is N(a) for N(t) := E[h(V; t)] (exact equality)",
    "tower_named": "tower property: E[H k(B) | C] = E[N(B) k(B) | C] for a registered "
                   "N := E[H | B, C] with C exactly N's fixed levels (integrability)",
    "population": "definition of a population-specific conditional pmf: "
                  "f_{S,C,V}(s0, c, v) = P(V = v | C = c, S = s0) f_{S,C}(s0, c), only at "
                  "the definition's own level s0",
    "selection": "selection odds for a binary population indicator S: f_{S,C}(s1, c) = "
                 "P(S = s1 | C = c) / P(S = s0 | C = c) f_{S,C}(s0, c) (P(S = s0 | C) > 0)",
    "fubini": "Fubini-Tonelli for two registered iterated means over the same product "
              "measure (integrability)",
}


@dataclass(frozen=True)
class NuisanceDefinition:
    """A registered nuisance's DEFINITION.

    ``kind == "mean"``: ``name(params; free) := E[target | free, fixed]``, where a
    fixed value may be one of ``params`` (a family indexed by a level).
    ``kind == "pmf"``: ``name(level; free) := P(target = level | free, fixed)``;
    a fixed level (``S = 0``) makes it the pmf of ONE population.
    ``auxiliary``: not one of the source's objects; it must cancel, and one
    left in a closed form is reported as unrecognised.

    Call order: the parameters first, then the history. For an unparameterised
    nuisance the history is sorted by name, as the compiler unfolds it
    (:func:`autoeif._pipeline.compiler._unfold_nuisance_atoms`). For a
    parameterised one it is the refolder's slot order -- the plain-symbol
    entries of ``given`` in order, then the ``RV`` entries in order
    (``autoeif._pipeline.refolder``, the pattern ``slots``) -- which is
    ``given`` order whenever ``given`` is uniform, as it is for
    :func:`autoeif.sequential_intervention_model`. (The compiler refuses
    history arguments on a parameterised call, so it fixes no order there.)
    """

    name: str
    target: sp.Expr
    free: Tuple[sp.Symbol, ...]
    fixed: Tuple[Tuple[sp.Symbol, sp.Expr], ...]
    params: Tuple[sp.Symbol, ...] = ()
    kind: str = "mean"
    auxiliary: bool = False

    @property
    def head(self):
        return sp.Function(self.name)

    @property
    def variables(self) -> frozenset:
        return frozenset(self.free) | frozenset(v for v, _ in self.fixed)

    @property
    def is_leaf(self) -> bool:
        return self.kind == "mean" and isinstance(self.target, sp.Symbol)

    def bind(self, cond: Mapping[sp.Symbol, sp.Expr]) -> Optional[Dict[sp.Symbol, sp.Expr]]:
        """``{param: value}`` if an atom conditioning on ``cond`` is THIS
        definition's conditioning (same coordinates; a fixed value equal, or
        bound to a parameter consistently), else ``None``."""
        if self.variables != frozenset(cond):
            return None
        binding: Dict[sp.Symbol, sp.Expr] = {}
        for v, val in self.fixed:
            if val in self.params:
                if binding.get(val, cond[v]) != cond[v]:
                    return None
                binding[val] = cond[v]
            elif cond[v] != val:
                return None
        return binding

    def instance(self, cond: Mapping[sp.Symbol, sp.Expr], binding: Mapping,
                 defs: Sequence["NuisanceDefinition"]) -> sp.Expr:
        """``target`` at the atom: parameters bound, bare calls of
        parameterised nuisances given their history from this scope, free
        coordinates set to the atom's values."""
        scope = {v: cond[v] for v in self.variables}
        t = self.target.xreplace(dict(binding))
        t = instantiate_calls(t, scope, defs)
        return t.xreplace({v: cond[v] for v in self.free})

    def call(self, cond: Mapping[sp.Symbol, sp.Expr],
             binding: Optional[Mapping] = None) -> sp.Expr:
        binding = dict(binding or {})
        return self.head(*[binding[p] for p in self.params], *[cond[v] for v in self.free])


def instantiate_calls(expr: sp.Expr, scope: Mapping[sp.Symbol, sp.Expr],
                      defs: Sequence[NuisanceDefinition]) -> sp.Expr:
    """A BARE call ``N(level)`` of a parameterised nuisance reads its history
    from the enclosing scope; write it out as
    ``N(level, h₁, …)`` with each history coordinate's value in ``scope`` (a
    coordinate the scope does not fix stays itself -- bound by the average)."""
    by_name = {d.name: d for d in defs if d.params}
    rep = {}
    for f in expr.atoms(sp.Function):
        d = by_name.get(type(f).__name__)
        if d is not None and len(f.args) == len(d.params):
            rep[f] = d.head(*f.args, *[scope.get(h, h) for h in d.free])
    return expr.xreplace(rep) if rep else expr


@dataclass
class ClosureResult:
    expr: sp.Expr
    rules: List[str] = field(default_factory=list)
    unrecognised: List[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.unrecognised

    @property
    def assumptions(self) -> List[str]:
        return [RULES[r] for r in self.rules]


def _symbol_of(c):
    sym = getattr(c, "symbol", None)
    return sym() if callable(sym) else c


def definitions_from_nuisances(nuisances: Iterable) -> List[NuisanceDefinition]:
    """The conditional-mean definitions among DSL nuisances.

    A nuisance qualifies when its ``expr`` is ``E(target | given)`` with every
    condition a coordinate or ``coordinate == value`` (a parameter, if any, must
    be one of those values), or ``P(V = level | given)`` with ``level`` its one
    parameter. Call order: see :class:`NuisanceDefinition`.
    """
    from .dsl import Expectation as DslExpectation
    from .dsl import Prob

    out: List[NuisanceDefinition] = []
    for n in nuisances:
        e = getattr(n, "expr", None)
        params = tuple(getattr(n, "params", ()) or ())

        def split(given):
            plain: List[sp.Symbol] = []
            rvs: List[sp.Symbol] = []
            fixed: List[Tuple[sp.Symbol, sp.Expr]] = []
            for raw in given:
                c = _symbol_of(raw)
                if isinstance(c, sp.Symbol):
                    (plain if isinstance(raw, sp.Symbol) else rvs).append(c)
                elif isinstance(c, sp.Eq) and isinstance(c.lhs, sp.Symbol):
                    fixed.append((c.lhs, c.rhs))
                else:
                    return None
            # the refolder's slot order: plain symbols first, then RV entries
            return plain + rvs, fixed

        if isinstance(e, Prob):
            ev, parts = e.event, split(e.given)
            if (parts is None or parts[1] or not isinstance(ev, sp.Eq)
                    or not isinstance(ev.lhs, sp.Symbol) or len(params) != 1
                    or ev.rhs != params[0]):
                continue
            out.append(NuisanceDefinition(n.name, ev.lhs, tuple(parts[0]), (), params, "pmf"))
            continue
        if not isinstance(e, DslExpectation) or e.over:
            continue
        target = _symbol_of(e.target)
        parts = split(e.given)
        if not isinstance(target, sp.Expr) or parts is None:
            continue
        free, fixed = parts
        if not free + [v for v, _ in fixed]:
            continue
        if params and not set(params) <= {val for _, val in fixed}:
            continue                     # a parameter that is not a fixed level is not this definition's
        order = tuple(free) if params else tuple(sorted(free, key=lambda s: s.name))
        out.append(NuisanceDefinition(n.name, target, order, tuple(fixed), params))
    return out


# --------------------------------------------------------------------- atoms

def _scope(atom) -> Optional[Tuple[Dict[sp.Symbol, sp.Expr], frozenset]]:
    """``({coordinate: value}, held)`` -- a free coordinate maps to itself."""
    cond: Dict[sp.Symbol, sp.Expr] = {}
    held = []
    for c in atom.args[1:]:
        if isinstance(c, Held):
            held.append(c)
        elif isinstance(c, sp.Symbol):
            cond[c] = c
        elif isinstance(c, sp.Eq) and isinstance(c.lhs, sp.Symbol):
            cond[c.lhs] = c.rhs
        else:
            return None
    return cond, frozenset(held)


#: Nodes that bind or transform a variable: an integral, a sum or product, a
#: derivative, a substitution. Nothing is matched, merged or differentiated
#: through them, and one left in a closed form makes it incomplete (e.g.
#: E[∫ m(1, Z, w) dZ | w], E[∂_Z m(1, Z, w) | w] and E[m(1, Z, w)|_{Z=0} | w]
#: are not phi(1, w) or 0).
_OPAQUE = (sp.Integral, sp.Sum, sp.Product, sp.Derivative, sp.Subs)


def _maximal_atoms(expr) -> List:
    """The outermost Expectation atoms OUTSIDE every opaque node (``_OPAQUE``):
    an atom under an integral sign may depend on that integral's bound
    variable, so it is never merged, named or pulled out of it."""
    out: List = []

    def walk(n):
        if isinstance(n, Expectation):
            out.append(n)
            return
        if isinstance(n, _OPAQUE):
            return
        for a in n.args:
            walk(a)

    walk(expr)
    return list(dict.fromkeys(out))


def _opaque_nodes(expr) -> List:
    """The outermost opaque nodes (``_OPAQUE``): held whole as placeholders, so
    neither a substitution nor a derivative ever reaches under their binders."""
    out: List = []

    def walk(n):
        if isinstance(n, _OPAQUE):
            out.append(n)
            return
        for a in n.args:
            walk(a)

    walk(expr)
    return list(dict.fromkeys(out))


def _fresh_aliases(pairs: Mapping[sp.Symbol, sp.Expr]):
    """``(fresh, back)``: every held alias respelled as a fresh Dummy, and the map
    from each Dummy to the enclosing-scope coordinate whose value it holds."""
    fresh = {a: sp.Dummy(f"held_{a.name}") for a in pairs}
    back = {fresh[a]: c for a, c in pairs.items()}
    return fresh, back


def _rebuild(expr, fn):
    """Bottom-up rebuild, applying ``fn`` to every Expectation after its args."""
    if not expr.args:
        return expr
    new = expr.func(*[_rebuild(a, fn) for a in expr.args])
    return fn(new) if isinstance(new, Expectation) else new


class _Closer:
    def __init__(self, defs, bindings, binary, coordinates, target, psi):
        self.introduced: set = set()
        self.introduced_coords: Dict[str, Tuple[str, ...]] = {}
        self.defs = list(defs)
        self.bindings = dict(bindings or {})
        self.binary = {s for s in coordinates if s.name in set(binary)}
        self.coords = frozenset(coordinates)
        self.target = target
        self.psi = psi
        self.fired: List[str] = []

    def _fire(self, rule):
        if rule not in self.fired:
            self.fired.append(rule)

    def _introduce(self, coords) -> str:
        """A name for the marginal density of ``coords`` when the derivation
        recorded none: the factorisation still holds, and the head must cancel
        -- one left in the closed form is reported as unrecognised."""
        name = "f_" + "_".join(coords)
        if name in {b.name for b in self.bindings.values()}:
            name = name + "_marginal"
        self.introduced.add(name)
        self.introduced_coords[name] = tuple(coords)
        return name

    def _binding(self, names: Iterable[str]):
        want = set(names)
        hits = [b for b in self.bindings.values() if set(b.coordinates) == want]
        return hits[0] if len(hits) == 1 else None

    # -- leaf -------------------------------------------------------------
    def leaf(self, expr):
        def fn(e):
            if not isinstance(e.args[0], sp.Symbol):
                return e
            sc = _scope(e)
            if sc is None or sc[1]:
                return e
            cond, _ = sc
            for d in self.defs:
                if d.target != e.args[0]:
                    continue
                if d.is_leaf:
                    binding = d.bind(cond)
                    if binding is not None:
                        self._fire("leaf")
                        return d.call(cond, binding)
                elif (d.kind == "pmf" and d.target in self.binary
                      and d.bind(cond) is not None):
                    # E[V | C] = P(V = 1 | C) for a binary V (same population)
                    self._fire("leaf")
                    self._fire("binary")
                    return d.call(cond, {d.params[0]: sp.Integer(1)})
            return e
        return _rebuild(expr, fn)

    # -- binary -----------------------------------------------------------
    def binary_rules(self, expr):
        expr = self._population_rules(expr)
        selection = self._selection()
        rep = {}
        for d in self.defs:
            if d.kind != "pmf" or not d.free or d.fixed:
                continue
            if selection is not None and d is selection[0]:
                continue                 # relates the populations: ``selection`` only
            names = [v.name for v in d.free]
            joint = self._binding(names + [d.target.name])
            if joint is None:
                continue
            marg = self._binding(names)
            mcoords = (tuple(marg.coordinates) if marg is not None
                       else tuple(c for c in joint.coordinates if c != d.target.name))
            mname = marg.name if marg is not None else self._introduce(mcoords)
            for f in expr.atoms(sp.Function):
                if type(f).__name__ != joint.name or len(f.args) != len(joint.coordinates):
                    continue
                vals = dict(zip(joint.coordinates, f.args))
                level = vals[d.target.name]
                if not getattr(level, "is_number", False):
                    continue
                cond = {v: vals[v.name] for v in d.free}
                fm = sp.Function(mname)(*[vals[c] for c in mcoords])
                # f_{C,V}(c, v) = P(V = v | C = c) f_C(c): the definition of a pmf
                if d.target in self.binary and level == 0:
                    pv = 1 - d.call(cond, {d.params[0]: sp.Integer(1)})
                else:
                    pv = d.call(cond, {d.params[0]: level})
                rep[f] = pv * fm
        # A binary coordinate's pmf sums to one: P(V = 0 | C) = 1 − P(V = 1 | C).
        # Applied to every such atom, so both sides of a comparison share ONE
        # spelling of the treatment mechanism.
        pmfs = {d.name: d for d in self.defs if d.kind == "pmf" and d.target in self.binary}
        for f in expr.atoms(sp.Function):
            d = pmfs.get(type(f).__name__)
            if d is not None and len(f.args) == 1 + len(d.free) and f.args[0] == 0:
                rep[f] = 1 - d.head(1, *f.args[1:])
        for d in self.defs:
            if d.kind != "mean":
                continue
            if not (d.is_leaf and d.target in self.binary and not d.fixed and d.free
                    and not d.params):
                continue
            names = [v.name for v in d.free]
            joint = self._binding(names + [d.target.name])
            marg = self._binding(names)
            if joint is None or marg is None:
                continue
            for f in expr.atoms(sp.Function):
                if type(f).__name__ != joint.name or len(f.args) != len(joint.coordinates):
                    continue
                vals = dict(zip(joint.coordinates, f.args))
                level = vals[d.target.name]
                if level not in (0, 1):
                    continue
                if f in rep:
                    continue                  # already factorised by a pmf definition
                by_sym = {v: vals[v.name] for v in d.free}
                fm = sp.Function(marg.name)(*[vals[c] for c in marg.coordinates])
                p = d.call(by_sym)
                rep[f] = (p if level == 1 else 1 - p) * fm
        for k in expr.atoms(sp.KroneckerDelta):
            a, b = k.args
            lvl, other = (a, b) if a.is_number else (b, a)
            if not (isinstance(other, sp.Symbol) and lvl in (0, 1)):
                continue
            base = other.name[:-5] if other.name.endswith("_star") else other.name
            if base in {s.name for s in self.binary}:
                rep[k] = other if lvl == 1 else 1 - other
        if rep:
            self._fire("binary")
            expr = expr.xreplace(rep)
        return expr

    def binary_powers(self, expr):
        stars = {s for s in expr.free_symbols
                 if s.name.endswith("_star") and s.name[:-5] in {b.name for b in self.binary}}
        if not stars:
            return expr
        num, den = sp.fraction(sp.together(expr))
        num = sp.expand(num)
        rep = {p: p.base for p in num.atoms(sp.Pow)
               if p.base in stars and p.exp.is_Integer and p.exp > 1}
        if rep:
            self._fire("binary")
            num = sp.expand(num.xreplace(rep))
        return num / den

    # -- population-specific pmfs and the selection model ------------------
    def _head_coords(self, f) -> Optional[Tuple[str, ...]]:
        """A density head's coordinates: its recorded MEANING, or those an
        introduced marginal was made for (never read off its name)."""
        name = type(f).__name__
        coords = next((tuple(b.coordinates) for b in self.bindings.values()
                       if b.name == name), None)
        if coords is None:
            coords = self.introduced_coords.get(name)
        if coords is None or len(coords) != len(f.args):
            return None
        return coords

    def _selection(self):
        """``(c, S, s₀)``: the ONE registered pmf ``c`` of a binary ``S`` with no
        fixed level, where the population-specific pmfs fix ``S`` at exactly one
        level ``s₀`` -- the selection model. ``None`` otherwise."""
        levels: Dict[sp.Symbol, set] = {}
        for d in self.defs:
            if d.kind == "pmf":
                for v, val in d.fixed:
                    levels.setdefault(v, set()).add(val)
        found = []
        for d in self.defs:
            if d.kind != "pmf" or d.fixed or not d.free or d.target not in self.binary:
                continue
            lv = levels.get(d.target, set())
            if len(lv) == 1 and next(iter(lv)) in (0, 1):
                found.append((d, d.target, next(iter(lv))))
        return found[0] if len(found) == 1 else None

    def _population_rules(self, expr):
        """``selection``, ``population`` and the marginal pmf, to a fixed point
        (each factorisation leaves a head the next one names); a no-op unless a
        population-specific pmf is registered."""
        if not any(d.kind == "pmf" and d.fixed for d in self.defs):
            return expr
        for _ in range(12):
            rep = {}
            for f in expr.atoms(sp.Function):
                new = self._population_factor(f)
                if new is not None:
                    rep[f] = new
            if not rep:
                break
            expr = expr.xreplace(rep)
        return expr

    def _population_factor(self, f):
        coords = self._head_coords(f)
        if coords is None:
            return None
        vals = dict(zip(coords, f.args))
        names = set(coords)
        sel = self._selection()
        if sel is not None:
            c, S, s0 = sel
            if (names == {v.name for v in c.free} | {S.name}
                    and vals[S.name] in (0, 1) and vals[S.name] != s0):
                # f_{S,C}(s₁, c) = P(S = s₁ | c) / P(S = s₀ | c) · f_{S,C}(s₀, c)
                p1 = c.call({v: vals[v.name] for v in c.free}, {c.params[0]: sp.Integer(1)})
                odds = p1 / (1 - p1) if s0 == 0 else (1 - p1) / p1
                self._fire("selection")
                return odds * type(f)(*[sp.Integer(s0) if n == S.name else vals[n]
                                        for n in coords])
        cands = []
        for d in self.defs:
            if d.kind != "pmf" or not d.fixed:
                continue
            if names != {v.name for v in d.variables} | {d.target.name}:
                continue
            if any(vals[v.name] != val for v, val in d.fixed):
                continue                                   # another population
            if d.target in self.binary and vals[d.target.name] not in (0, 1):
                continue
            cands.append(d)
        if not cands:
            return self._marginal_pmf(coords, vals)
        if len(cands) > 1:
            return None                         # two pmfs would factor this head: refuse
        d = cands[0]
        level = vals[d.target.name]
        mcoords = tuple(n for n in coords if n != d.target.name)
        marg = self._binding(list(mcoords))
        mname = marg.name if marg is not None else self._introduce(mcoords)
        mc = tuple(marg.coordinates) if marg is not None else mcoords
        fm = sp.Function(mname)(*[vals[n] for n in mc])
        cond = {v: vals[v.name] for v in d.free}
        # f_{S,C,V}(s₀, c, v) = P(V = v | C = c, S = s₀) f_{S,C}(s₀, c)
        if d.target in self.binary and level == 0:
            pv = 1 - d.call(cond, {d.params[0]: sp.Integer(1)})
        else:
            pv = d.call(cond, {d.params[0]: level})
        self._fire("population")
        return pv * fm

    def _marginal_pmf(self, coords, vals):
        """``f_V(v) = P(V = v)`` for the ONE registered pmf of ``V`` with no
        conditioning at all."""
        if len(coords) != 1:
            return None
        found = [d for d in self.defs if d.kind == "pmf" and not d.free and not d.fixed
                 and d.target.name == coords[0]]
        if len(found) != 1:
            return None
        d, level = found[0], vals[coords[0]]
        if d.target in self.binary:
            if level not in (0, 1):
                return None
            p1 = d.call({}, {d.params[0]: sp.Integer(1)})
            out = p1 if level == 1 else 1 - p1
        else:
            out = d.call({}, {d.params[0]: level})
        self._fire("population")
        return out

    # -- tower (outcome inside a fixed-level atom) ------------------------
    def tower(self, expr):
        def fn(e):
            sc = _scope(e)
            if sc is None or sc[1]:
                return e
            cond, _ = sc
            if not cond or any(cond[v] == v for v in cond):
                return e
            h = e.args[0]
            ivars = self.integration_variables(cond)
            for d in self.defs:
                if not d.is_leaf or d.target not in ivars or not h.has(d.target):
                    continue
                T = d.target
                if sp.diff(h, T).has(T):
                    continue                                   # not linear in T
                need = frozenset(cond) | ((h.free_symbols & ivars) - {T})
                if not (need <= d.variables <= (frozenset(cond) | ivars) - {T}):
                    continue
                binding: Dict[sp.Symbol, sp.Expr] = {}
                ok = True
                for v, val in d.fixed:
                    if v not in cond:
                        ok = False
                    elif val in d.params:
                        ok = ok and binding.get(val, cond[v]) == cond[v]
                        binding[val] = cond[v]
                    elif cond[v] != val:
                        ok = False
                if not ok or any(v in cond and cond[v] == v for v in d.free):
                    continue
                at = {v: cond.get(v, v) for v in d.free}
                self._fire("tower")
                return Expectation(h.xreplace({T: d.call(at, binding)}), *e.args[1:])
            return e
        return _rebuild(expr, fn)

    # -- tower through a registered NON-LEAF mean ---------------------------
    def tower_named(self, expr):
        def fn(e):
            sc = _scope(e)
            if sc is None or sc[1]:
                return e
            cond, _ = sc
            if not cond or any(cond[v] == v for v in cond):
                return e
            try:
                return self._tower_named(e, cond)
            except (AttributeError, TypeError, ValueError, NotImplementedError):
                return e                                       # refuse: the atom stays
        return _rebuild(expr, fn)

    def _tower_named(self, e, cond):
        h = e.args[0]
        ivars = self.integration_variables(cond)
        others = _maximal_atoms(h)
        if others:
            return e                     # an unnamed inner atom: nothing to be linear in
        for d in self.defs:
            if d.kind != "mean" or d.is_leaf or d.params or not d.free:
                continue
            if dict(d.fixed) != cond:
                continue             # N's fixed levels are the atom's conditioning, exactly
            B = frozenset(d.free)
            if not B <= ivars:
                continue
            H = instantiate_calls(d.target, {}, self.defs)
            if not h.has(H):
                continue
            X = sp.Dummy("H")
            lin = h.xreplace({H: X})
            k = sp.diff(lin, X)
            if k.has(X) or lin.has(H):
                continue                                       # not linear in H
            r = lin.xreplace({X: sp.S.Zero})
            if (k.free_symbols | r.free_symbols) & (ivars - B):
                continue                 # k, r may see the integrated coordinates only via B
            self._fire("tower_named")
            return Expectation(k * d.call({v: v for v in d.free}) + r, *e.args[1:])
        return e

    # -- bayes (drop a binary conditioning coordinate) ---------------------
    def _pmf(self, V, scope):
        """The ONE registered pmf of ``V`` given exactly ``scope``'s coordinates,
        whose fixed levels (a population) are ``scope``'s values there."""
        found = [d for d in self.defs
                 if d.kind == "pmf" and d.target == V and d.variables == frozenset(scope)
                 and all(scope[v] == val for v, val in d.fixed)]
        return found[0] if len(found) == 1 else None

    def _pmf_value(self, V, v, rest):
        if rest:
            d = self._pmf(V, rest)
            if d is None:
                return None
            p1 = d.call(rest, {d.params[0]: sp.Integer(1)})
            return p1 if v == 1 else 1 - p1
        b = self._binding([V.name])
        return None if b is None else sp.Function(b.name)(v)

    def bayes(self, expr):
        def fn(e):
            sc = _scope(e)
            if sc is None or sc[1]:
                return e
            cond, _ = sc
            if not cond or any(cond[v] == v for v in cond):
                return e
            h = e.args[0]
            ivars = self.integration_variables(cond)
            used = frozenset(h.free_symbols & ivars)
            for V in [v for v in cond if v in self.binary and cond[v] in (0, 1)]:
                if V in h.free_symbols:
                    continue          # the integrand still reads V: dropping it is invalid
                rest = {v: cond[v] for v in cond if v != V}
                num = self._pmf(V, {**rest, **{u: u for u in used}})
                den = self._pmf_value(V, cond[V], rest)
                if num is None or den is None:
                    continue
                pv = num.call({**rest, **{u: u for u in used}}, {num.params[0]: sp.Integer(1)})
                pv = pv if cond[V] == 1 else 1 - pv
                conds = [c for c in e.args[1:] if not (isinstance(c, sp.Eq) and c.lhs == V)]
                self._fire("bayes")
                return Expectation(h * pv, *conds) / den
            return e
        return _rebuild(expr, fn)

    # -- refine -----------------------------------------------------------
    def refine(self, expr):
        def fn(e):
            sc = _scope(e)
            if sc is None or sc[1]:
                return e
            cond, _ = sc
            if not cond or any(cond[v] == v for v in cond):      # fixed levels only
                return e
            cands = []
            for d in self.defs:
                if d.is_leaf or d.kind != "mean" or not frozenset(cond) < d.variables:
                    continue
                fixed = dict(d.fixed)
                if any(v in fixed and fixed[v] not in d.params and fixed[v] != cond[v]
                       for v in cond):
                    continue
                if any(v in d.free for v in cond):
                    continue
                extra = tuple(v for v in d.free if v not in cond)
                if extra and set(extra) <= e.args[0].free_symbols:
                    cands.append(extra)
            cands = list(dict.fromkeys(cands))
            if len(cands) != 1:
                return e
            extra = cands[0]
            s_names = [v.name for v in cond]
            j = self._binding(s_names + [v.name for v in extra])
            fv = self._binding([v.name for v in extra])
            fs = self._binding(s_names)
            if j is None or fv is None or fs is None:
                return e
            at = {**{v.name: cond[v] for v in cond}, **{v.name: v for v in extra}}
            weight = (sp.Function(j.name)(*[at[c] for c in j.coordinates])
                      / (sp.Function(fv.name)(*[at[c] for c in fv.coordinates])
                         * sp.Function(fs.name)(*[at[c] for c in fs.coordinates])))
            inner = Expectation(e.args[0], *extra, *e.args[1:])
            self._fire("refine")
            return Expectation(inner * weight)
        return _rebuild(expr, fn)

    # -- linear + recognise -----------------------------------------------
    def integration_variables(self, cond) -> frozenset:
        return self.coords - frozenset(cond)

    def _call(self, d, cond, binding):
        """``d``'s call; a mean over fixed levels only is a CONSTANT -- named by a
        symbol, the estimand's own ``ψ`` when it carries ``ψ``'s name."""
        if d.params or d.free:
            return d.call(cond, binding)
        if self.psi is not None and self.psi.name == d.name:
            return self.psi
        return sp.Symbol(d.name)

    def recognise(self, integrand, cond, ivars=None):
        ivars = self.integration_variables(cond) if ivars is None else ivars
        g = sp.cancel(sp.together(integrand))
        if g == 0:
            return sp.Integer(0)
        if g.has(*_OPAQUE):
            # An integral inside the integrand may bind a coordinate this atom
            # also integrates; a match under it would be read off the wrong
            # binder (``∫ m(1, Z, w) dZ`` is not ``phi(1, w)``). Refuse.
            return None
        for d in self.defs:
            if d.is_leaf or d.kind != "mean":
                continue
            binding = d.bind(cond)
            if binding is None or any(p not in binding for p in d.params):
                continue                 # an open parameter is read off by recognise_terms
            h = d.instance(cond, binding, self.defs)
            k = sp.cancel(g / h)
            if not (k.free_symbols & ivars):
                self._fire("recognise")
                return k * self._call(d, cond, binding)
        if not cond and self.target is not None and self.psi is not None:
            k = sp.cancel(g / self.target)
            if not (k.free_symbols & self.coords):
                self._fire("recognise")
                return k * self.psi
        return self.recognise_terms(g, cond, ivars)

    def recognise_terms(self, g, cond, ivars):
        """``E[Σ_j k_j h_j + r | S] = Σ_j k_j N_j(s) + r`` when each ``h_j`` is a
        registered ``N_j``'s integrand at this scope (a parameter the scope does
        not fix read off the matched call), every ``k_j`` and ``r`` free of the
        integration variables. Refuses unless EVERY term is accounted for.

        A parameter read off a call must itself be free of the integration
        variables: ``E[m(A, Z, w) | W = w]`` averages over ``A`` and is NOT
        ``phi(A, w)`` (binder capture).
        Any other atom is held as a
        placeholder while differentiating (SymPy cannot differentiate an atom
        with ``Eq`` arguments) and restored before every binder check, so a
        placeholder can never hide a captured variable; any SymPy failure
        refuses (the atom stays)."""
        try:
            return self._recognise_terms(g, cond, ivars)
        except (AttributeError, TypeError, ValueError, NotImplementedError):
            return None

    def _recognise_terms(self, g, cond, ivars):
        found = []
        for d in self.defs:
            if d.is_leaf or d.kind != "mean":
                continue
            fixed = d.bind(cond)
            if fixed is None:
                continue
            open_ = [p for p in d.params if p not in fixed]
            wild = {p: sp.Wild(f"w_{p.name}") for p in open_}
            pattern = d.instance(cond, {**fixed, **wild}, self.defs)
            if not isinstance(pattern, sp.Function):
                continue
            for f in g.atoms(sp.Function):
                m = f.match(pattern)
                if m is None or any(w not in m for w in wild.values()):
                    continue
                vals = {p: sp.sympify(m[wild[p]]) for p in open_}
                if any(v.free_symbols & ivars for v in vals.values()):
                    continue                               # binder capture: refuse
                b = {**fixed, **vals}
                found.append((d.instance(cond, b, self.defs), self._call(d, cond, b)))
        if not found:
            return None
        found = list(dict.fromkeys(found))
        dummies = [sp.Dummy(f"r{i}") for i in range(len(found))]
        others = _maximal_atoms(g)
        hold = {a: sp.Dummy(f"o{i}") for i, a in enumerate(others)}
        back = {v: k for k, v in hold.items()}
        lin = g.xreplace(hold).xreplace({inst: dm for (inst, _), dm in zip(found, dummies)})
        coeffs = [sp.cancel(sp.diff(lin, dm)) for dm in dummies]
        if any(c.free_symbols & set(dummies) for c in coeffs):
            return None                                    # not linear in the instances
        rest = sp.cancel(lin.xreplace({dm: sp.S.Zero for dm in dummies}))
        # The decomposition must REPRODUCE the integrand. Swapping a matched
        # call for a placeholder and differentiating is only valid where the
        # integrand is an ordinary polynomial/rational function of the call; any
        # node that transforms the call's variables breaks that, and so does
        # this check.
        recon = rest + sp.Add(*(c * dm for c, dm in zip(coeffs, dummies)))
        if sp.cancel(sp.together(lin - recon)) != 0:
            return None
        coeffs = [c.xreplace(back) for c in coeffs]
        rest = rest.xreplace(back)
        if any(c.free_symbols & ivars for c in coeffs) or rest.free_symbols & ivars:
            return None
        self._fire("recognise")
        return rest + sp.Add(*(c * call for c, (_, call) in zip(coeffs, found)))

    # -- held coordinates and early naming ------------------------------
    def held(self, expr):
        """``held``: an atom holding ``x`` is ``N(x, c)`` for a registered
        ``N(x; C) := E[h(V, x) | C]``. The held alias is NOT one of the atom's
        integration variables, so it may be read off as ``N``'s parameter; every
        integrated coordinate still may not (the binder guard)."""
        def fn(e):
            sc = _scope(e)
            if sc is None or not sc[1]:
                return e
            cond, held = sc
            pairs = {hd.alias: hd.coordinate for hd in held}
            if (set(pairs) | set(pairs.values())) & set(cond):
                return e
            # A held value is a PARAMETER: respell it with a fresh symbol, so it
            # can never be identified with a coordinate a definition averages
            # out -- `Held(Z)` names its value with the coordinate's own symbol,
            # and E[u(Z, w) | …, Held(Z)] (the value u(Z, w)) is NOT the mean
            # ū(w) = E[u(Z, w) | …].
            fresh, back = _fresh_aliases(pairs)
            ivars = self.integration_variables(cond) - frozenset(pairs)
            try:
                named = self.recognise(e.args[0].xreplace(fresh), cond, ivars)
            except (AttributeError, TypeError, ValueError, NotImplementedError):
                return e
            if named is None or named.free_symbols & set(pairs):
                return e
            self._fire("held")
            return named.xreplace(back)
        return _rebuild(expr, fn)

    def held_family(self, expr):
        """``held_family``: an UNCONDITIONAL atom ``E[h(V; a)]`` is ``N(a)`` for a
        registered family ``N(t) := E[h(V; t)]`` -- no conditioning, parameters
        inside the integrand -- when exactly one assignment of ``N``'s parameters
        to the atom's HELD values makes the integrands equal. Held values are the
        observation's starred symbols and ``Held`` aliases; an integrated
        coordinate is never one, so it can never be read off as a parameter."""
        # A parameter the integrand does not mention would match ANY value: not
        # a family indexed by it, so never read off.
        fams = [d for d in self.defs if d.kind == "mean" and d.params
                and not d.free and not d.fixed
                and all(p in d.target.free_symbols for p in d.params)]
        if not fams:
            return expr

        def canon(x):
            # One spelling for every applied undefined function (a registered
            # nuisance and a definition's fresh head of the same name).
            rep = {f: sp.Function(type(f).__name__)(*f.args)
                   for f in x.atoms(sp.Function)
                   if isinstance(f, sp.core.function.AppliedUndef)}
            return sp.expand(x.xreplace(rep) if rep else x)

        def fn(e):
            sc = _scope(e)
            if sc is None or sc[0]:
                return e                             # conditional: not this rule
            pairs = {hd.alias: hd.coordinate for hd in sc[1]}
            # Held aliases respelled as fresh symbols: a
            # definition's integrated coordinate can then never be matched by a
            # held value that happens to share its name.
            fresh, back = _fresh_aliases(pairs)
            body = e.args[0].xreplace(fresh)
            if body.free_symbols & set(pairs):
                return e
            values = sorted((v for v in body.free_symbols if isinstance(v, sp.Symbol)
                             and (v in back or v.name.endswith("_star"))),
                            key=lambda v: v.name)
            if not values:
                return e
            body_c = canon(body)
            matches = []
            for d in fams:
                if len(d.params) > len(values):
                    continue
                for perm in itertools.permutations(values, len(d.params)):
                    target = instantiate_calls(d.target.xreplace(dict(zip(d.params, perm))),
                                               {}, self.defs)
                    if canon(body_c - canon(target)) == 0:
                        matches.append((d, perm))
            if len(matches) != 1:
                return e
            d, perm = matches[0]
            self._fire("held_family")
            return d.head(*[back.get(v, v) for v in perm])
        return _rebuild(expr, fn)

    def name_atoms(self, expr):
        """Name every atom that IS a registered definition (a multiple, or a sum
        of multiples), before ``tower``/``bayes`` rewrite it into a valid form no
        definition matches any more."""
        def fn(e):
            sc = _scope(e)
            if sc is None or sc[1]:
                return e
            cond, _ = sc
            try:
                named = self.recognise(e.args[0], cond)
            except (AttributeError, TypeError, ValueError, NotImplementedError):
                return e
            return e if named is None else named
        return _rebuild(expr, fn)

    # -- fubini ----------------------------------------------------------
    def _product_form(self, d):
        """``(H, laws)`` when ``d`` is ``N(f) := E[D(X, f) | f, C₁]`` with
        ``D(x; f) := E[h(Y, x) | f, C₂]`` over a PRODUCT measure (neither law
        conditions on the other's variable): ``H = h(Y, X)`` and ``laws`` the
        set of ``(integrated coordinates, conditioning)``."""
        if d.kind != "mean" or d.params or not d.free or not isinstance(d.target, sp.Function):
            return None
        inner = [x for x in self.defs if x.name == type(d.target).__name__]
        if len(inner) != 1:
            return None
        inner = inner[0]
        if inner.kind != "mean" or len(inner.params) != 1 or inner.free != d.free:
            return None
        X, hist = d.target.args[0], d.target.args[1:]
        if tuple(hist) != tuple(d.free) or X not in self.coords or X in d.variables:
            return None
        if X in inner.variables or X in inner.target.free_symbols:
            return None                                    # a kernel, not a product
        H = inner.target.xreplace({inner.params[0]: X})
        # An integrand that reads a coordinate either nest FIXES (or conditions
        # on) outside the shared history reads it at that nest's level, so two
        # nests with equal law sets need not be the same object: no product
        # form then.
        if H.free_symbols & ((d.variables | inner.variables) - frozenset(d.free)):
            return None
        ys = frozenset(H.free_symbols & self.coords) - inner.variables - {X}
        if not ys or ys & d.variables:
            return None
        outer_law = (frozenset({X}), frozenset(d.free), frozenset(d.fixed))
        inner_law = (ys, frozenset(inner.free), frozenset(inner.fixed))
        return H, frozenset({outer_law, inner_law})

    def fubini(self, expr):
        forms = {}
        for d in self.defs:
            pf = self._product_form(d)
            if pf is not None:
                forms.setdefault((pf, tuple(d.free)), []).append(d.name)
        rep = {}
        for names in forms.values():
            if len(names) < 2:
                continue
            canon = sorted(names)[0]
            for f in expr.atoms(sp.Function):
                if type(f).__name__ in names and type(f).__name__ != canon:
                    rep[f] = sp.Function(canon)(*f.args)
        if rep:
            self._fire("fubini")
            expr = expr.xreplace(rep)
        return expr

    def merge(self, expr):
        atoms = _maximal_atoms(expr)
        if not atoms:
            return expr
        groups: Dict[tuple, List] = {}
        for a in atoms:
            sc = _scope(a)
            if sc is None or sc[1]:
                continue
            key = tuple(sorted(((v.name, str(x)) for v, x in sc[0].items())))
            groups.setdefault(key, []).append(a)
        for members in groups.values():
            cond, _ = _scope(members[0])
            ivars = self.integration_variables(cond)
            dummies = [sp.Dummy(f"e{i}") for i in range(len(members))]
            # Every OTHER atom becomes a commutative placeholder too: SymPy
            # cannot decide commutativity of an atom with an ``Eq`` argument,
            # and Poly refuses anything it cannot decide.
            others = [a for a in _maximal_atoms(expr) if a not in set(members)]
            others += _opaque_nodes(expr)
            hold = {a: sp.Dummy(f"o{i}") for i, a in enumerate(others)}
            back = {v: k for k, v in hold.items()}
            lin = expr.xreplace({**dict(zip(members, dummies)), **hold})
            # Linear in the group iff no partial derivative still mentions a
            # group atom (structural, so it never needs a global together()).
            coeffs = [sp.diff(lin, dm) for dm in dummies]
            if any(c.free_symbols & set(dummies) for c in coeffs):
                continue
            coeffs = [c.xreplace(back) for c in coeffs]
            if any(c.free_symbols & ivars for c in coeffs):
                continue                                   # binder capture: refuse
            rest = lin.xreplace({dm: sp.S.Zero for dm in dummies}).xreplace(back)
            body = sp.Add(*(c * m.args[0] for c, m in zip(coeffs, members)))
            body = self.close_integrand(body, cond)
            self._fire("linear")
            named = self.recognise(body, cond)
            expr = rest + (named if named is not None
                           else Expectation(sp.cancel(sp.together(body)), *members[0].args[1:]))
        return expr

    def close_integrand(self, body, cond):
        body = self.binary_rules(body)
        return self.merge(body)

    def unrecognised(self, expr) -> List[str]:
        left = {str(a) for a in _maximal_atoms(expr)}
        dens = {b.name for b in self.bindings.values()}
        left |= {str(f) for f in expr.atoms(sp.Function) if type(f).__name__ in dens}
        left |= {str(k) for k in expr.atoms(sp.KroneckerDelta)}
        left |= {str(f) for f in expr.atoms(sp.Function) if type(f).__name__ in self.introduced}
        aux = {d.name for d in self.defs if d.auxiliary}
        left |= {str(f) for f in expr.atoms(sp.Function) if type(f).__name__ in aux}
        # An unfolded integral or the generic joint density is not a named
        # object: a closed form that still carries one is not complete.
        left |= {str(i) for i in _opaque_nodes(expr)}
        left |= {str(f) for f in expr.atoms(sp.Function) if isinstance(f, JOINT_DENSITY)}
        return sorted(left)


def close_conditional_means(raw: sp.Expr, *, nuisances: Iterable = (),
                            definitions: Sequence[NuisanceDefinition] = (),
                            bindings: Optional[Mapping] = None,
                            binary: Iterable[str] = (),
                            target: Optional[sp.Expr] = None,
                            psi: Optional[sp.Symbol] = None) -> ClosureResult:
    """Close ``raw`` by the rules in the module docstring.

    ``target`` is the estimand's integrand ``T`` (an unconditional average
    ``E[T]``) and ``psi`` the symbol that names ``E[T]``; both optional.
    Density heads are identified through ``bindings`` (the derivation's
    ``density_bindings``) only.
    """
    defs = list(definitions) + definitions_from_nuisances(nuisances)
    coords = {s for s in sp.preorder_traversal(raw) if isinstance(s, sp.Symbol)}
    names = set()
    for b in (bindings or {}).values():
        names |= set(b.coordinates) | set(b.integrated_out)
    coordinates = {s for s in coords if s.name in names}
    # Every coordinate a definition or an atom names is a coordinate too, so a
    # binder check is never vacuous for want of a density binding (with no
    # bindings every integration-variable check would pass).
    for d in defs:
        coordinates |= set(d.variables)
        if isinstance(d.target, sp.Symbol):
            coordinates.add(d.target)
    for atom in (x for x in sp.preorder_traversal(raw) if isinstance(x, Expectation)):
        sc = _scope(atom)
        if sc is not None:
            coordinates |= set(sc[0])
    if target is not None:
        target = instantiate_calls(target, {}, defs)
    c = _Closer(defs, bindings, binary, coordinates, target, psi)
    if c.target is not None:
        c.target = c.binary_rules(c.target)
    expr = c.leaf(raw)
    expr = c.held(expr)
    expr = c.held_family(expr)
    expr = c.binary_rules(expr)
    expr = c.name_atoms(expr)
    expr = c.tower(expr)
    expr = c.tower_named(expr)
    expr = c.bayes(expr)
    expr = c.binary_rules(expr)
    expr = c.refine(expr)
    expr = c.binary_rules(expr)
    expr = c.merge(expr)
    expr = c.binary_rules(expr)
    expr = c.fubini(expr)
    # Fubini renames heads; an atom it completes is named only now, whatever the
    # coordinates are called.
    expr = c.name_atoms(expr)
    expr = c.binary_rules(expr)
    expr = c.binary_powers(sp.cancel(sp.together(expr)))
    expr = sp.cancel(expr)
    return ClosureResult(expr=expr, rules=list(c.fired), unrecognised=c.unrecognised(expr))
