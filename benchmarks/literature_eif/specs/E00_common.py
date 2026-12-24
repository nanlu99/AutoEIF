"""Family E's notation bridge: giving a *raw*, unrefolded AutoEIF output a
numeric meaning under a finite law.

Why family E needs its own evaluator
------------------------------------
``specs/_atoms.AtomEvaluator`` reads the refolded output syntax of the typed
surface — ``Y_star``, ``Expectation(Y)``, ``pi(Z_star)``. Family E's estimands
are stated on the **DSL** surface as g-formulas over the joint density, and what
comes back is built from three further kinds of atom that ``_atoms`` refuses (as
it should — it reports rather than guesses):

``f_A_L(0, L_star)``
    a joint density/pmf of the named coordinates, evaluated at those arguments;
``f(1, 0, 0, 1)``
    the positional JOINT density ``autoeif.symbols.JOINT_DENSITY`` (the
    undefined function ``f`` over ALL registered random variables) at literal
    values. A fully discrete estimand that the derivation has not collapsed into
    ``Expectation`` atoms comes back as a sum of these. The coordinate that each
    slot stands for is the DSL's RV registration order, which the output does
    not spell when every argument is a literal -- so the case DECLARES it
    (``joint_order=``) and this module refuses the atom otherwise;
``Expectation(Y, L, Eq(A, 1))``
    a *conditional* expectation — bare arguments condition on that coordinate at
    its current binding, ``Eq`` arguments condition on a fixed value;
``Integral(g, (L, -oo, oo))``
    a marginalisation over one coordinate.

This module declares what each of those means under a
:class:`~benchmarks.literature_eif.harness.dgp.FiniteLaw`, and nothing else. It
interprets AutoEIF's *notation*; it never consults AutoEIF's derivation, and it
does not import ``autoeif``. If AutoEIF emitted the wrong ``g`` inside an
``Expectation``, this evaluator faithfully computes the wrong number and the
comparison fails — which is the behaviour a benchmark wants.

The one semantic convention, stated so a reader can disagree with it
-------------------------------------------------------------------
Every coordinate of a finite law is discrete, and the dominating measure is
counting measure on the support. So ``∫ g dv`` is read as ``Σ_v g`` and
``f_A_L(a, l)`` is read as ``P(A = a, L = l)``. That is exactly the reading the
cited papers use for a discrete exposure (Díaz et al. 2023, Theorem 2 case (i)
writes ``g^d_t(a_t|h_t) = Σ_{s_t} 1{d(s_t,h_t) = a_t} g_t(s_t|h_t)``); for a
*continuous* exposure it is an approximation, and the cases that rely on it say
so in their ``NumericPlan.approximation_note``.

``DiracDelta`` is split in two, and the split is the whole point of the family's
negative case. Inside an integral over the variable it sifts —
``∫ g(w) δ(w − w*) dw`` — it is the ordinary sifting identity, and under
counting measure it is a Kronecker delta: the value is ``g(w*)``. Left standing
as a *factor at the observation* — ``δ(A* − c) · h(A*, L*)`` — it is not a
function on the law at all: it is the infinite-mass object the cited source says
every candidate gradient must contain, and this module raises rather than
inventing a number for it. Giving it one would convert the finding into a pass.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Dict, Iterable, Mapping, Optional

import sympy as sp

__all__ = ["FiniteEvaluator", "UnevaluableAtom", "small_denominator_laws"]


class UnevaluableAtom(KeyError):
    """An atom with no declared numeric meaning. Reported, never guessed at."""


def small_denominator_laws(coords, values, weight_sets):
    """Laws with hand-chosen masses over a *small* common denominator.

    Not cosmetic. The runner normalises AutoEIF's substituted output with
    ``sympy.nsimplify`` before comparing it. On an exact rational with a
    twenty-digit denominator — which is what
    :func:`~benchmarks.literature_eif.harness.dgp.random_laws` produces once a
    formula has divided a few conditional expectations by each other —
    ``nsimplify`` returns a *radical* expression that agrees to fifteen digits
    (``-5·2^(41/192)·3^(21/64)·5^(109/288)·7^(113/288)/42`` was one), and the
    exact comparison then cannot complete at all. Keeping every mass a small
    multiple of one small denominator keeps every intermediate value exactly
    representable, and the laws stay genuinely dependent — the weights are not a
    product, so no conditional structure is flattened.

    ``weight_sets`` is one list of positive integer weights per law, in the
    order of ``itertools.product(*[values[c] for c in coords])``.
    """
    import itertools

    from ..harness.dgp import FiniteLaw

    atoms = tuple(itertools.product(*[values[c] for c in coords]))
    out = []
    for i, weights in enumerate(weight_sets):
        if len(weights) != len(atoms):
            raise ValueError(
                f"law {i}: {len(weights)} weights for {len(atoms)} support points")
        if any(w <= 0 for w in weights):
            raise ValueError(f"law {i}: every support point needs positive mass, "
                             f"or conditional nuisances are undefined there")
        total = sum(weights)
        out.append(FiniteLaw(
            tuple(coords),
            tuple(tuple(Fraction(v) for v in a) for a in atoms),
            tuple(Fraction(w, total) for w in weights),
            name=f"law{i}",
        ))
    return out


def _F(x) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(x)


class FiniteEvaluator:
    """Evaluate a raw DSL-surface EIF expression under one finite law.

    Parameters
    ----------
    law
        The finite law. Expectations and marginalisations are exact sums.
    obs
        The observation the ``*_star`` point-mass symbols refer to.
    scalars
        ``{symbol_name: Fraction}`` for the intervention's own parameters
        (``delta``, ``epsilon``, ``c``). Declared by the case, so a reader sees
        which free symbols are constants of the problem rather than data.
    """

    def __init__(self, law, obs: Mapping[str, Fraction],
                 scalars: Optional[Mapping[str, Fraction]] = None,
                 functions: Optional[Mapping[str, Callable[..., Fraction]]] = None,
                 joint_order: Optional[Iterable[str]] = None) -> None:
        self.law = law
        #: Coordinate of each slot of the positional joint pmf ``f(...)``, i.e.
        #: the case's RV registration order. ``None`` (the default) declines the
        #: positional atom rather than assuming an order; a wrong declaration
        #: gives a wrong number and the comparison fails, never a spurious pass.
        self.joint_order = None if joint_order is None else tuple(joint_order)
        if self.joint_order is not None and (
                len(self.joint_order) != len(set(self.joint_order))
                or set(self.joint_order) != set(law.coords)):
            raise ValueError(
                f"joint_order {self.joint_order} is not a permutation of the "
                f"law's coordinates {tuple(law.coords)}")
        self.obs = {k: _F(v) for k, v in obs.items()}
        self.scalars = {k: _F(v) for k, v in (scalars or {}).items()}
        #: ``{printed_name: fn(evaluated_args, scope) -> Fraction}`` for named
        #: nuisance functions the case declares (a risk set ``S0(t)``, a stage
        #: regression ``m_2(a)`` whose history is read from ``scope``).
        #: Declared by the case so the identification is visible there.
        self.functions = dict(functions or {})
        self.coords = set(law.coords)
        #: coordinates currently bound by an enclosing Integral/Expectation. A
        #: Dirac delta sifts only against one of these; see ``value``.
        self._bound: set = set()

    # ------------------------------------------------------------- helpers

    def _symbol(self, sym: sp.Symbol, env: Mapping[str, Fraction]) -> Fraction:
        name = sym.name
        if name in env:
            return _F(env[name])
        if name.endswith("_star"):
            coord = name[: -len("_star")]
            if coord in self.obs:
                return self.obs[coord]
        if name in self.scalars:
            return self.scalars[name]
        raise UnevaluableAtom(f"symbol {name!r} has no declared meaning")

    def _density(self, atom: sp.Expr, env) -> Fraction:
        """``f_A_L(a, l)`` → P(A = a, L = l) under counting measure."""
        parts = atom.func.__name__.split("_")[1:]
        if not parts or any(p not in self.coords for p in parts):
            raise UnevaluableAtom(
                f"density atom {atom} names coordinates {parts} that are not "
                f"coordinates of the law"
            )
        if len(parts) != len(atom.args):
            raise UnevaluableAtom(f"density atom {atom}: arity mismatch")
        values = {c: self.value(a, env) for c, a in zip(parts, atom.args)}
        return self.law.marginal_prob(values)

    def _joint_density(self, atom: sp.Expr, env) -> Fraction:
        """``f(a_1, ..., a_n)`` → P(O_1 = a_1, ..., O_n = a_n) under counting measure.

        ``O_i`` is the coordinate the case declared for slot ``i``. Arguments may
        be literals, ``*_star`` observation symbols, or coordinates bound by an
        enclosing sum/expectation; a value outside the support has mass zero.
        """
        if self.joint_order is None:
            raise UnevaluableAtom(
                f"positional joint density {atom}: the case declares no joint_order, "
                f"so which coordinate each slot stands for is not known")
        if len(atom.args) != len(self.joint_order):
            raise UnevaluableAtom(
                f"positional joint density {atom}: {len(atom.args)} arguments for "
                f"{len(self.joint_order)} declared coordinates {self.joint_order}")
        values = {c: self.value(a, env) for c, a in zip(self.joint_order, atom.args)}
        return self.law.marginal_prob(values)

    def _expectation(self, atom: sp.Expr, env) -> Fraction:
        """``Expectation(g, cond, ...)`` → E_P[g | conds].

        A bare coordinate argument conditions on that coordinate at its current
        binding (an outer integration variable, or the observation); an ``Eq``
        argument conditions on the stated value. Every coordinate that is *not*
        conditioned on is integrated out — it is bound by the expectation.
        """
        target, conds = atom.args[0], atom.args[1:]
        fixed: Dict[str, Fraction] = {}
        #: Coordinates the atom HOLDS: not integrated, not conditioned on.
        #: They keep the value the enclosing scope gave them while the
        #: averaging runs under the conditional law given ``fixed`` alone --
        #: which is what makes the atom a cross-world object rather than a
        #: deeper conditioning. See ``autoeif.symbols.Held``.
        held: Dict[str, Fraction] = {}
        #: ``Held(alias, coordinate)``: the body spells the enclosing scope's
        #: value of ``coordinate`` as ``alias`` while integrating its own copy
        #: of ``coordinate``. The alias is bound to that value; the coordinate
        #: is NOT excluded from integration.
        aliased: Dict[str, Fraction] = {}
        for cond in conds:
            if getattr(getattr(cond, "func", None), "__name__", "") == "Held":
                alias = cond.args[0]
                coord = cond.args[1] if len(cond.args) == 2 else alias
                if alias == coord:
                    if not (isinstance(coord, sp.Symbol) and coord.name in self.coords):
                        raise UnevaluableAtom(
                            f"{atom}: held argument {coord} is not a coordinate")
                    held[coord.name] = self.value(coord, env)
                else:
                    # The enclosing value may already be the observation
                    # (``T_star``) or a bound coordinate; either evaluates.
                    aliased[alias.name] = self.value(coord, env)
                continue
            if isinstance(cond, sp.Symbol):
                if cond.name not in self.coords:
                    raise UnevaluableAtom(
                        f"{atom}: conditioning argument {cond} is not a coordinate")
                fixed[cond.name] = self.value(cond, env)
            elif isinstance(cond, sp.Equality):
                lhs, rhs = cond.lhs, cond.rhs
                if not (isinstance(lhs, sp.Symbol) and lhs.name in self.coords):
                    raise UnevaluableAtom(f"{atom}: cannot read condition {cond}")
                fixed[lhs.name] = self.value(rhs, env)
            else:
                raise UnevaluableAtom(f"{atom}: cannot read condition {cond}")

        def matches(o) -> bool:
            return all(_F(o[k]) == v for k, v in fixed.items())

        denom = self.law.prob(matches)
        if denom == 0:
            raise ZeroDivisionError(
                f"{atom}: conditioning on a probability-zero event")
        total = Fraction(0)
        bound = self.coords - set(fixed) - set(held)
        added = bound - self._bound
        self._bound |= added
        try:
            for o, mass in self.law.support():
                if mass == 0 or not matches(o):
                    continue
                inner = {**dict(env), **{k: _F(v) for k, v in o.items()}}
                # The law's own value for a held coordinate is overwritten by
                # the one the enclosing scope supplied: that coordinate is a
                # parameter here, not a variable of integration. An alias is
                # simply bound to the enclosing value under its own name.
                inner.update(held)
                inner.update(aliased)
                total += mass * self.value(target, inner)
        finally:
            self._bound -= added
        return total / denom

    def _integral(self, atom: sp.Expr, env) -> Fraction:
        """Counting sum over listed support values within inclusive bounds.

        SymPy lists the innermost limit first. Bounds may depend on enclosing
        variables, but not on the variable being bound or an inner variable.
        A one-entry limit retains the historical all-support reading.
        """
        body, limits = atom.args[0], atom.args[1:]
        names = []
        for lim in limits:
            if not isinstance(lim, (tuple, sp.Tuple)) or len(lim) not in (1, 3):
                raise UnevaluableAtom(f"{atom}: unsupported integration limit {lim}")
            var = lim[0] if isinstance(lim, (tuple, sp.Tuple)) else lim
            if not (isinstance(var, sp.Symbol) and var.name in self.coords):
                raise UnevaluableAtom(
                    f"{atom}: integration variable {var} is not a coordinate of "
                    f"the law, so the marginalisation has no finite meaning")
            names.append(var.name)
        if len(set(names)) != len(names):
            raise UnevaluableAtom(f"{atom}: repeated integration coordinate")
        for i, lim in enumerate(limits):
            if len(lim) == 3 and any(
                    s.name in names[:i + 1]
                    for endpoint in lim[1:] for s in endpoint.free_symbols):
                raise UnevaluableAtom(f"{atom}: bound depends on an inner or self coordinate")

        def recurse(i: int, acc: Dict[str, Fraction]) -> Fraction:
            if i < 0:
                return self.value(body, {**dict(env), **acc})
            lim = limits[i]
            scope = {**dict(env), **acc}
            low = high = None
            if len(lim) == 3:
                low = None if lim[1] == -sp.oo else self.value(lim[1], scope)
                high = None if lim[2] == sp.oo else self.value(lim[2], scope)
            out = Fraction(0)
            for v in self.law.values(names[i]):
                if (low is None or v >= low) and (high is None or v <= high):
                    out += recurse(i - 1, {**acc, names[i]: v})
            return out

        added = set(names) - self._bound
        self._bound |= added
        try:
            return recurse(len(names) - 1, {})
        finally:
            self._bound -= added

    # ---------------------------------------------------------------- main

    def value(self, expr: sp.Basic, env: Optional[Mapping[str, Fraction]] = None) -> Fraction:
        """The numeric value of ``expr`` under the law. Raises on anything
        whose meaning this module does not declare."""
        env = env or {}
        if isinstance(expr, (int, Fraction)):
            return _F(expr)
        if expr.is_Number:
            return Fraction(sp.Rational(expr))
        if isinstance(expr, sp.Symbol):
            return self._symbol(expr, env)
        if isinstance(expr, sp.Integral):
            return self._integral(expr, env)
        if isinstance(expr, sp.Add):
            return sum((self.value(a, env) for a in expr.args), Fraction(0))
        if isinstance(expr, sp.Mul):
            out = Fraction(1)
            for a in expr.args:
                out *= self.value(a, env)
            return out
        if isinstance(expr, sp.Pow):
            base = self.value(expr.base, env)
            exponent = self.value(expr.exp, env)
            if exponent.denominator != 1:
                raise UnevaluableAtom(f"non-integer power {expr}")
            if base == 0 and exponent < 0:
                raise ZeroDivisionError(f"{expr}: zero base with a negative power")
            return base ** int(exponent)
        name = getattr(getattr(expr, "func", None), "__name__", "")
        if name == "Expectation":
            return self._expectation(expr, env)
        if name == "KroneckerDelta":
            a, b = (self.value(x, env) for x in expr.args)
            return Fraction(1) if a == b else Fraction(0)
        if name == "Heaviside":
            arg = self.value(expr.args[0], env)
            if arg > 0:
                return Fraction(1)
            if arg < 0:
                return Fraction(0)
            return (Fraction(sp.Rational(expr.args[1]))
                    if len(expr.args) > 1 else Fraction(1, 2))
        if name == "DiracDelta":
            arg = expr.args[0]
            sifts = {s.name for s in arg.free_symbols} & self._bound
            if not sifts:
                raise UnevaluableAtom(
                    f"{expr} is not bound by any integral: a Dirac delta left "
                    f"standing at the observation has no value against a finite "
                    f"law, because it is not a function in L2(P) at all. This is "
                    f"the obstruction the negative case is about, not a gap in "
                    f"the evaluator."
                )
            # Sifting against a bound variable: under counting measure the
            # delta is a Kronecker delta, and Σ_w g(w) δ(w − w*) = g(w*).
            return Fraction(1) if self.value(arg, env) == 0 else Fraction(0)
        if name.startswith("f_"):
            return self._density(expr, env)
        if name == "f" and "f" not in self.functions:
            return self._joint_density(expr, env)
        if name in self.functions:
            # The declared function sees its evaluated arguments AND the
            # enclosing scope (the current values of every coordinate), because
            # a named regression ``m_2(a)`` is conditioned on a history that is
            # not among its explicit arguments.
            scope = {**self.obs, **{k: _F(v) for k, v in env.items()}}
            return _F(self.functions[name]([self.value(a, env) for a in expr.args], scope))
        raise UnevaluableAtom(f"atom {expr} ({name or type(expr).__name__}) has "
                              f"no declared meaning")

    def mapping(self, atoms: Iterable[sp.Basic]) -> Dict[str, Fraction]:
        """``{printed_form: value}``, as ``NumericPlan.atom_values`` wants.

        An atom whose meaning is undeclared is left out, so the runner reports
        it as unmapped rather than this class inventing a value for it.

        Callback-free requests are memoised, because the runner asks for the same atoms at every
        observation and again at every step of the von Mises path. The cache
        key includes the law, so a perturbed law never reads a cached value
        from the base law — that would silently turn the derivative check into
        a tautology. An atom with no ``*_star`` symbol does not depend on the
        observation at all (the large marginalising integrals are all of this
        kind), so its key omits the observation and it is computed once per
        law instead of once per observation per step.

        Supplied Python callbacks may depend on scope or mutable state, even
        when an atom has no starred symbols. Neither successes nor failures are
        cached for such requests; callback names/identities cannot certify purity.
        """
        out: Dict[str, Fraction] = {}
        obs_key = tuple(sorted((k, v) for k, v in self.obs.items()))
        for atom in atoms:
            printed = str(atom)
            depends_on_obs = "_star" in printed
            key = (self.law, atom, obs_key if depends_on_obs else None,
                   tuple(sorted(self.scalars.items())), self.joint_order,
                   frozenset(self._bound))
            cacheable = not self.functions
            if cacheable and key in _VALUE_CACHE:
                cached = _VALUE_CACHE[key]
                if cached is not _UNEVALUABLE:
                    out[printed] = cached
                continue
            try:
                value = self.value(atom)
            except (UnevaluableAtom, TypeError, ValueError, ZeroDivisionError,
                    AttributeError, IndexError):
                if cacheable:
                    _VALUE_CACHE[key] = _UNEVALUABLE
                continue
            if cacheable:
                _VALUE_CACHE[key] = value
            out[printed] = value
        return out


#: Sentinel for "this atom has no declared meaning under this law", so a failed
#: evaluation is not retried at every observation.
_UNEVALUABLE = object()

#: Callback-free values only, bound to law, expression, observation/scalars,
#: coordinate order and binder state; see :meth:`FiniteEvaluator.mapping`.
_VALUE_CACHE: Dict[tuple, object] = {}
