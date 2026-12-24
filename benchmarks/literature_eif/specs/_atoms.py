"""Giving AutoEIF's output atoms a numeric meaning under a finite law.

This is layer 4's notation bridge, written once instead of per case. It reads
AutoEIF's *output syntax* — ``Y_star``, ``Expectation(Y**2)``,
``KroneckerDelta(1, R_star)``, ``pi(Z_star)`` — and evaluates each atom under a
:class:`~benchmarks.literature_eif.harness.dgp.FiniteLaw`.

Why this is not circular
------------------------
It interprets AutoEIF's notation; it does not consult AutoEIF's derivation. The
reference side (``psi`` and ``phi_ref``) is computed independently from the
paper's own definitions, and nothing here is allowed to import ``autoeif``.

The one semantic assumption, stated so it can be disagreed with: an atom printed
``Expectation(g)`` is taken to mean ``E_P[g]`` under the law. If AutoEIF were to
emit the wrong ``g``, this evaluator would faithfully compute the wrong number
and the comparison would fail — which is the intended behaviour. It papers over
nothing.

Nested expectations (``Expectation(Y**2 - 2*Y*Expectation(Y) + Expectation(Y)**2)``,
which is what the variance estimand actually returns) are handled by evaluating
inner atoms to numbers first, then integrating the remainder.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Dict, Mapping, Optional

import sympy as sp

__all__ = ["AtomEvaluator", "UnknownAtom"]


class UnknownAtom(KeyError):
    """An atom with no declared meaning. Reported, never guessed at."""


class AtomEvaluator:
    """Evaluate AutoEIF's atoms under one finite law at one observation.

    Parameters
    ----------
    law
        The finite law; expectations are exact sums over it.
    obs
        The observation the point-mass symbols (``*_star``) refer to.
    nuisances
        ``{printed_name: fn(law, obs) -> Fraction}`` for named nuisance
        functions such as ``pi`` or ``mu1``. Each is declared by the case, so
        the identification "``pi(Z_star)`` means P(R=1 | Z=z*)" is visible in
        the case file rather than inferred here.
    scalars
        ``{symbol_name: Fraction}`` for scalar parameters (``psi_plug``,
        ``psi_1``, ``psi_0``).
    """

    def __init__(self, law, obs: Mapping[str, Fraction],
                 nuisances: Optional[Mapping[str, Callable]] = None,
                 scalars: Optional[Mapping[str, Fraction]] = None) -> None:
        self.law = law
        self.obs = dict(obs)
        self.nuisances = dict(nuisances or {})
        self.scalars = dict(scalars or {})

    # ------------------------------------------------------------- helpers

    def _star_value(self, name: str) -> Optional[Fraction]:
        if not name.endswith("_star"):
            return None
        coord = name[: -len("_star")]
        if coord in self.obs:
            return Fraction(self.obs[coord])
        return None

    def _expectation(self, atom: sp.Expr) -> Fraction:
        """``Expectation(g)`` → E_P[g], with inner atoms resolved first."""
        if len(atom.args) > 1:
            raise UnknownAtom(
                f"conditional expectation atom {atom} has no declared meaning; "
                f"the case must supply one explicitly"
            )
        integrand = atom.args[0]

        # Resolve nested Expectation atoms to numbers before integrating: the
        # variance estimand really does return an expectation of an expression
        # containing expectations.
        subs: Dict[sp.Basic, sp.Expr] = {}
        for node in sp.preorder_traversal(integrand):
            if isinstance(node, sp.Function) and node.func.__name__ == "Expectation":
                if node is not integrand:
                    subs[node] = sp.Rational(self._expectation(node))
        if subs:
            integrand = integrand.subs(list(subs.items()), simultaneous=True)

        free = {s.name for s in integrand.free_symbols}
        unknown = free - set(self.law.coords)
        if unknown:
            raise UnknownAtom(
                f"expectation atom {atom} integrates over {sorted(unknown)}, "
                f"which are not coordinates of the law"
            )

        # Substitute the symbol OBJECTS that actually occur, matched by name.
        # Rebuilding them as ``sp.Symbol(c)`` would miss any that carry
        # assumption metadata (``real=True`` and friends), the substitution
        # would silently not fire, and every affected atom would be reported
        # unmapped.
        occurring = {s for s in integrand.free_symbols if s.name in self.law.coords}

        def at(o) -> Fraction:
            value = integrand.subs({s: sp.Rational(o[s.name]) for s in occurring},
                                   simultaneous=True)
            return Fraction(sp.Rational(sp.simplify(value)))

        return self.law.expect(at)

    # ---------------------------------------------------------------- main

    def value(self, atom: sp.Basic) -> Fraction:
        """The numeric meaning of one atom. Raises :class:`UnknownAtom`."""
        name = getattr(getattr(atom, "func", None), "__name__", "")

        if isinstance(atom, sp.Symbol):
            star = self._star_value(atom.name)
            if star is not None:
                return star
            if atom.name in self.scalars:
                return Fraction(self.scalars[atom.name])
            raise UnknownAtom(f"symbol {atom.name!r} has no declared meaning")

        if name == "Expectation":
            return self._expectation(atom)

        if name == "KroneckerDelta":
            a, b = atom.args
            av = self._resolve_scalar(a)
            bv = self._resolve_scalar(b)
            return Fraction(1) if av == bv else Fraction(0)

        if name == "Heaviside":
            arg = self._resolve_scalar(atom.args[0])
            if arg > 0:
                return Fraction(1)
            if arg < 0:
                return Fraction(0)
            # H(0) is set by the second argument; AutoEIF emits ``Heaviside(x, 1)``
            # so the CDF threshold is closed on the left, matching the spec's
            # own statement that P(Y <= y0) is unambiguous at an atom.
            at_zero = atom.args[1] if len(atom.args) > 1 else sp.Rational(1, 2)
            return Fraction(sp.Rational(at_zero))

        if name in self.nuisances:
            return Fraction(self.nuisances[name](self.law, self.obs))

        raise UnknownAtom(f"atom {atom} ({name or type(atom).__name__}) has no "
                          f"declared meaning")

    def _resolve_scalar(self, expr: sp.Expr) -> Fraction:
        """Evaluate a small sub-expression built only from known atoms."""
        if expr.is_number:
            return Fraction(sp.Rational(expr))
        subs = {}
        for node in expr.free_symbols:
            subs[node] = sp.Rational(self.value(node))
        return Fraction(sp.Rational(sp.simplify(expr.subs(subs))))

    def mapping(self, atoms) -> Dict[str, Fraction]:
        """``{printed_form: value}`` for every atom, as ``NumericPlan`` wants.

        An atom whose meaning is undeclared is simply left out, so the runner
        reports it as unmapped rather than this class inventing a value.
        """
        out: Dict[str, Fraction] = {}
        for atom in atoms:
            try:
                out[str(atom)] = self.value(atom)
            except (UnknownAtom, TypeError, ValueError, ZeroDivisionError):
                continue
        return out
