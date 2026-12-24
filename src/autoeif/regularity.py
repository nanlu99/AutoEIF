"""Does a derived expression live in L²(P), or only on paper?

The Gâteaux engine happily produces expressions containing ``DiracDelta`` in a
continuous coordinate. Sometimes that is an artefact that integrates out one
pass later. Sometimes it survives into the returned formula -- and then the
object is a distribution, not a square-integrable function, and presenting it as
an efficient influence function claims something false.

Two published targets are exactly that:

The threshold longitudinal modified treatment policy (Díaz, Williams, Hoffman &
Schenck, JASA 118(542), 2023; arXiv:2006.01366v4, "Optimality theory"): the
intervention maps a set of positive exposure probability onto the single point
δ, and the authors state that "all possible gradients of the pathwise derivative would necessarily involve a
Dirac delta function at δ".

The point dose-response (Kennedy, Ma, McHugh & Small, JRSS-B 79(4), 2017;
arXiv:1507.00747v3, §3.1): E[m(c, L)] evaluates a continuous treatment at a
single point.

What this module does and does not decide
-----------------------------------------
It decides one thing: **whether the expression in front of it is an ordinary
element of L²(P)**. A surviving Dirac in a continuous coordinate means it is
not, and therefore may not be labelled an EIF.

It does **not** decide whether the target parameter admits an EIF at all. That
is a theorem about the parameter, not about one returned expression, and the
distinction matters: a failure of *this* derivation is not a proof of
nonexistence. When the evidence is incomplete the status is
:data:`UNRESOLVED` and an obligation is recorded, never a nonexistence claim.

Nor does it reject deltas on sight. An intermediate delta that is sifted by an
enclosing integral is fine; a delta in a *discrete* coordinate is an indicator
and is fine; a delta multiplied by a coefficient that reduces to zero is fine.
Each of those is checked rather than assumed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import FrozenSet, List, Optional, Sequence, Tuple

import sympy as sp

__all__ = [
    "REGULAR", "SINGULAR_TERM_SURVIVES", "UNRESOLVED", "NO_SINGULAR_ATOMS",
    "SingularTerm", "RegularityReport", "analyse",
]

#: No Dirac atoms at all.
NO_SINGULAR_ATOMS = "NO_SINGULAR_ATOMS"
#: Dirac atoms appear but all of them are sifted, discrete, or zero-weighted.
REGULAR = "REGULAR"
#: A Dirac in a continuous coordinate survives with a coefficient not shown to
#: vanish. The expression is not in L²(P) and is not an EIF.
SINGULAR_TERM_SURVIVES = "SINGULAR_TERM_SURVIVES"
#: Something could not be decided; an obligation is recorded instead.
UNRESOLVED = "UNRESOLVED"


@dataclass
class SingularTerm:
    """One ``DiracDelta`` occurrence and what was established about it."""

    printed: str
    argument: str
    #: Coordinate names appearing in the delta's argument.
    coordinates: Tuple[str, ...] = ()
    #: True when at least one of those coordinates is a continuous RV.
    continuous_coordinate: Optional[bool] = None
    #: True when an enclosing Integral binds a variable of the argument, so the
    #: delta is sifted rather than returned.
    sifted_by_integral: bool = False
    #: True when the multiplying coefficient was shown to be identically zero.
    coefficient_vanishes: bool = False
    note: str = ""

    @property
    def survives(self) -> bool:
        return not (self.sifted_by_integral or self.coefficient_vanishes)

    def to_json(self) -> dict:
        return {
            "printed": self.printed,
            "argument": self.argument,
            "coordinates": list(self.coordinates),
            "continuous_coordinate": self.continuous_coordinate,
            "sifted_by_integral": self.sifted_by_integral,
            "coefficient_vanishes": self.coefficient_vanishes,
            "survives": self.survives,
            "note": self.note,
        }


@dataclass
class RegularityReport:
    """What is established about one expression's membership in L²(P)."""

    status: str = NO_SINGULAR_ATOMS
    terms: List[SingularTerm] = field(default_factory=list)
    obligations: List[str] = field(default_factory=list)

    @property
    def is_l2_candidate(self) -> bool:
        """Whether the expression may be presented as an ordinary EIF."""
        return self.status in (NO_SINGULAR_ATOMS, REGULAR)

    @property
    def qualification(self) -> str:
        """One sentence to carry alongside the formula. Empty when regular."""
        if self.status == SINGULAR_TERM_SURVIVES:
            return (
                "This expression contains a Dirac delta in a continuous "
                "coordinate that is not integrated out, so it is not an element "
                "of L2(P) and must NOT be presented as an efficient influence "
                "function. Whether the target parameter admits an EIF at all is "
                "a separate question this check does not decide."
            )
        if self.status == UNRESOLVED:
            return (
                "This expression contains a Dirac delta whose status could not "
                "be decided; the obligations below are open. It must not be "
                "presented as an efficient influence function until they are "
                "discharged, and their being open is not evidence that no EIF "
                "exists."
            )
        return ""

    def to_json(self) -> dict:
        return {
            "status": self.status,
            "is_l2_candidate": self.is_l2_candidate,
            "qualification": self.qualification,
            "terms": [t.to_json() for t in self.terms],
            "obligations": list(self.obligations),
        }


def _coordinate_names(arg: sp.Expr) -> Tuple[str, ...]:
    """RV coordinate names occurring in a delta's argument.

    Star symbols (``A_star``) denote the observation's value of coordinate
    ``A``, so both spellings map to the same coordinate.
    """
    names = set()
    for s in arg.free_symbols:
        n = s.name
        names.add(n[:-5] if n.endswith("_star") else n)
    return tuple(sorted(names))




def _modality(names: Sequence[str]) -> Optional[bool]:
    """Is the delta's argument carried by a continuous coordinate?

    ``True`` continuous, ``False`` all-known-and-discrete, ``None`` undecidable.

    Answering ``False`` whenever *some*
    named symbol is a known discrete RV would read a delta over an unregistered
    symbol as a harmless indicator because an unrelated discrete coordinate
    shares the expression. Unknown stays unknown: an undecidable modality blocks
    the clearance instead of granting it.
    """
    from .symbols import _REGISTRY

    known = [_REGISTRY[n].continuous for n in names if n in _REGISTRY]
    if any(known):
        return True
    if any(n not in _REGISTRY for n in names):
        return None
    return False if known else None


# ------------------------------------------------------------- occurrences

#: How a Dirac occurrence sits in the surrounding expression.
LINEAR = "linear"
NONLINEAR_POWER = "nonlinear_power"
NONLINEAR_APPLICATION = "nonlinear_application"
#: A Dirac inside an integration bound. Not an ordinary real endpoint,
#: and this engine defines no distribution-valued limit convention.
UNSUPPORTED_IN_LIMIT = "unsupported_in_limit"


@dataclass(frozen=True)
class _Binder:
    """One bound variable, the operator that binds it, and how deep it sits.

    ``symbol`` is the actual SymPy object, not its printed name. Matching on
    names would identify a ``Dummy('X')`` binder with a free ``Symbol('X')`` in
    the integrand, so ``Integral(delta(X - Y*), (_X, 0, 1))`` -- whose integrand
    is constant in the dummy -- would report the free delta as "integrated out".
    Two symbols that print alike are not the same variable.
    """

    symbol: object     # sp.Symbol or sp.Dummy
    kind: str          # "Integral" or "Sum"
    depth: int         # number of enclosing binders when this one was opened

    @property
    def name(self) -> str:
        return getattr(self.symbol, "name", str(self.symbol))

    def binds(self, sym) -> bool:
        """Whether `sym` is THIS bound variable, by SymPy's own identity."""
        return sym is self.symbol or sym == self.symbol


@dataclass(frozen=True)
class _Occurrence:
    """One *position* at which a Dirac atom appears, with its full scope chain.

    Positions, not atoms: in ``delta + Integral(delta, (x, -oo, oo))`` the two
    are the same term but only the second is eliminated.

    The scope is an ORDERED chain rather than a set of names plus one operator
    kind: a single kind could be borrowed from one binder while the variable came
    from another, so ``Sum(Integral(delta(X-Z), (Y,0,1)), (X,1,2))`` would be
    reported "sifted by the integral over X" when X is bound by the *Sum* and
    only Y is integrated. Each variable therefore carries the operator that
    actually binds it.

    ``nonlinear`` records every nonlinear operation on the path with the binder
    depth at which it occurred, so "is this operation between that binder and
    the delta, or outside it?" is answerable.
    """

    delta: sp.Basic
    path: Tuple[object, ...]
    binders: Tuple[_Binder, ...]                     # outermost -> innermost
    nonlinear: Tuple[Tuple[int, str, str], ...] = ()  # (depth, form, detail)

    @property
    def bound(self) -> FrozenSet[str]:
        return frozenset(b.name for b in self.binders)


def _walk_occurrences(expr: sp.Expr) -> List[_Occurrence]:
    """Every Dirac occurrence, with its ordered binder chain and nonlinear path."""
    out: List[_Occurrence] = []

    def walk(node, path, binders, nonlinear):
        depth = len(binders)
        if isinstance(node, sp.DiracDelta):
            out.append(_Occurrence(node, path, binders, nonlinear))
            return                      # the delta's own argument is not a site
        if isinstance(node, (sp.Integral, sp.Sum)):
            kind = "Integral" if isinstance(node, sp.Integral) else "Sum"
            added = []
            for lim in node.limits:
                if lim and isinstance(lim[0], sp.Symbol):
                    added.append(_Binder(lim[0], kind, depth + len(added)))
            walk(node.function, path + ("body",), binders + tuple(added), nonlinear)
            # The BOUNDS are children too: a Dirac in an integration limit must be
            # seen, or the expression would come back NO_SINGULAR_ATOMS. The bounds
            # are outside this binder's scope, so they keep the enclosing binder
            # chain rather than the extended one.
            for i, lim in enumerate(node.limits):
                for j, bound_expr in enumerate(tuple(lim)[1:]):
                    walk(bound_expr, path + ("limit", i, j), binders,
                         nonlinear + ((depth, UNSUPPORTED_IN_LIMIT,
                                       "in an integration bound"),))
            return
        if isinstance(node, sp.Pow):
            base, exp_ = node.args
            if exp_ == 1:
                walk(base, path + ("base",), binders, nonlinear)
            else:
                walk(base, path + ("base",), binders,
                     nonlinear + ((depth, NONLINEAR_POWER,
                                   f"raised to the power {exp_}"),))
            walk(exp_, path + ("exp",), binders,
                 nonlinear + ((depth, NONLINEAR_APPLICATION, "in an exponent"),))
            return
        if isinstance(node, (sp.Add, sp.Mul)):
            for i, a in enumerate(node.args):
                walk(a, path + (i,), binders, nonlinear)
            return
        if node.args:
            head = type(node).__name__
            for i, a in enumerate(node.args):
                walk(a, path + (i,), binders,
                     nonlinear + ((depth, NONLINEAR_APPLICATION,
                                   f"as an argument of {head}"),))
            return

    walk(expr, (), (), ())
    return out


def _effective_nonlinearity(occ: "_Occurrence") -> Tuple[str, str]:
    """The nonlinear operation that applies to a delta which SURVIVES.

    Once an occurrence is not eliminated, every nonlinear operation on its path
    acts on something still containing a distribution, wherever it sits. A power
    is the more serious finding, so it is reported in preference.
    """
    if not occ.nonlinear:
        return LINEAR, ""
    for _d, form, detail in occ.nonlinear:
        if form == UNSUPPORTED_IN_LIMIT:
            return form, detail
    for _d, form, detail in occ.nonlinear:
        if form == NONLINEAR_POWER:
            return form, detail
    _d, form, detail = occ.nonlinear[0]
    return form, detail


def _established_nonzero(coeff: sp.Expr) -> bool:
    """Whether `coeff` is *known* to be nonzero, not merely not-syntactically-zero.

    ``a != 0`` is structurally true for an unknown symbol, so
    ``Integral(delta(a*X - Y), X)`` would be cleared: at ``a = 0`` the
    integrand is a constant delta and the sifting rule does not apply at all.
    SymPy's assumption system is the authority, and "don't know" is not
    "nonzero".
    """
    if coeff.is_number:
        return bool(coeff != 0)
    return coeff.is_nonzero is True


def _siftable(occ: "_Occurrence") -> Tuple[bool, str, Tuple[str, ...]]:
    """Does the supported sifting rule actually apply to this occurrence?

    Returns ``(applies, reason, obligations)``. The rule is
    ``Integral(g(v) * delta(a*v - c), v) = g(c/a)/|a|``, and every one of its
    conditions is checked against the binder that actually binds ``v``:

    * that binder must be an **Integral**. A finite ``Sum`` leaves a sum of
      Dirac terms -- ``Sum(delta(X-Z), (X,1,2)) = delta(1-Z) + delta(2-Z)`` --
      so it may not impersonate continuous sifting, even when some *other*
      enclosing binder happens to be an integral;
    * nothing nonlinear may sit **between** that binder and the delta. In
      ``Integral(Integral(delta(X-Z), Y)**2, X)`` the inner integral does not
      eliminate the delta (it does not bind X), so the square applies to a
      surviving distribution and the outer X-integration cannot repair it.
      A power *outside* the eliminating binder is harmless, because it acts on
      the integral's value;
    * the coefficient of ``v`` must be **established** nonzero.
    """
    arg = occ.delta.args[0]
    free = arg.free_symbols
    # Identity, not spelling: a Dummy('X') binder does not bind a free
    # Symbol('X') in the integrand, however alike they print.
    relevant = [b for b in occ.binders if any(b.binds(s) for s in free)]
    if not relevant:
        return False, "no enclosing binder appears in the delta's argument", ()

    # The innermost binder over a variable of the argument is the one that would
    # perform the elimination.
    binder = relevant[-1]
    if binder.kind != "Integral":
        return False, (
            f"the variable {binder.name} is bound by a {binder.kind}, not an "
            f"Integral: summation over an index set leaves a sum of Dirac terms "
            f"rather than evaluating them"), ()

    inside = [e for e in occ.nonlinear if e[0] > binder.depth]
    if inside:
        return False, (
            f"a nonlinear operation ({inside[-1][2]}) lies between the integral "
            f"over {binder.name} and the delta, so the delta is not eliminated "
            f"before that operation applies"), ()

    v = next(s for s in free if binder.binds(s))
    try:
        poly = sp.Poly(arg, v)
    except Exception:
        return False, ("the binder enters the delta argument nonlinearly; the "
                       "supported sifting rule does not apply"), ()
    if poly.degree() != 1:
        return False, ("the binder enters the delta argument nonlinearly; the "
                       "supported sifting rule does not apply"), ()
    coeff = poly.coeff_monomial(v)
    if coeff == 0:
        return False, "the binder does not actually occur in the argument", ()
    if not _established_nonzero(coeff):
        return False, (
            f"the sifting rule needs the coefficient {coeff} of {binder.name} to "
            f"be nonzero, which is not established; at {coeff} = 0 the integrand "
            f"is not of the sifted form"), (
            f"{coeff} != 0 (coefficient of the sifting variable {binder.name})",)
    return True, f"sifted by the enclosing integral over {binder.name}", ()


def _linear_free_coefficient(expr: sp.Expr, delta: sp.Basic) -> Optional[sp.Expr]:
    """Total coefficient of `delta` where it appears as a plain linear factor.

    Returns ``None`` when the question is not even meaningful for this
    expression. ``None`` is not zero: returning ``0`` for an
    occurrence that is not recognised would report a squared or nested delta as
    having vanishing weight and clear it.
    """
    try:
        collected = sp.expand(expr)
    except Exception:
        return None
    total = sp.S.Zero
    found = False
    terms = collected.args if isinstance(collected, sp.Add) else (collected,)
    for term in terms:
        factors = term.args if isinstance(term, sp.Mul) else (term,)
        hits = [f for f in factors if f == delta]
        if not hits:
            for f in factors:
                try:
                    if delta in f.atoms(sp.DiracDelta):
                        return None      # present, but not as a plain factor
                except Exception:
                    return None
            continue
        if len(hits) != 1:
            return None
        found = True
        rest = [f for f in factors if f != delta]
        total += sp.Mul(*rest) if rest else sp.S.One
    return total if found else None


def _node_at(expr, path):
    """The sub-expression ``path`` (as built by ``_walk_occurrences``) leads to."""
    node = expr
    for step in path:
        if step == "body":
            node = node.function
        elif step == "base":
            node = node.args[0]
        elif step == "exp":
            node = node.args[1]
        elif isinstance(step, int):
            node = node.args[step]
        else:
            return None
    return node


def _double_cleared(expr, sifted: List["_Occurrence"]) -> set:
    """Occurrences that one integral binder may NOT also clear.

    ``Integral(delta(a v - c) g(v), v) = g(c/a)/|a|`` spends the binder: after it
    the other factors are evaluated at ``v = c/a``, so a second delta in the same
    product is no longer an integration against ``v`` but a delta of the
    already-evaluated argument.  ``Integral(delta(Y) delta(Y - Y*), Y)`` is
    ``delta(Y*)``, not a regular function.  Each binder therefore clears at most
    one delta per product term; the later ones are returned by ``id`` and are
    analysed as unsifted.  Deltas in different summands do not multiply and keep
    their clearance.
    """
    demoted: set = set()
    chosen: dict = {}
    for occ in sifted:
        v = next((b for b in reversed(occ.binders)
                  if any(b.binds(s) for s in occ.delta.args[0].free_symbols)), None)
        if v is None:
            continue
        clash = False
        for other in chosen.get(v.symbol, ()):
            k = 0
            while (k < min(len(occ.path), len(other.path))
                   and occ.path[k] == other.path[k]):
                k += 1
            if k == len(occ.path) or k == len(other.path):
                continue
            common = _node_at(expr, occ.path[:k])
            if common is None or isinstance(common, sp.Add):
                continue
            inside = False
            node = expr
            for step in occ.path[:k]:
                if (isinstance(node, sp.Integral) and any(
                        lim and lim[0] == v.symbol for lim in node.limits)):
                    inside = True
                node = _node_at(node, (step,))
            if inside:
                clash = True
                break
        if clash:
            demoted.add(id(occ))
        else:
            chosen.setdefault(v.symbol, []).append(occ)
    return demoted


def analyse(expr: sp.Expr) -> RegularityReport:
    """Classify the Dirac content of `expr`.

    This is a **syntactic screen on one expression**, not a decision procedure
    for L2(P) membership. It can establish a positive obstruction -- a surviving
    Dirac in a continuous coordinate -- and it can clear a delta by a supported
    rule. It cannot certify that an expression without Dirac atoms is square
    integrable, is an influence function, or is efficient: the absence of a
    recognised obstruction is not evidence of regularity.

    Every clearance is earned by an established reason -- the supported sifting
    rule with its binder condition, a discrete coordinate, or a coefficient
    shown to vanish. Anything else stays uncleared.
    """
    report = RegularityReport()
    if expr is None:
        return report

    occurrences = _walk_occurrences(expr)
    if not occurrences:
        report.status = NO_SINGULAR_ATOMS
        return report

    worst_continuous = False
    unresolved = False

    by_delta: dict = {}
    for occ in occurrences:
        by_delta.setdefault(sp.srepr(occ.delta), []).append(occ)

    siftable_now = [occ for occ in occurrences if _siftable(occ)[0]]
    demoted = _double_cleared(expr, siftable_now)

    for _key, occs in by_delta.items():
        delta = occs[0].delta
        arg = delta.args[0]
        names = _coordinate_names(arg)
        modality = _modality(names)

        for occ in occs:
            term = SingularTerm(printed=str(delta), argument=str(arg),
                                coordinates=names,
                                continuous_coordinate=modality)

            # Elimination is decided first, because whether the occurrence
            # survives determines whether an outer nonlinear context applies to
            # a distribution at all.
            sifted, why, sift_obligations = _siftable(occ)
            if sifted and id(occ) in demoted:
                # The binder already cleared another delta of this product.
                sifted, why, sift_obligations = False, (
                    "the integral's variable is already spent sifting another "
                    "delta of the same product"), ()
            if sifted:
                term.sifted_by_integral = True
                term.note = why
                report.terms.append(term)
                report.obligations.append(
                    f"{delta}: the sifting rule used to eliminate it requires "
                    f"the remaining integrand to be integrable; not checked")
                continue

            # Not eliminated. Any nonlinear context OUTSIDE the binder does
            # apply to a surviving distribution, so reinstate it.
            effective_form, effective_detail = _effective_nonlinearity(occ)

            if sift_obligations:
                # A recognised sifting shape whose side condition is not
                # established: neither cleared nor declared an obstruction.
                term.note = why
                report.terms.append(term)
                for ob in sift_obligations:
                    report.obligations.append(
                        f"{delta}: elimination is conditional on {ob}; "
                        f"unestablished, so the expression is not cleared")
                unresolved = True
                continue

            if effective_form != LINEAR:
                # A nonlinear use of a distribution is not something this engine
                # defines, let alone clears. delta**2 is not a distribution at
                # all; h(delta) is simply unsupported.
                term.note = f"unsupported nonlinear occurrence: {effective_detail}"
                report.terms.append(term)
                if effective_form == UNSUPPORTED_IN_LIMIT:
                    unresolved = True
                    report.obligations.append(
                        f"{delta} appears {effective_detail}; an integration "
                        f"bound is not an ordinary real endpoint here and this "
                        f"engine defines no distribution-valued limit, so the "
                        f"expression is unsupported rather than regular")
                elif effective_form == NONLINEAR_POWER and modality is True:
                    worst_continuous = True
                    report.obligations.append(
                        f"{delta} occurs {effective_detail} over continuous "
                        f"coordinate(s) {list(names)}; a power of a Dirac delta "
                        f"is not a distribution and is not in L2(P)")
                else:
                    unresolved = True
                    report.obligations.append(
                        f"{delta} occurs {effective_detail}; this engine defines "
                        f"no meaning for that, so whether the expression is in "
                        f"L2(P) is undecided")
                continue

            if modality is False:
                # The pipeline uses plain unit-affine order-zero deltas as
                # discrete indicators. Higher derivatives and scaled/nonlinear
                # arguments are outside that convention and must not be cleared
                # merely because the coordinate was declared discrete.
                coordinates = [v for v in arg.free_symbols
                               if v.name in names or
                               (v.name.endswith("_star") and v.name[:-5] in names)]
                unsupported = (len(delta.args) > 1 and delta.args[1] != 0)
                for coordinate in coordinates:
                    slope = sp.diff(arg, coordinate)
                    unsupported = unsupported or slope not in (sp.S.One, -sp.S.One)
                if unsupported:
                    term.note = "unsupported discrete delta order or argument scaling"
                    report.terms.append(term)
                    report.obligations.append(
                        f"{delta}: discrete indicator interpretation supports only "
                        f"order-zero unit-affine arguments; this form is unresolved")
                    unresolved = True
                    continue
                term.note = "discrete coordinate: an indicator, not a singular term"
                report.terms.append(term)
                continue

            coeff = _linear_free_coefficient(expr, delta)
            if coeff is not None:
                try:
                    if sp.simplify(coeff) == 0:
                        term.coefficient_vanishes = True
                        term.note = "coefficient reduces to zero"
                        report.terms.append(term)
                        continue
                except Exception:
                    pass

            report.terms.append(term)
            if modality is True:
                worst_continuous = True
                report.obligations.append(
                    f"{delta} survives in the returned expression over "
                    f"continuous coordinate(s) {list(names)}; the expression is "
                    f"not in L2(P)")
            else:
                unresolved = True
                report.obligations.append(
                    f"{delta} survives but the modality of coordinate(s) "
                    f"{list(names)} is not known to the registry, so whether it "
                    f"is an indicator or a singular term is undecided")

    if worst_continuous:
        report.status = SINGULAR_TERM_SURVIVES
    elif unresolved:
        report.status = UNRESOLVED
    else:
        report.status = REGULAR
    return report
