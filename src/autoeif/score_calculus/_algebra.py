"""Justified rewrite algebra over the compiler's Integral/density expressions.

Every rule here is a *named* rewrite with a stated justification and, where it
has one, a recorded analytic side condition. Nothing in this module simplifies
by appeal to :func:`sympy.simplify`: a heuristic normaliser is evidence, not a
justification, and the whole point of the proof route is that each step can be
named and argued.

The rules split into two kinds:

``pure algebra``
    Ring identities on the commutative field of expressions. These carry no
    side condition. (The opt-in raw mode of :func:`normalise_integrands` treats
    every ``Integral`` node as an opaque atom; the default mode does not shield
    them.)

``measure-theoretic``
    Linearity of the integral (additivity, homogeneity). Each of these carries
    an obligation which is *recorded*, never discharged here. The
    differentiation, alias-folding and Fubini rules are in
    :mod:`.score_action`.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import sympy as sp
from sympy.core.function import AppliedUndef

#: Obligation kinds, so a consumer can tell an algebraic step from an analytic one.
PURE_ALGEBRA = "pure_algebra"
MEASURE_THEORETIC = "measure_theoretic"
RAW_STRUCTURAL_ENCODING = "autoeif.sympy.srepr.order-none.v1"


def sha(expr) -> str:
    """Structural digest of an expression. Binds objects; proves nothing."""
    return hashlib.sha256(sp.srepr(expr).encode("utf-8")).hexdigest()


def raw_srepr(expr) -> str:
    """Diagnostic structure in the expression's own argument order, never a canonical IR."""
    return sp.srepr(expr, order="none")


def raw_sha(expr) -> str:
    """Versioned raw diagnostic digest, distinct from the default/canonical hashes."""
    payload = RAW_STRUCTURAL_ENCODING.encode("utf-8") + b"\0" + raw_srepr(expr).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_structural_order(order) -> None:
    if order is not None and order != "none":
        raise ValueError("structural_order must be None (default srepr) or 'none' (raw structure)")


@dataclass(frozen=True)
class RewriteStep:
    """One recorded rewrite: what fired, why it is licensed, and on what."""

    rule: str
    kind: str
    justification: str
    obligation: "str | None"
    before_sha256: str
    after_sha256: str
    structural_encoding: str = ""

    def to_json(self) -> dict:
        record = {"rule": self.rule, "kind": self.kind,
                "justification": self.justification, "obligation": self.obligation,
                "before_sha256": self.before_sha256, "after_sha256": self.after_sha256}
        if self.structural_encoding:
            record["structural_encoding"] = self.structural_encoding
        return record


class Trace:
    """Append-only record of the rewrites applied to one expression."""

    def __init__(self, *, structural_order: str | None = None):
        _validate_structural_order(structural_order)
        self.structural_order = structural_order
        self._steps: list = []
        self._obligations: list = []

    def record(self, rule, kind, justification, before, after, obligation=None):
        if before == after:
            return after
        digest = raw_sha if self.structural_order == "none" else sha
        self._steps.append(RewriteStep(
            rule=rule, kind=kind, justification=justification,
            obligation=obligation, before_sha256=digest(before), after_sha256=digest(after),
            structural_encoding=(RAW_STRUCTURAL_ENCODING
                                 if self.structural_order == "none" else "")))
        if obligation is not None and obligation not in self._obligations:
            self._obligations.append(obligation)
        return after

    @property
    def steps(self) -> tuple:
        return tuple(self._steps)

    @property
    def obligations(self) -> tuple:
        return tuple(self._obligations)


def _raw_cancel(expr):
    """Exact sparse cancellation without high-dimensional heuristic interpolation.

    Only nontrivial multivariate integer polynomials use SymPy's
    modular GCD. Eligible exact ZZ/QQ fallback cases reuse this same ring's
    cancellation API; other domains/generators retain generic ``cancel``.
    The caller has already shielded complete statistical atoms. This does not
    change their meaning or discharge the original denominator obligations.

    The modular implementation samples internally, but verifies exact polynomial
    divisions. Do not seed, replace or otherwise mutate a shared library RNG.
    Its output is checked again here before constructing the reduced quotient.
    """
    from sympy.polys.modulargcd import modgcd_multivariate
    from sympy.polys.polyerrors import PolynomialError
    from sympy.polys.rings import sring

    numerator, denominator = expr.as_numer_denom()
    try:
        ring, (num, den) = sring((numerator, denominator))
    except PolynomialError:
        return sp.cancel(expr, _signsimp=False)
    if not (ring.domain.is_ZZ and ring.ngens > 1 and len(num) > 1 and len(den) > 1):
        if ((ring.domain.is_ZZ or ring.domain.is_QQ) and ring.ngens > 0
                and all(isinstance(symbol, sp.Symbol) for symbol in ring.symbols) and den):
            # This is the API used by generic cancel after its own sring call.
            # Unlike cofactors alone, it also clears QQ coefficient denominators
            # and canonicalizes the denominator's unit. Reuse the ring already
            # computed above, without another expression expansion/conversion.
            reduced_num, reduced_den = num.cancel(den)
            return reduced_num.as_expr() / reduced_den.as_expr()
        return sp.cancel(expr, _signsimp=False)
    common, reduced_num, reduced_den = modgcd_multivariate(num, den)
    if common * reduced_num != num or common * reduced_den != den:
        raise ArithmeticError("raw modular cancellation failed exact cofactor reconstruction")
    # Match cancel's integer-domain denominator-unit convention. There is no
    # QQ coercion here: its rational scaling rules use PolyElement.cancel above.
    unit = reduced_den.canonical_unit()
    return (reduced_num.mul_ground(unit).as_expr()
            / reduced_den.mul_ground(unit).as_expr())


def raw_ring_normalise(expr, *, expand_only: bool = False):
    """Raw-only rational algebra with complete statistical atoms shielded.

    Each distinct Integral or undefined function application is replaced by a
    fresh commutative Dummy before any together/expand/cancel call. The map is
    local to this operation, uses structural identity (including arguments and
    binders), and restores the exact original objects. No real, positive or
    nonzero assumption is made. Cancellation retains the original expression's
    domain obligations; this helper never establishes them.

    Traverse the expression's own argument order without sorting or descending into an
    opaque atom. Sorting Integral coefficients can itself invoke assumptions
    and numerical evaluation. This is not a source transformation or an
    integration rule, and temporary symbols never enter the recorded trace.
    """
    replacements = {}
    traversal = sp.preorder_traversal(expr)
    for node in traversal:
        if isinstance(node, (sp.Integral, AppliedUndef)):
            if node.is_commutative is not True:
                raise ValueError("raw ring normalization requires commutative scalar atoms")
            if node not in replacements:
                replacements[node] = sp.Dummy("raw_atom", commutative=True)
            traversal.skip()
    masked = expr.xreplace(replacements)
    if expand_only:
        normalised = sp.expand(masked)
    else:
        normalised = _raw_cancel(sp.expand(sp.together(masked)))
    return normalised.xreplace({dummy: atom for atom, dummy in replacements.items()})


def normalise_integrands(expr, trace, *, sign_preprocessing: bool = True):
    """Pure ring normalisation, applied to every integrand and to the whole.

    This is the rule that makes joint-marginal contamination terms cancel.
    Raw mode keeps nested Integral coefficients opaque to the algebra calls;
    the explicit walk still normalises each integrand in its original scope.

    The opt-in raw reducer shields complete statistical atoms as well as
    skipping SymPy's heuristic sign preprocessing. Expansion, rational
    combination and polynomial cancellation still run on the masked algebra;
    the default reducer and its recorded justification do not shield: the
    default's unshielded expand can distribute Integral sums, and only raw mode
    enforces opacity during algebraic operations.
    """
    def norm(e):
        if not sign_preprocessing:
            return raw_ring_normalise(e)
        return sp.cancel(sp.expand(sp.together(e)), _signsimp=sign_preprocessing)

    def walk(e):
        if not sign_preprocessing and isinstance(e, AppliedUndef):
            return e
        if isinstance(e, sp.Integral):
            return sp.Integral(norm(walk(e.function)), *e.limits)
        if e.args:
            return e.func(*(walk(a) for a in e.args))
        return e

    justification = (
        "commutative-ring normalisation (together/expand/cancel); Integral nodes "
        "are not shielded" if sign_preprocessing else
        "commutative-ring normalisation with every Integral node as an opaque "
        "atom; no integral is evaluated, split, reordered or moved")
    return trace.record("normalise_integrands", PURE_ALGEBRA, justification,
                        expr, norm(walk(expr)))


def split_integral_sums(expr, trace):
    """``int (a + b) = int a + int b``. Additivity of the integral."""
    def walk(e):
        if isinstance(e, sp.Integral):
            fn = walk(e.function)
            if isinstance(fn, sp.Add):
                return sp.Add(*(sp.Integral(term, *e.limits) for term in fn.args))
            return sp.Integral(fn, *e.limits)
        if e.args:
            return e.func(*(walk(a) for a in e.args))
        return e

    return trace.record(
        "split_integral_sums", MEASURE_THEORETIC,
        "additivity of the integral over a finite sum of integrands",
        expr, walk(expr),
        obligation="each summand is integrable over its declared domain, so "
                   "the integral of the sum splits")


def _free_of(factor, bound) -> bool:
    return not (factor.free_symbols & bound) and not factor.has(*bound)


def pull_out_constants(expr, trace):
    """``int c*g = c * int g`` for ``c`` free of the integration variables."""
    def walk(e):
        if isinstance(e, sp.Integral):
            fn = walk(e.function)
            bound = {lim[0] for lim in e.limits}
            free, inside = sp.Integer(1), sp.Integer(1)
            for factor in sp.Mul.make_args(fn):
                if _free_of(factor, bound):
                    free *= factor
                else:
                    inside *= factor
            if free != 1:
                return free * sp.Integral(inside, *e.limits)
            return sp.Integral(fn, *e.limits)
        if e.args:
            return e.func(*(walk(a) for a in e.args))
        return e

    return trace.record(
        "pull_out_constants", MEASURE_THEORETIC,
        "homogeneity of the integral in factors free of the integration "
        "variables",
        expr, walk(expr),
        obligation="the retained integrand is integrable over its declared "
                   "domain, so a factor free of the integration variables may "
                   "be taken outside")


def apply_rule(expr, trace, *, name, kind, justification, transform,
               obligation=None):
    """Apply a caller-supplied bottom-up node transform, recording it once."""
    def walk(e):
        if e.args:
            e = e.func(*(walk(a) for a in e.args))
        replaced = transform(e)
        return e if replaced is None else replaced

    return trace.record(name, kind, justification, expr, walk(expr),
                        obligation=obligation)


def fixpoint(expr, trace, passes, *, limit=25):
    """Run ``passes`` in order until the expression stops changing."""
    for _ in range(limit):
        start = expr
        for step in passes:
            expr = step(expr, trace)
        if expr == start:
            return expr
    raise RuntimeError("rewrite passes did not reach a fixpoint; refusing to "
                       "report a partially reduced derivative")
