"""Bind the exceptional-law obstruction to the RECOGNISED target and the
DECLARED model -- never to the candidate.

The optimal-rule value ``Psi(P) = E_X[max{mu_1(X), mu_0(X)}]`` and its
no-covariate form ``max{E[Y | R = 1], E[Y | R = 0]}`` are pathwise
differentiable at every law where the two arm means tie with probability zero,
and AutoEIF's derivation returns the derivative there, scoped by the open
``max_min_rule`` condition. The model the DSL derives in is the unrestricted
one, and it does not exclude ties. This module supplies the statement that the
scoped formula cannot: at an EXHIBITED law of that model, ``Psi`` has no
pathwise derivative at all.

What the statement is bound to
------------------------------
* the **target shape**, read off the estimand and its registered nuisances and
  checked against the lowering the derivation differentiated: an extremum
  (``Max``/``Min``, times a nonzero rational constant) of two conditional
  means of one outcome at two distinct levels of one discrete treatment, either
  bare (``EXTREMUM_OF_TWO_ARM_MEANS``) or averaged over one covariate on
  which both regressions condition (``EXPECTED_EXTREMUM_OF_ARM_REGRESSIONS``).
  Nothing else is recognised;
* the **declared model**: the DSL's default, unrestricted model, in which the
  outcome and covariate have the types the input declares (a continuous
  coordinate has a Lebesgue density) and ``P(mu_1(X) = mu_0(X)) = 0`` is NOT a
  restriction. A typed input that declares ``unique_argmax_almost_surely``
  excludes the exhibited law, and receives no statement;
* an **exact witness**: a law of that model with a tie of positive mass and
  nonzero conditional outcome variance on it, and an admissible path
  ``P_t = (1 + t s) P`` with a bounded, conditionally centred score, along
  which ``t -> Psi(P_t)`` -- evaluated from the law and the recognised
  operands, not from any derived expression -- has right derivative ``D+(s)``
  and right derivative ``D+(-s)`` along the reversed score with
  ``D+(s) + D+(-s) != 0``. A pathwise derivative is linear in the score, so
  that sum would be zero; it is not, so ``Psi`` has no gradient, no influence
  function and no EIF at that law.

Two controls travel with the witness, because a tie is not by itself a
theorem: the same path at a law with a unique optimum, and -- where the
declared outcome type admits it -- a tie at which the outcome is
conditionally degenerate. Both must show ``D+(s) + D+(-s) = 0``; otherwise the
statement is not established.

Rules this module is written to
-------------------------------
1. The candidate is never read. The witness evaluates the TARGET along a path.
2. Nothing here is a Lean certificate, and the record says so
   (``certified=False``). It is exact rational arithmetic at an explicit law.
3. Nothing here touches ``eif_claim``, ``assumptions``, ``outcome``,
   ``formal_status`` or ``certified_eif``. It is a separate axis.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import sympy as sp

__all__ = [
    "OBSTRUCTION_KIND", "EXTREMUM_OF_TWO_ARM_MEANS",
    "EXPECTED_EXTREMUM_OF_ARM_REGRESSIONS", "SelectorShape",
    "ExceptionalLawObstruction", "recognise", "assess", "one_sided",
    "UNIQUE_ARGMAX",
]

OBSTRUCTION_KIND = "EXCEPTIONAL_LAW_TIE"
EXTREMUM_OF_TWO_ARM_MEANS = "EXTREMUM_OF_TWO_ARM_MEANS"
EXPECTED_EXTREMUM_OF_ARM_REGRESSIONS = "EXPECTED_EXTREMUM_OF_ARM_REGRESSIONS"
#: The declaration that excludes the exhibited law (``autoeif.spec.OPTIMAL_RULE_HYPOTHESES``).
UNIQUE_ARGMAX = "unique_argmax_almost_surely"

_THEOREM = ("linearity of a pathwise derivative in the score, applied to the "
            "exhibited witness")


# --------------------------------------------------------------------------
# the recognised shape
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SelectorShape:
    shape: str
    operator: str                    # "Max" | "Min"
    scale: Fraction                  # nonzero
    outcome: str
    treatment: str
    levels: Tuple[int, int]          # the two operands' treatment levels, in order
    covariate: Optional[str]
    nuisances: Tuple[str, str]
    outcome_continuous: bool
    covariate_continuous: Optional[bool]
    target_sha256: str
    checks: Tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {"shape": self.shape, "operator": self.operator,
                "scale": str(self.scale), "outcome": self.outcome,
                "treatment": self.treatment, "levels": list(self.levels),
                "covariate": self.covariate, "nuisances": list(self.nuisances),
                "outcome_continuous": self.outcome_continuous,
                "covariate_continuous": self.covariate_continuous,
                "target_sha256": self.target_sha256, "checks": list(self.checks)}


def _alpha_sha(lowered: sp.Basic) -> str:
    from .lift import _alpha_normal

    return hashlib.sha256(sp.srepr(_alpha_normal(lowered)).encode()).hexdigest()


def _split_scale(expr):
    if isinstance(expr, sp.Mul):
        num = [a for a in expr.args if a.is_Number]
        rest = [a for a in expr.args if not a.is_Number]
        if len(rest) != 1 or not num:
            return None, None
        c = sp.Mul(*num)
        if not c.is_Rational or c == 0:
            return None, None
        return Fraction(int(c.p), int(c.q)), rest[0]
    return Fraction(1), expr


def _arm_mean(atom, cov_symbol):
    """``(Y, R, level, nuisance name)`` if ``atom`` calls ``E[Y | R = level (, X)]``."""
    from .dsl import RV, Expectation
    from .symbols import all_nuisance_atoms, is_continuous

    nuisance = all_nuisance_atoms().get(type(atom))
    if nuisance is None or tuple(getattr(nuisance, "params", ()) or ()):
        return None
    if tuple(atom.args) != ((cov_symbol,) if cov_symbol is not None else ()):
        return None
    inner = nuisance.expr
    if (not isinstance(inner, Expectation) or inner.over
            or not isinstance(inner.target, RV)):
        return None
    given = tuple(inner.given)
    events = [g for g in given if isinstance(g, sp.Eq)]
    others = tuple(g for g in given if not isinstance(g, sp.Eq))
    if len(events) != 1 or others != ((cov_symbol,) if cov_symbol is not None else ()):
        return None
    ev = events[0]
    if not (isinstance(ev.lhs, sp.Symbol) and ev.rhs.is_Integer):
        return None
    if is_continuous(ev.lhs):
        return None
    return inner.target, ev.lhs, int(ev.rhs), nuisance.name


def recognise(estimand) -> Optional[SelectorShape]:
    """The selector shape of ``estimand``, or ``None``.

    Only the two shapes in the module docstring are recognised.
    """
    from ._pipeline.compiler import lower
    from .dsl import RV, E, Estimand, Expectation
    from .lift import _alpha_normal
    from .symbols import all_rvs, is_continuous

    if type(estimand) is not Estimand:
        return None
    expr = estimand.expr
    cov = None
    if isinstance(expr, Expectation):
        if expr.given or len(expr.over) != 1 or not isinstance(expr.over[0], RV):
            return None
        cov = expr.over[0]
        scale, core = Fraction(1), expr.target
        shape = EXPECTED_EXTREMUM_OF_ARM_REGRESSIONS
    else:
        scale, core = _split_scale(expr)
        shape = EXTREMUM_OF_TWO_ARM_MEANS
    if scale is None or not isinstance(core, (sp.Max, sp.Min)) or len(core.args) != 2:
        return None
    xs = cov.symbol() if cov is not None else None
    arms = [_arm_mean(a, xs) for a in core.args]
    if any(a is None for a in arms):
        return None
    (y1, r1, l1, n1), (y2, r2, l2, n2) = arms
    if y1 != y2 or r1 != r2 or l1 == l2:
        return None
    Y, R = y1, r1
    names = {Y.name, R.name} | ({xs.name} if xs is not None else set())
    if len(names) != (3 if xs is not None else 2):
        return None
    if {s.name for s in all_rvs()} != names:
        return None
    # Each operand the derivation differentiated must BE the conditional mean
    # the statement is about: its lowering must equal the lowering of
    # E[Y | R = level (, X)] written out directly, up to bound-variable names.
    head = type(core)
    for atom, lvl in ((core.args[0], l1), (core.args[1], l2)):
        given = (sp.Eq(R, lvl), xs) if xs is not None else sp.Eq(R, lvl)
        if _alpha_normal(lower(atom)) != _alpha_normal(lower(E(Y | given))):
            return None
    lowered = lower(expr)
    checks = (
        f"structure: {'E_X[' if xs is not None else ''}{head.__name__}"
        f"(E[{Y.name} | {R.name}={l1}{', ' + xs.name if xs is not None else ''}], "
        f"E[{Y.name} | {R.name}={l2}{', ' + xs.name if xs is not None else ''}])"
        f"{']' if xs is not None else ''} with {R.name} discrete; observation "
        f"exactly {sorted(names)}",
        "operands: compiler.lower(each operand) == compiler.lower(the conditional "
        "expectation written out directly) up to bound-variable names; the "
        "statement is bound to the hash of compiler.lower(input)",
    )
    return SelectorShape(
        shape=shape, operator=head.__name__, scale=scale, outcome=Y.name,
        treatment=R.name, levels=(l1, l2),
        covariate=xs.name if xs is not None else None, nuisances=(n1, n2),
        outcome_continuous=bool(is_continuous(Y)),
        covariate_continuous=bool(is_continuous(xs)) if xs is not None else None,
        target_sha256=_alpha_sha(lowered), checks=checks)


# --------------------------------------------------------------------------
# exact laws and the target along a path
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class _Piece:
    """``weight`` of the conditional law of Y: a point (lo == hi) or U[lo, hi]."""

    weight: Fraction
    lo: Fraction
    hi: Fraction

    @property
    def m1(self) -> Fraction:
        return (self.lo + self.hi) / 2

    @property
    def m2(self) -> Fraction:
        return (self.lo * self.lo + self.lo * self.hi + self.hi * self.hi) / 3


@dataclass(frozen=True)
class _Cell:
    """A covariate cell: its probability and, per level, (P(R = l | X), Y-law)."""

    prob: Fraction
    where: str
    arms: Tuple[Tuple[int, Fraction, Tuple[_Piece, ...]], ...]

    def arm(self, level):
        for lvl, pi, pieces in self.arms:
            if lvl == level:
                return pi, pieces
        raise KeyError(level)

    def moments(self, level) -> Tuple[Fraction, Fraction]:
        _pi, pieces = self.arm(level)
        return (sum((p.weight * p.m1 for p in pieces), Fraction(0)),
                sum((p.weight * p.m2 for p in pieces), Fraction(0)))

    def variance(self, level) -> Fraction:
        m1, m2 = self.moments(level)
        return m2 - m1 * m1


def _check_law(cells, *, outcome_continuous: bool) -> None:
    if sum((c.prob for c in cells), Fraction(0)) != 1:
        raise ValueError("cell probabilities do not sum to one")
    for c in cells:
        if c.prob <= 0:
            raise ValueError(f"cell {c.where} has no mass")
        if sum((pi for _l, pi, _p in c.arms), Fraction(0)) != 1:
            raise ValueError(f"cell {c.where}: treatment probabilities do not sum to one")
        for lvl, pi, pieces in c.arms:
            if pi <= 0:
                raise ValueError(f"cell {c.where}: level {lvl} has no mass (positivity)")
            if sum((p.weight for p in pieces), Fraction(0)) != 1:
                raise ValueError(f"cell {c.where}, level {lvl}: outcome law not normalised")
            for p in pieces:
                if p.weight <= 0 or p.hi < p.lo:
                    raise ValueError("malformed outcome piece")
                if outcome_continuous and p.hi == p.lo:
                    raise ValueError("a continuous outcome has no atoms")


T = sp.Symbol("t", real=True)


def _psi_along(shape: SelectorShape, cells, tilt_cells, tilt_level, sign):
    """``Psi(P_t)`` with ``s = sign · 1{X ∈ tilt_cells} · 1{R = tilt_level} · (Y − μ)``.

    Every arm mean is computed from the tilted law's own first moments:
    ``E_t[1{R=l} Y | c] / E_t[1{R=l} | c]`` with ``dP_t = (1 + t s) dP``.
    """
    op = sp.Max if shape.operator == "Max" else sp.Min
    total = sp.S.Zero
    for idx, c in enumerate(cells):
        means = []
        for lvl in shape.levels:
            pi, pieces = c.arm(lvl)
            m1, m2 = c.moments(lvl)
            mu = m1
            if idx in tilt_cells and lvl == tilt_level:
                # E[s 1{R=l} Y | c] = sign·π·(m2 − μ m1); E[s 1{R=l} | c] = sign·π·(m1 − μ)
                num = sp.Rational(pi * m1) + T * sign * sp.Rational(pi * (m2 - mu * m1))
                den = sp.Rational(pi) + T * sign * sp.Rational(pi * (m1 - mu))
            else:
                num, den = sp.Rational(pi * m1), sp.Rational(pi)
            means.append(sp.cancel(num / den))
        total += sp.Rational(c.prob) * op(*means)
    return sp.Rational(shape.scale.numerator, shape.scale.denominator) * total


def _slope(expr) -> sp.Rational:
    poly = sp.Poly(sp.cancel(expr), T)
    if poly.degree() > 1:
        raise ValueError(f"arm mean {expr} is not affine in t")
    return sp.Rational(poly.coeff_monomial(T))


def one_sided(psi_t, t_max=Fraction(1)) -> Tuple[sp.Rational, sp.Rational]:
    """``(D+, D-)`` of ``t -> psi_t`` at 0, exactly, by two independent readings.

    The affine reading takes each extremum's winning branch on each side of 0.
    The second reading evaluates the target at the actual laws ``P_{±h}`` and
    ``P_{±h/2}``, with ``h`` inside the admissible range ``|t| < t_max`` and
    below every point where a non-tied extremum changes branch: there each
    difference quotient IS the one-sided derivative, exactly. They must agree.
    """
    def side(expr, right):
        if isinstance(expr, (sp.Max, sp.Min)):
            a, b = expr.args if len(expr.args) == 2 else (expr.args[0], expr.args[0])
            a0, b0 = a.subs(T, 0), b.subs(T, 0)
            sa, sb = _slope(a), _slope(b)
            if a0 != b0:
                pick_a = (a0 > b0) if isinstance(expr, sp.Max) else (a0 < b0)
                return sa if pick_a else sb
            hi = max(sa, sb) if right else min(sa, sb)
            lo = min(sa, sb) if right else max(sa, sb)
            return hi if isinstance(expr, sp.Max) else lo
        if isinstance(expr, sp.Add):
            return sp.Add(*(side(a, right) for a in expr.args))
        if isinstance(expr, sp.Mul):
            consts = [a for a in expr.args if not a.has(T) and not isinstance(a, (sp.Max, sp.Min))]
            rest = [a for a in expr.args if a not in consts]
            if len(rest) != 1:
                return _slope(expr)
            # D+(c·g) = c·D+(g) for either sign of c: the side is t's, not g's.
            return sp.Mul(*consts) * side(rest[0], right)
        return _slope(expr)

    d_plus = sp.Rational(sp.nsimplify(side(psi_t, True)))
    d_minus = sp.Rational(sp.nsimplify(side(psi_t, False)))

    crossings = [sp.Rational(t_max)]
    for node in sp.preorder_traversal(psi_t):
        if isinstance(node, (sp.Max, sp.Min)) and len(node.args) == 2:
            a, b = node.args
            a0, b0, sa, sb = a.subs(T, 0), b.subs(T, 0), _slope(a), _slope(b)
            if a0 != b0 and sa != sb:
                crossings.append(abs((a0 - b0) / (sb - sa)))
    h = min(crossings) / 4
    base = psi_t.subs(T, 0)
    for step in (h, h / 2):
        q_plus = (psi_t.subs(T, step) - base) / step
        q_minus = (psi_t.subs(T, -step) - base) / (-step)
        if q_plus != d_plus or q_minus != d_minus:
            raise ValueError(f"the two readings disagree at h = {step}: "
                             f"({d_plus}, {d_minus}) vs ({q_plus}, {q_minus})")
    return d_plus, d_minus


def _piece(lo, hi, w=Fraction(1)):
    return _Piece(Fraction(w), Fraction(lo), Fraction(hi))


def _outcome(mean, half_width, continuous):
    """A conditional Y-law with the given mean and spread (0 = degenerate)."""
    mean, half_width = Fraction(mean), Fraction(half_width)
    if half_width == 0:
        return (_piece(mean, mean),)
    if continuous:
        return (_piece(mean - half_width, mean + half_width),)
    return (_piece(mean - half_width, mean - half_width, Fraction(1, 2)),
            _piece(mean + half_width, mean + half_width, Fraction(1, 2)))


def _law(shape: SelectorShape, *, tie: bool, degenerate: bool):
    """The family of laws the witness and its controls are drawn from."""
    l1, l2 = shape.levels
    cont = shape.outcome_continuous
    w1, w2 = (Fraction(0), Fraction(0)) if degenerate else (Fraction(1), Fraction(2))

    def cell(prob, where, m1, m2, a, b):
        return _Cell(Fraction(prob), where,
                     ((l1, Fraction(1, 3), _outcome(m1, a, cont)),
                      (l2, Fraction(2, 3), _outcome(m2, b, cont))))

    gap = Fraction(0) if tie else Fraction(1)
    if shape.covariate is None:
        return (cell(1, "all", 1 + gap, 1, w1, w2),)
    # Two covariate cells of mass 1/2: intervals when the covariate is
    # continuous (X uniform on each), atoms otherwise.
    w_a, w_b = ("[0, 1/2)", "[1/2, 1]") if shape.covariate_continuous else ("{0}", "{1}")
    return (cell(Fraction(1, 2), w_a, 1 + gap, 1, w1, w2),
            cell(Fraction(1, 2), w_b, 2, 0, Fraction(1), Fraction(1)))


def _score_bound(cell, level) -> Fraction:
    """``sup |Y − μ|`` on the tilted arm: the score's bound, so ``1 + t s > 0``
    for ``|t|`` below its reciprocal."""
    mu = cell.moments(level)[0]
    _pi, pieces = cell.arm(level)
    return max(max(abs(p.lo - mu), abs(p.hi - mu)) for p in pieces)


def _direction_defect(shape, cells):
    """Tilt the first operand's arm on the first cell: ``(D+(s), D+(-s), defect)``."""
    plus = _psi_along(shape, cells, {0}, shape.levels[0], 1)
    minus = _psi_along(shape, cells, {0}, shape.levels[0], -1)
    t_max = Fraction(1) / max(_score_bound(cells[0], shape.levels[0]), Fraction(1))
    d_plus_s, d_minus_s = one_sided(plus, t_max)
    d_plus_neg, _ = one_sided(minus, t_max)
    # Reversing the path is the reversed score: D+(-s) = -D-(s).
    if d_plus_neg != -d_minus_s:
        raise ValueError("D+(-s) != -D-(s): the path family is not what it claims")
    return d_plus_s, d_plus_neg, d_plus_s + d_plus_neg, plus


def _describe(shape, cells) -> List[dict]:
    out = []
    for c in cells:
        out.append({
            "covariate_cell": c.where, "probability": str(c.prob),
            "arms": [{"level": lvl, "propensity": str(pi),
                      "outcome_law": [("point " + str(p.lo)) if p.lo == p.hi
                                      else f"U[{p.lo}, {p.hi}]" for p in pieces],
                      "weights": [str(p.weight) for p in pieces],
                      "mean": str(c.moments(lvl)[0]),
                      "variance": str(c.variance(lvl))}
                     for lvl, pi, pieces in c.arms]})
    return out


# --------------------------------------------------------------------------
# the statement
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ExceptionalLawObstruction:
    shape: SelectorShape
    model: str
    established: bool
    statement: str
    witness: dict
    controls: Dict[str, dict]
    excluded_by: str = UNIQUE_ARGMAX
    theorem_reference: str = _THEOREM
    kind: str = OBSTRUCTION_KIND
    certified: bool = False
    notes: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def summary(self) -> str:
        """One line for a rendered formula's header comments."""
        w = self.witness
        return (f"[nonregular target] {self.kind}: the declared model does not "
                f"exclude ties, and at an exhibited law of it (tie probability "
                f"{w['tie_probability']}) Psi has one-sided derivatives "
                f"D+(s) = {w['D_plus_s']}, D+(-s) = {w['D_plus_minus_s']}, so no "
                f"gradient and no EIF exist there. No EIF is claimed for this "
                f"model; a candidate formula AutoEIF reports for this target holds "
                f"only under the added assumption {self.excluded_by}. See "
                f"result.target_obstruction.")

    def to_dict(self) -> dict:
        return {"kind": self.kind, "established": self.established,
                "statement": self.statement, "shape": self.shape.to_dict(),
                "target_sha256": self.shape.target_sha256, "model": self.model,
                "excluded_by": self.excluded_by, "witness": self.witness,
                "controls": self.controls,
                "theorem_reference": self.theorem_reference,
                "certified": self.certified,
                "method": "exact rational evaluation of the TARGET at explicit laws "
                          "along admissible paths; not a Lean certificate",
                "notes": list(self.notes)}


def assess(estimand, *, declared_hypotheses: Tuple[str, ...] = ()) -> Optional[ExceptionalLawObstruction]:
    """The exceptional-law statement for ``estimand`` in its declared model.

    ``None`` when the target is not a recognised selector shape, or when the
    caller declared ``unique_argmax_almost_surely`` (the exhibited law is then
    outside the model, and the regular-case theorem applies instead).
    """
    shape = recognise(estimand)
    if shape is None or UNIQUE_ARGMAX in declared_hypotheses:
        return None
    witness_law = _law(shape, tie=True, degenerate=False)
    _check_law(witness_law, outcome_continuous=shape.outcome_continuous)
    d_s, d_neg, defect, psi_t = _direction_defect(shape, witness_law)
    tie_mass = sum((c.prob for c in witness_law
                    if c.moments(shape.levels[0])[0] == c.moments(shape.levels[1])[0]),
                   Fraction(0))
    tilt_var = witness_law[0].variance(shape.levels[0])
    bound = _score_bound(witness_law[0], shape.levels[0])

    controls: Dict[str, dict] = {}
    regular = _law(shape, tie=False, degenerate=False)
    _check_law(regular, outcome_continuous=shape.outcome_continuous)
    r_s, r_neg, r_defect, _ = _direction_defect(shape, regular)
    controls["unique_optimum"] = {
        "law": _describe(shape, regular), "D_plus_s": str(r_s),
        "D_plus_minus_s": str(r_neg), "linearity_defect": str(r_defect),
        "in_declared_model": True,
        "reading": "no tie: the same path has a two-sided derivative"}
    degenerate = _law(shape, tie=True, degenerate=True)
    g_s, g_neg, g_defect, _ = _direction_defect(shape, degenerate)
    controls["degenerate_tie"] = {
        "law": _describe(shape, degenerate), "D_plus_s": str(g_s),
        "D_plus_minus_s": str(g_neg), "linearity_defect": str(g_defect),
        "in_declared_model": not shape.outcome_continuous,
        "reading": ("a tie with a conditionally degenerate outcome: every score "
                    "moves the tied arms by zero there, so the one-sided "
                    "derivatives agree -- not every tie is nonregular"
                    + ("" if not shape.outcome_continuous else
                       "; such a law has an atom in a declared-continuous "
                       "outcome, so it lies outside this model and is shown only "
                       "to locate the condition the witness needs")),
    }
    established = (defect != 0 and d_s != -d_neg and tilt_var > 0 and tie_mass > 0
                   and r_defect == 0 and g_defect == 0)
    arm1 = (f"E[{shape.outcome} | {shape.treatment} = {shape.levels[0]}"
            + (f", {shape.covariate}" if shape.covariate else "") + "]")
    arm0 = (f"E[{shape.outcome} | {shape.treatment} = {shape.levels[1]}"
            + (f", {shape.covariate}" if shape.covariate else "") + "]")
    model = ("the DSL's unrestricted model: observation "
             f"({', '.join(x for x in (shape.covariate, shape.treatment, shape.outcome) if x)}) "
             "with the declared coordinate types, positivity in both arms, and NO "
             f"restriction excluding ties ({UNIQUE_ARGMAX} is not declared)")
    score = (f"s = 1{{{shape.covariate} in {witness_law[0].where}}} · " if shape.covariate else "s = ") + \
            f"1{{{shape.treatment} = {shape.levels[0]}}} · ({shape.outcome} − {arm1})"
    statement = (
        f"The declared model ({model}) contains the law W below, at which "
        f"P(arm means tie) = {tie_mass} and Var({shape.outcome} | {shape.treatment}"
        f"{', ' + shape.covariate if shape.covariate else ''}) > 0 on the tie set. "
        f"Along the admissible path dP_t = (1 + t s) dP_W with the bounded, "
        f"conditionally centred score {score} (|s| <= {bound}), the target "
        f"Psi = {'' if shape.scale == 1 else str(shape.scale) + ' · '}"
        f"{'E_' + shape.covariate + '[' if shape.covariate else ''}{shape.operator}"
        f"({arm1}, {arm0}){']' if shape.covariate else ''} has right derivative "
        f"D+(s) = {d_s} and, along the reversed score, D+(-s) = {d_neg}. A pathwise "
        f"derivative is linear in the score, which would force D+(s) + D+(-s) = 0; "
        f"it is {defect}. So Psi has no gradient at W: no influence function and "
        f"no efficient influence function exist there ({_THEOREM}). AutoEIF "
        f"therefore withholds an EIF for this model. The returned expression is "
        f"the derivative at laws with P(arm means tie) = 0 and holds only under "
        f"that ADDED assumption ({UNIQUE_ARGMAX}), recorded as an open, "
        f"undischarged condition; that a derivative was computed at some law is "
        f"no evidence of regularity at the true law. Not every tie is "
        f"nonregular: see the degenerate-tie control.")
    witness = {
        "law": _describe(shape, witness_law), "tie_probability": str(tie_mass),
        "tilted_arm_variance": str(tilt_var), "score": score,
        "score_bound": str(bound),
        "admissible_for_abs_t_below": str(Fraction(1) / bound) if bound else "all t",
        "psi_along_path": str(psi_t),
        "D_plus_s": str(d_s), "D_plus_minus_s": str(d_neg),
        "linearity_defect": str(defect),
        "evaluated_from": "the law's own moments and the recognised operands; the "
                          "derived candidate is not read",
    }
    notes = (
        "Literature consequence, not established here: by Hirano and Porter "
        "(2012) no regular root-n consistent estimator of Psi exists at such a law "
        "(Luedtke, Carone and van der Laan 2015, p. 878).",
    )
    return ExceptionalLawObstruction(shape=shape, model=model,
                                     established=bool(established),
                                     statement=statement, witness=witness,
                                     controls=controls, notes=notes)
