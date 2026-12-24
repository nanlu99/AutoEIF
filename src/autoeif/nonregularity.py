"""Bind the nonregularity theorems to a DECLARED model -- a singular candidate
alone never yields a nonregularity statement.

``src/autoeif/regularity.py`` decides one thing: whether the expression in front
of it is an ordinary element of L2(P). A surviving Dirac in a continuous
coordinate means it is not. That is statement **S3** of
``docs/nonregularity.md`` §1, and the screen
stops there, because (S3) does not imply (S2):

    S1  the target is not a well-defined functional at all (non-identification);
    S2  the target IS a functional but is not pathwise differentiable;
    S3  one derived expression is singular, hence not in L2(P).

This module supplies the step the screen refuses to take. It takes it only from
the **declared model** -- the tangent-geometry word and whether the caller
declares a *continuous version* of the outcome regression near the level at
which the target evaluates it. Without that version (condition (M4) of
``docs/nonregularity.md``) the target is not a function of P at all and only S1 is
available. Together with the declared model, one of two routes supplies the
theorem:

* the **template route** -- a target shape read off the *lowered target*, not
  off the candidate. Two template shapes are recognised:

  ``POINT_EVALUATION``
      ``theta(c) = sum_l m(c, l) * p_L(l)`` -- a point evaluation of a
      continuum-indexed regression at a declared scalar level. Its point-evaluation coefficient is the total mass of (A, L) over
      the enumerated covariate levels, i.e. 1: it cannot vanish, so Theorem A
      applies at every law of the declared model (``docs/nonregularity.md`` §6, Remark A1).

  ``THRESHOLD_DECOMPOSITION``
      ``theta = sum_l E{m(A,l) 1(A <= c)} + sum_l m(c,l) P(A > c, L = l)`` -- a
      smooth part carrying the indicator below the threshold plus a point
      evaluation carrying the complementary mass above it. Its coefficient is ``kappa = P(A > c)``, which CAN vanish; Theorem B is
      therefore conditional on ``kappa > 0`` and ``docs/nonregularity.md`` exhibits
      a law (its §7 negative control) where the target is regular.

  On this route the regularity screen's verdict is *recorded* alongside the
  statement and is never an input to it.

* the **general route** (``SINGULAR_DERIVATIVE``, ``docs/nonregularity.md`` §12, Theorem C),
  used only when neither template shape is recognised. Its input is the
  singular part of the *compiled point-mass derivative*: a Dirac
  ``delta(a_j* - a0)`` on a continuous coordinate at a fixed level, which the
  screen reports as surviving. Theorem C needs the derivative to have the form
  ``phi + gamma(o_{-j}) delta(a_j - a0)``; the route checks the structural part
  of that form (exactly one uncleared singular term on a continuous
  coordinate, entering as a plain linear factor) and WITHHOLDS
  (``UNDECIDED_DERIVATIVE_FORM``, no claim about the target) when it fails.
  Even when it holds, S2 rests on the declaration and on hypothesis (D) of
  Theorem C, which the statement lists as open conditions.

Rules this module is written to, and which must not be relaxed
--------------------------------------------------------------
1. No statement is produced from a singular candidate alone. The template route
   reads the lowered target only; the general route reads the compiled
   derivative only together with the declared model and the open hypothesis
   (D). ``selected_by`` names the route, in the payload.
2. ``claims_target_has_no_eif`` is True only when the caller declared a
   continuous regression version AND a nonparametric-joint tangent AND either a
   template shape was recognised or Theorem C's form was established. A
   restricted model can restore regularity (``docs/nonregularity.md`` §7, Remark 2), and an
   undeclared version leaves only S1.
3. Smoothing or discretising the target removes the shape, hence the statement:
   a smoothed target (the point evaluation replaced by a draw from the exposure
   density) or a discretised exposure is not recognised, by construction.
4. The theorem's hypotheses are emitted as OPEN conditions, never as discharged
   ones. Nothing here is a proof, and nothing here touches ``eif_claim``,
   ``outcome``, ``formal_status`` or ``certified_eif``.

The level must be a **declared scalar parameter**. A run that substitutes a
number for the dose before deriving has no such declaration, and gets no statement. "Which free
symbols are legitimately the target's index" is a fact about the target that the
expression cannot supply, so it is required as a declaration, exactly as
``DSLScalarParameter`` already requires it for the verification IR.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import sympy as sp

__all__ = [
    "S1_NON_IDENTIFICATION", "S2_NONREGULARITY", "UNDECIDED_MODEL_GEOMETRY",
    "UNDECIDED_DERIVATIVE_FORM",
    "POINT_EVALUATION", "THRESHOLD_DECOMPOSITION", "SINGULAR_DERIVATIVE",
    "NonregularityStatement", "recognise", "witness_constants",
]

#: Which of the statements of docs/nonregularity.md the declared model supports.
S1_NON_IDENTIFICATION = "S1_NON_IDENTIFICATION"
S2_NONREGULARITY = "S2_NONREGULARITY"
#: Neither identification nor nonregularity follows from incomplete geometry.
UNDECIDED_MODEL_GEOMETRY = "UNDECIDED_MODEL_GEOMETRY"
#: The compiled derivative is singular but not of the form Theorem C requires:
#: neither S1 nor S2 is stated.
UNDECIDED_DERIVATIVE_FORM = "UNDECIDED_DERIVATIVE_FORM"

#: The two template shapes, kept because their theorems name the coefficient
#: (1, resp. kappa) in closed form, and the general class of Theorem C, of
#: which they are the template instances.
POINT_EVALUATION = "POINT_EVALUATION_OF_CONTINUUM_INDEXED_REGRESSION"
THRESHOLD_DECOMPOSITION = "THRESHOLD_DECOMPOSITION_WITH_POINT_EVALUATION"
SINGULAR_DERIVATIVE = "SINGULAR_POINT_MASS_DERIVATIVE_ON_CONTINUOUS_COORDINATE"

#: The derivation every ``theorem_reference`` below cites by section.
_DOC = "docs/nonregularity.md"

#: Coefficient classifications of the factor multiplying a point evaluation.
_TOTAL_MASS = "TOTAL_MASS"
_ABOVE = "THRESHOLD_MASS_ABOVE"
_BELOW = "THRESHOLD_MASS_BELOW"


# --------------------------------------------------------------------------
# the statement
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class NonregularityStatement:
    """What the DECLARED model entitles a report to say about the TARGET.

    This is a separate axis from the candidate's ``eif_claim``. It says nothing
    about the expression the derivation returned. On the template route the
    expression plays no part in it; on the general route (Theorem C) only the
    structure of the expression's singular part does, and never on its own.
    """

    statement: str
    shape: str
    #: The continuous observation coordinate the target evaluates at a point.
    coordinate: str
    #: The declared scalar parameter that supplies the level.
    level_parameter: str
    #: Human-readable value of the point-evaluation coefficient.
    coefficient: str
    coefficient_description: str
    #: ``None`` when the coefficient cannot vanish in the declared model.
    coefficient_condition: Optional[str]
    claims_target_has_no_eif: bool
    theorem_reference: str
    open_conditions: Tuple[str, ...]
    regression_version: Optional[str]
    tangent: str
    selected_by: str
    #: The singular screen's verdict. Recorded for the reader on the template
    #: route; read (never on its own) by the general route.
    candidate_screen: dict = field(default_factory=dict)
    numerical_corroboration: Optional[dict] = None
    notes: Tuple[str, ...] = ()
    scope: str = ""

    def to_json(self) -> dict:
        return {
            "statement": self.statement,
            "shape": self.shape,
            "coordinate": self.coordinate,
            "level_parameter": self.level_parameter,
            "coefficient": self.coefficient,
            "coefficient_description": self.coefficient_description,
            "coefficient_condition": self.coefficient_condition,
            "claims_target_has_no_eif": self.claims_target_has_no_eif,
            "theorem_reference": self.theorem_reference,
            "open_conditions": list(self.open_conditions),
            "declared_regression_version": self.regression_version,
            "declared_tangent": self.tangent,
            "selected_by": self.selected_by,
            "candidate_screen": dict(self.candidate_screen),
            "numerical_corroboration": self.numerical_corroboration,
            "notes": list(self.notes),
            "scope": self.scope,
        }


# --------------------------------------------------------------------------
# shape recognition, read off the LOWERED TARGET only
# --------------------------------------------------------------------------
def _undecided_model_geometry(**common) -> NonregularityStatement:
    """A theorem's missing hypothesis is not a non-identification witness.

    A restricted family can have a continuous, identified point regression and
    a regular target (for example a Gaussian location family independent of the
    exposure). An undeclared tangent likewise supplies no contrary witness.
    Keep the recognised shape and the reason for withholding both S1 and S2.
    """
    tangent = common["tangent"]
    return NonregularityStatement(
        statement=UNDECIDED_MODEL_GEOMETRY,
        claims_target_has_no_eif=False,
        theorem_reference=f"{_DOC} §7, Remark 2 (restricted models)",
        open_conditions=(
            "A model-specific argument is needed to decide identification and "
            "pathwise differentiability under the declared tangent geometry.",
        ),
        notes=(
            f"The declared tangent geometry is {tangent!r}, not the full "
            "nonparametric joint geometry required by this route. Restricted "
            "or undeclared geometry alone establishes neither non-identification "
            "nor absence of an EIF.",
        ),
        scope=(
            "UNDECIDED: neither S1 nor S2 is established by this route for the "
            "declared model. A restricted model can restore regularity; this "
            "record does not assert that it does, or that the target is "
            "unidentified. It does not upgrade eif_claim, outcome, formal_status "
            "or certified_eif."),
        **common,
    )


def _density_heads():
    from .symbols import JOINT_DENSITY, perturbed_atoms
    try:
        heads = set(perturbed_atoms())
    except Exception:
        heads = set()
    heads.add(JOINT_DENSITY)
    return heads


def _head_calls(expr, heads, arity):
    return [a for a in expr.atoms(sp.Function)
            if a.func in heads and len(a.args) == arity]


def _denominator_factors(term):
    """Split a product into (numerator factors, reciprocal factors)."""
    num, den = [], []
    for fac in sp.Mul.make_args(term):
        if isinstance(fac, sp.Pow) and fac.args[1] == -1:
            den.append(fac.args[0])
        else:
            num.append(fac)
    return num, den


def _is_point_mass(expr, heads, arity, slot, level):
    """``Integral(f(..., level, ...), other coordinates)`` -- the denominator.

    The level must sit in ``slot`` of every density head inside, and the slot
    coordinate must NOT be one of the integration variables: a point evaluation
    is precisely an evaluation that is not integrated away.
    """
    if not isinstance(expr, sp.Integral):
        return False
    calls = _head_calls(expr, heads, arity)
    if not calls or any(c.args[slot] != level for c in calls):
        return False
    bound = {lim[0] for lim in expr.limits}
    if level in bound:
        return False
    return expr.function in calls or expr.function.func in {sp.Mul, sp.Add}


def _is_point_regression_numerator(expr, heads, arity, slot, level):
    """``Integral(weight * f(..., level, ...), y)`` -- the numerator.

    The weight must be a function of the integration variables and must not
    itself be a density head; that is what makes the ratio a conditional mean at
    the level rather than another mass.
    """
    if not isinstance(expr, sp.Integral):
        return False
    calls = _head_calls(expr, heads, arity)
    if not calls or any(c.args[slot] != level for c in calls):
        return False
    bound = {lim[0] for lim in expr.limits}
    if level in bound:
        return False
    factors = sp.Mul.make_args(expr.function)
    weights = [f for f in factors if f not in calls]
    if not weights:
        return False                      # a bare mass, not a regression
    weight = sp.Mul(*weights)
    return bool(weight.free_symbols & bound) and not _head_calls(
        weight, heads, arity)


def _coefficient_kind(expr, heads, arity, slot, level):
    """Classify the factor multiplying a point evaluation."""
    if not isinstance(expr, sp.Integral):
        return None
    calls = _head_calls(expr, heads, arity)
    if not calls:
        return None
    slot_args = {c.args[slot] for c in calls}
    if len(slot_args) != 1:
        return None
    running = next(iter(slot_args))
    bound = {lim[0] for lim in expr.limits}
    if running not in bound:
        return None                       # the coordinate is not integrated
    if any(lim[1:] != (-sp.oo, sp.oo) for lim in expr.limits):
        return None
    steps = list(expr.atoms(sp.Heaviside))
    if not steps:
        return _TOTAL_MASS
    if len(steps) != 1:
        return None
    arg = steps[0].args[0]
    if sp.expand(arg - (running - level)) == 0:
        return _ABOVE
    if sp.expand(arg + (running - level)) == 0:
        return _BELOW
    return None


def _classify_point_term(term, heads, arity, slot, level):
    """Return the coefficient kind when ``term`` is a point evaluation."""
    num, den = _denominator_factors(term)
    if len(den) != 1 or not _is_point_mass(den[0], heads, arity, slot, level):
        return None
    numerators = [f for f in num
                  if _is_point_regression_numerator(f, heads, arity, slot, level)]
    if len(numerators) != 1:
        return None
    rest = [f for f in num if f is not numerators[0]]
    kinds = set()
    for factor in rest:
        # ``is_Number``, not ``is_number``: a closed Integral over a density has
        # no free symbols and would answer True to the latter, silently
        # discarding the very factor whose kind decides the shape.
        if factor.is_Number:
            continue
        kind = _coefficient_kind(factor, heads, arity, slot, level)
        if kind is None:
            return None
        kinds.add(kind)
    if len(kinds) != 1:
        return None
    return next(iter(kinds))


def _is_complementary_smooth_term(term, heads, arity, slot, level):
    """A smooth term carrying the indicator BELOW the level.

    Required for the threshold shape: without it the expression is some other
    mixture that happens to contain a point evaluation, and this module has no
    theorem about that.
    """
    if not isinstance(term, sp.Integral):
        return False
    calls = _head_calls(term, heads, arity)
    if not calls or any(c.args[slot] == level for c in calls):
        return False
    bound = {lim[0] for lim in term.limits}
    steps = list(term.atoms(sp.Heaviside))
    if len(steps) != 1:
        return False
    arg = steps[0].args[0]
    for running in bound:
        if sp.expand(arg + (running - level)) == 0:
            return True
    return False


def _recognise_shape(lowered, continuous_slots, levels, arity):
    """Return ``(shape, slot_name, level)`` or ``None``. Never raises."""
    heads = _density_heads()
    terms = sp.Add.make_args(lowered)
    for slot, name in continuous_slots:
        for level in levels:
            point_kinds, smooth, other = [], 0, 0
            for term in terms:
                kind = _classify_point_term(term, heads, arity, slot, level)
                if kind is not None:
                    point_kinds.append(kind)
                elif _is_complementary_smooth_term(term, heads, arity, slot, level):
                    smooth += 1
                else:
                    other += 1
            if other or not point_kinds:
                continue
            kinds = set(point_kinds)
            if kinds == {_TOTAL_MASS} and smooth == 0:
                return POINT_EVALUATION, name, level
            if kinds == {_ABOVE} and smooth:
                return THRESHOLD_DECOMPOSITION, name, level
    return None


# --------------------------------------------------------------------------
# numerical corroboration -- a re-run, not a quotation
# --------------------------------------------------------------------------
_EVIDENCE = ("results", "evidence", "nonregularity-witness-02",
             "exact-constants.json")

_HS = (sp.Rational(1, 4), sp.Rational(1, 16), sp.Rational(1, 64),
       sp.Rational(1, 256), sp.Rational(1, 1024))


def witness_constants(shape: str) -> dict:
    """Recompute, in exact arithmetic, the constants of docs/nonregularity.md.

    This recomputes the constants of
    ``results/evidence/nonregularity-witness-02/exact-constants.json`` for the
    recognised shape, and it is run here rather than quoted so the numbers
    cannot drift away from the code that reports them.
    When the committed evidence file is present the recomputation is compared
    against it, and the comparison is reported as a fact, not as a proof.

    Corroboration, never proof: one explicit law, no Lean kernel, no statement
    about any other law.
    """
    u = sp.Symbol("u", real=True)
    h = sp.Symbol("h", positive=True)
    K = (1 - u**2) ** 2                      # the C^1 quartic bump kernel
    score_norm_sq = sp.integrate(K * K, (u, -1, 1))          # 256/315
    left_mass = sp.integrate(K, (u, -1, 0))                  # 8/15
    score_norm = sp.sqrt(score_norm_sq)

    if shape == POINT_EVALUATION:
        # Coefficient identically 1: d/dt Psi = b_h(c) = h^{-1/2}.
        derivative = 1 / sp.sqrt(h)
        law = (f"witness law P0 of {_DOC} §11: L fair on {{0,1}}; "
               "A ~ Uniform[0,1] independent of L; Y | A=a ~ N(a,1); c = 1/2")
        key, control = "point_evaluation_derivative_in_h", None
    else:
        kappa = sp.Rational(1, 2)            # P(A > 1/2) at the witness law
        derivative = sp.sqrt(h) * left_mass + kappa / sp.sqrt(h)
        law = (f"witness law P0 of {_DOC} §11: L fair on {{0,1}}; "
               "A ~ Uniform[0,1] independent of L; Y | A=a ~ N(a,1); c = 1/2, "
               "so kappa = P(A > c) = 1/2")
        key = "threshold_policy_derivative_in_h"
        nc = 2 * sp.sqrt(h) * left_mass      # kappa = 0 at the control law P1
        control = {
            "law": (f"negative control P1 of {_DOC} §7: "
                    "A | L ~ Uniform[0,1/2] (density 2), c = 1/2, so kappa = 0"),
            "derivative_in_h": str(nc),
            "limit_as_h_to_zero": str(sp.limit(nc, h, 0, dir="+")),
            "verdict": ("the point-evaluation contribution CANCELS, the "
                        "derivative stays bounded against the same score norms, "
                        "and the target coincides with E[Y], which is regular "
                        "with influence function Y - Psi."),
        }

    rows = [{"h": str(hv),
             "score_norm_squared": str(score_norm_sq),
             "derivative": str(sp.nsimplify(derivative.subs(h, hv))),
             "ratio_to_score_norm": str(
                 sp.simplify(derivative.subs(h, hv) / score_norm))}
            for hv in _HS]

    out = {
        "label": "NUMERICAL_CORROBORATION_NOT_PROOF",
        "recomputed_from": ("results/evidence/nonregularity-witness-02/"
                            "exact-constants.json (witness_law_P0, "
                            "negative_control_law_P1), recomputed here"),
        "law": law,
        "kernel": "K(u) = (1 - u^2)^2 on [-1, 1]; b_h(a) = h^{-1/2} K((a-c)/h)",
        "score_norm_squared": str(score_norm_sq),
        "score_norm_is_independent_of_h": True,
        "derivative_in_h": str(derivative),
        "limit_as_h_to_zero": str(sp.limit(derivative, h, 0, dir="+")),
        "rows": rows,
        "scope": ("Exact rational/radical arithmetic at ONE explicit law. It "
                  "checks constants appearing in the proof; it is not the "
                  "proof, is not a Lean kernel run, and says nothing about "
                  "laws other than the ones named here."),
    }
    if control is not None:
        out["negative_control"] = control

    root = Path(__file__).resolve().parents[2]
    evidence = root.joinpath(*_EVIDENCE)
    if not evidence.exists():
        out["agrees_with_committed_evidence"] = "EVIDENCE_FILE_NOT_PRESENT"
    else:
        import json
        try:
            recorded = json.loads(evidence.read_text())["witness_law_P0"]
            out["agrees_with_committed_evidence"] = bool(
                recorded[key] == str(derivative)
                and recorded["score_norm_squared"] == str(score_norm_sq))
        except Exception:
            out["agrees_with_committed_evidence"] = "EVIDENCE_FILE_UNREADABLE"
    return out


# --------------------------------------------------------------------------
# the public entry point
# --------------------------------------------------------------------------
_COMMON_CONDITIONS = (
    "(M1) every enumerated level l of the discrete covariate has p_L(l) > 0.",
    "(M2) the conditional exposure density g(.|l) exists, is continuous, "
    "strictly positive and bounded on a neighbourhood N of the declared level.",
    "(M3) E[Y^2] < infinity.",
    "(M4) a version of the outcome regression a -> m(a,l) continuous on N. "
    "This is the DECLARED regression version; declaring it is what makes the "
    "target a function of P at all, and this run records the declaration "
    "rather than establishing it.",
    "(M5) the outcome conditional has a location score with Fisher information "
    "bounded above and away from zero on N, and the location-shift family is "
    "differentiable in quadratic mean at 0 with an O(beta^4) remainder uniform "
    "over N. Verified in closed form only for Gaussian residuals "
    f"({_DOC} §5(ii), §10 item 2).",
    "The declared model contains the bump submodels P_{t,h} of "
    f"{_DOC} §5 for all small h > 0. A smaller model can restore regularity "
    f"({_DOC} §7, Remark 2).",
)

_SCOPE = (
    "This is a statement about the TARGET under the DECLARED model, selected "
    "by the declared model and the recognised target shape. It is not a Lean "
    "certificate, it does not upgrade eif_claim, outcome, formal_status or "
    "certified_eif, and it is not derived from the returned candidate. The "
    "hypotheses above are OPEN conditions recorded against this run, not "
    "conditions this run discharged."
)

_NOT_FROM_CANDIDATE = (
    "DECLARED_MODEL_AND_RECOGNISED_TARGET_SHAPE "
    "(the singular-candidate screen is recorded below and is NOT an input to "
    "this selection; S3 does not imply S2)"
)


_FROM_COMPILED_DERIVATIVE = (
    "DECLARED_MODEL_AND_SINGULAR_COMPILED_DERIVATIVE "
    "(general route, Theorem C: neither template shape was recognised; the "
    "input is the singular part of the compiled point-mass derivative together "
    "with the declared model, and S2 also rests on the open hypothesis (D). A "
    "singular candidate alone (S3) does not imply S2)"
)


@dataclass(frozen=True)
class _SingularForm:
    """What the general route read off the compiled point-mass derivative."""

    coordinate: str
    level: sp.Expr
    #: ``gamma``, the coefficient of the Dirac; ``None`` when not isolated.
    coefficient: Optional[sp.Expr]
    #: Why the form ``phi + gamma * delta(a_j - a0)`` of Theorem C is NOT
    #: established; empty when its structural part is.
    not_established: Tuple[str, ...] = ()
    #: Further open conditions the reading introduced.
    extra_conditions: Tuple[str, ...] = ()


def _point_dirac(delta, continuous, observed):
    """``(coordinate, level, star)`` when ``delta`` is ``delta(coord* - level)``
    on a CONTINUOUS coordinate, linear in ``coord*``, at a level that is a fixed
    point (a declared scalar, a constant, an expression in fixed symbols --
    never another coordinate or an integration variable); else ``None``."""
    if len(delta.args) != 1:
        return None                       # a derivative of a Dirac
    arg = delta.args[0]
    stars = [x for x in arg.free_symbols
             if x.name.endswith("_star") and x.name[:-5] in continuous]
    if len(stars) != 1:
        return None
    star = stars[0]
    try:
        poly = sp.Poly(arg, star)
    except Exception:
        return None
    if poly.degree() != 1 or poly.coeff_monomial(star) == 0:
        return None
    level = sp.solve(arg, star)
    if len(level) != 1:
        return None
    level = level[0]
    if any((x.name.endswith("_star") or x.name in observed)
           for x in level.free_symbols):
        return None                       # a diagonal or a binder, not a point
    return star.name[:-5], level, star


def _singular_derivative_shape(candidate, regularity,
                               observation) -> Optional[_SingularForm]:
    """Read the general class off the COMPILED DERIVATIVE.

    Returns ``None`` (the route does not apply) unless the singular screen
    reports a surviving term and the compiled derivative carries at least one
    ``delta(coord* - level)`` of the kind :func:`_point_dirac` accepts, which
    the screen reports as surviving.

    Otherwise returns a :class:`_SingularForm`. Theorem C needs the derivative
    to be ``phi + gamma(o_{-j}) delta(a_j - a0)`` with ``phi`` in ``L2(P)``;
    its structural part is established only when

    * exactly one such point-mass Dirac survives (every hit is examined, none
      is dropped);
    * the screen clears every other Dirac on a coordinate not known to be
      discrete (sifted, or with a vanishing coefficient), so no other
      singular term sits in ``phi``; and
    * the Dirac enters as a plain linear factor, so that ``gamma`` can be
      isolated (``regularity._linear_free_coefficient``); a nested, squared
      or otherwise non-linear occurrence is not of the form.

    Each failure is recorded in ``not_established`` and the caller WITHHOLDS.
    ``phi`` in ``L2(P)``, the integrability of ``gamma`` and the non-vanishing
    of ``gamma`` are never checked here; they are emitted as OPEN conditions.
    """
    from . import regularity as _reg
    if candidate is None or regularity is None:
        return None
    if getattr(regularity, "status", None) != _reg.SINGULAR_TERM_SURVIVES:
        return None
    continuous = {v.name for v in observation if v.continuous}
    observed = {v.name for v in observation}
    terms = tuple(getattr(regularity, "terms", ()))
    surviving = {t.printed for t in terms
                 if t.continuous_coordinate is True and not t.sifted_by_integral
                 and not t.coefficient_vanishes}
    # Every Dirac the screen did not clear, on a coordinate not known to be
    # discrete: a continuous one, or one whose modality is undecided.
    uncleared = {t.printed for t in terms
                 if t.continuous_coordinate is not False
                 and not t.sifted_by_integral and not t.coefficient_vanishes}
    if not surviving:
        return None
    hits = []
    for delta in sorted(candidate.atoms(sp.DiracDelta), key=sp.srepr):
        if str(delta) not in surviving:
            continue
        point = _point_dirac(delta, continuous, observed)
        if point is not None:
            hits.append((delta, *point))
    if not hits:
        return None

    reasons = []
    if len(hits) > 1:
        reasons.append(
            "more than one point-mass Dirac on a continuous coordinate survives "
            f"in the compiled derivative ({', '.join(str(d) for d, *_ in hits)}); "
            "Theorem C is stated for a single singular term "
            "phi + gamma * delta(a_j - a0), so its form is not established.")
    others = sorted(uncleared - {str(d) for d, *_ in hits})
    if others:
        reasons.append(
            "the singular screen leaves further Dirac terms uncleared "
            f"({', '.join(others)}), so the remainder phi is not shown to be "
            "free of singular terms and the form phi + gamma * delta(a_j - a0) "
            "with phi in L2(P) is not established.")
    delta, coordinate, level, star = hits[0]
    coefficient = None
    extra: Tuple[str, ...] = ()
    if len(hits) == 1:
        coefficient = _reg._linear_free_coefficient(candidate, delta)
        if coefficient is None:
            reasons.append(
                f"{delta} does not enter the compiled derivative as a plain "
                "linear factor (it is nested inside another expression, raised "
                "to a power or repeated in a product), so the derivative is not "
                f"of the form phi + gamma * {delta} and gamma cannot be "
                "isolated.")
        elif star in coefficient.free_symbols:
            # delta(a - a0) * gamma(a, .) = delta(a - a0) * gamma(a0, .) when
            # gamma is continuous in a at a0: display gamma at the level and
            # record the continuity it needs.
            coefficient = coefficient.xreplace({star: level})
            extra = (
                f"the coefficient of {delta} depends on {star}; it is displayed "
                f"evaluated at {star} = {level}, which is the same distribution "
                f"when the coefficient is continuous in {coordinate} at the "
                "level.",)
    return _SingularForm(coordinate=coordinate, level=level,
                         coefficient=coefficient,
                         not_established=tuple(reasons),
                         extra_conditions=extra)


def _screen_record(regularity, *, read_by_general_route: bool = False) -> dict:
    if regularity is None:
        return {"status": "NOT_PRODUCED",
                "is_an_input_to_this_statement": False}
    if read_by_general_route:
        note = ("the general route reads the surviving point-mass term off the "
                "compiled derivative and requires this screen to report it as "
                "surviving. A surviving Dirac alone is a verdict on the "
                "candidate (S3); the declared model and hypothesis (D) of "
                "Theorem C are required as well.")
    else:
        note = ("recorded for the reader. A surviving Dirac is a verdict on "
                "the candidate (S3); it neither produced nor could produce "
                "the statement above.")
    return {
        "status": getattr(regularity, "status", "NOT_PRODUCED"),
        "is_l2_candidate": bool(getattr(regularity, "is_l2_candidate", False)),
        "is_an_input_to_this_statement": read_by_general_route,
        "note": note,
    }


def recognise(*, model, lowered, regularity=None,
              candidate=None) -> Optional[NonregularityStatement]:
    """Emit the statement the declared model and the target support.

    ``model`` is a ``DSLModelDeclaration``; ``lowered`` is the lowered target;
    ``regularity`` is the singular screen's report and ``candidate`` the
    compiled point-mass derivative. The template route reads ``lowered`` only
    and records ``regularity`` without consulting it. When neither template
    shape is recognised, the general route (``docs/nonregularity.md`` §12, Theorem C) reads
    ``candidate`` and ``regularity`` (see :func:`_singular_derivative_shape`).
    Returns ``None`` when neither route applies. A smoothed target or a
    discretised exposure is never a template shape.
    """
    from .dsl_report import (
        NONPARAMETRIC_JOINT,
        REGRESSION_VERSION_CONTINUOUS,
    )

    if lowered is None:
        return None
    # The declared levels are matched BY NAME against the symbols the target
    # actually uses: a level is a fact about the target, and the assumptions
    # a caller happened to attach to its Symbol (real=True or not) are not.
    declared = {q.name for q in getattr(model, "scalar_parameters", ())}
    levels = tuple(sorted((x for x in lowered.free_symbols
                           if isinstance(x, sp.Symbol) and x.name in declared),
                          key=lambda x: x.name))
    observation = tuple(model.observation)
    continuous_slots = tuple((i, v.name) for i, v in enumerate(observation)
                             if v.continuous)
    if not continuous_slots:
        return None
    found = None
    if levels:
        try:
            found = _recognise_shape(lowered, continuous_slots, levels,
                                     len(observation))
        except Exception:
            found = None
    if found is None:
        general = _singular_derivative_shape(candidate, regularity, observation)
        if general is None:
            return None
        return _general_statement(model, regularity, general)
    shape, coordinate, level = found

    version = getattr(model, "regression_version", None)
    tangent = model.tangent_geometry()
    entitled = (version == REGRESSION_VERSION_CONTINUOUS
                and tangent == NONPARAMETRIC_JOINT)

    if shape == POINT_EVALUATION:
        coefficient = "1"
        description = (
            "the total mass of (exposure, covariate) over the enumerated "
            "covariate levels, i.e. sum_l p_L(l) = 1. It cannot vanish, so the "
            "theorem carries no coefficient condition and applies at every law "
            "of the declared model.")
        condition = None
        theorem = f"{_DOC} §6, Theorem A (with Remark A1)"
        # Annotated because the two shapes carry a different number of
        # remarks -- one here, two in the `else` -- and the inferred type of
        # the first assignment would otherwise fix the length at one.
        extra: tuple[str, ...] = (
            "The enumerated covariate levels exhaust the discrete coordinate, "
            "so the point-evaluation coefficient is exactly 1. If they do not, "
            "the coefficient is the sum over the enumerated levels, which is "
            "still strictly positive under (M1) and the theorem still applies.",
        )
    else:
        coefficient = f"kappa = P({coordinate} > {level})"
        description = (
            "the exposure mass strictly above the declared level. Unlike the "
            "point-evaluation shape this CAN vanish, which is why the theorem "
            "is conditional and is not a universal nonexistence claim.")
        condition = f"kappa = P({coordinate} > {level}) > 0"
        theorem = f"{_DOC} §6, Theorem B (with Remark B1 and §7)"
        extra = (
            f"kappa = P({coordinate} > {level}) > 0 is AUTOMATIC under the "
            "two-sided (M2), since the exposure density is strictly positive "
            "on both sides of the level. It fails only in the one-sided model "
            "where the level sits at the right edge of the exposure support.",
            f"At kappa = 0 the target is REGULAR: {_DOC} §7, Proposition 2 "
            "exhibits such a law, where the target coincides with E[Y] and has "
            "influence function Y - Psi, so the statement is not a universal "
            "nonexistence claim.",
        )

    if tangent != NONPARAMETRIC_JOINT:
        return _undecided_model_geometry(
            shape=shape, coordinate=coordinate, level_parameter=str(level),
            coefficient=coefficient, coefficient_description=description,
            coefficient_condition=condition, regression_version=version,
            tangent=tangent, selected_by=_NOT_FROM_CANDIDATE,
            candidate_screen=_screen_record(regularity))

    if not entitled:
        reason = []
        if version != REGRESSION_VERSION_CONTINUOUS:
            reason.append(
                "no continuous regression version is declared, so the target "
                "is not a well-defined function of P: two versions of the "
                "regression agreeing P-a.e. give different values at the "
                f"level ({_DOC} §4, Proposition 1). Only non-identification (S1) is available.")
        if tangent != NONPARAMETRIC_JOINT:
            reason.append(
                f"the declared tangent geometry is {tangent!r}; the theorems "
                "require a model containing the bump submodels, and a "
                f"restricted model can restore regularity ({_DOC} §7, "
                "Remark 2). S2 is withheld.")
        return NonregularityStatement(
            statement=S1_NON_IDENTIFICATION,
            shape=shape,
            coordinate=coordinate,
            level_parameter=str(level),
            coefficient=coefficient,
            coefficient_description=description,
            coefficient_condition=condition,
            claims_target_has_no_eif=False,
            theorem_reference=f"{_DOC} §4, Proposition 1",
            open_conditions=(
                "(M1) every enumerated level l of the discrete covariate has "
                "p_L(l) > 0.",
                "The exposure is continuous at the declared level, so the "
                "event {exposure = level} is P-null and the regression's value "
                "there is not determined by P.",
            ),
            regression_version=version,
            tangent=tangent,
            selected_by=_NOT_FROM_CANDIDATE,
            candidate_screen=_screen_record(regularity),
            numerical_corroboration=None,
            notes=tuple(reason),
            scope=(
                f"Non-identification only ((S1) of {_DOC} §1). Non-identification is not nonregularity: there is no "
                "functional to differentiate, so nothing here says the target "
                "would fail to be pathwise differentiable in a model where it "
                "IS well defined. Declare a continuous regression version and "
                "a nonparametric-joint tangent to obtain that statement."),
        )

    return NonregularityStatement(
        statement=S2_NONREGULARITY,
        shape=shape,
        coordinate=coordinate,
        level_parameter=str(level),
        coefficient=coefficient,
        coefficient_description=description,
        coefficient_condition=condition,
        claims_target_has_no_eif=True,
        theorem_reference=theorem,
        open_conditions=_COMMON_CONDITIONS + extra,
        regression_version=version,
        tangent=tangent,
        selected_by=_NOT_FROM_CANDIDATE,
        candidate_screen=_screen_record(regularity),
        numerical_corroboration=witness_constants(shape),
        notes=(
            "S2 supersedes S1 here: under the declared continuous version the "
            "target IS a well-defined functional, so Proposition 1 no longer "
            f"applies ({_DOC} §4) and the obstruction is the absence of an "
            "L2_0(P) gradient, not ambiguity of the target.",
            "No regular asymptotically linear estimator exists, hence no "
            "root-n-consistent regular one; that step is the standard "
            f"convolution-theorem consequence and is cited, not reproved "
            f"({_DOC} §10 item 4).",
        ),
        scope=_SCOPE,
    )



_GENERAL_SCOPE = (
    "This is a statement about the TARGET under the DECLARED model, selected "
    "by the declared model and the singular part of the compiled point-mass "
    "derivative (Theorem C). A singular candidate alone (S3) does not yield "
    "it: it also rests on the declaration and on hypothesis (D), which this "
    "run records and does not establish. It is not a Lean certificate, and it "
    "does not upgrade eif_claim, outcome, formal_status or certified_eif. The "
    "hypotheses above are OPEN conditions recorded against this run, not "
    "conditions this run discharged."
)


def _general_statement(model, regularity,
                       form: _SingularForm) -> NonregularityStatement:
    """Theorem C, the general criterion of which the two templates are the
    instances with the coefficient in closed form.

    In a model containing the tilted paths ``dP_t = (1 + t s_{h,w}) dP``,
    ``s_{h,w} = b_h(a_j) w(o_{-j}) - E[b_h(a_j) w(o_{-j})]``, concentrating at
    a level ``a0`` of a continuous coordinate (declared ``nonparametric_joint``),
    for a target that is a well-defined functional (declared continuous
    regression version), let the compiled point-mass derivative be
    ``phi(o) + gamma(o_{-j}) delta(a_j - a0)`` with ``phi`` in ``L2(P)`` and
    ``int |gamma| p(a0, .) < infinity``, and assume hypothesis (D): paired with
    the score as a distribution it gives the derivative along those paths.
    Then the derivative equals ``h^{-1/2}`` times the trace
    ``int gamma(o_{-j}) w(o_{-j}) p(a0, o_{-j}) do_{-j}`` up to ``O(1)``, while
    ``||s_{h,w}||`` stays bounded: if ``gamma`` is not zero
    ``p(a0, .)``-almost everywhere, no ``L2(P)`` gradient represents the
    derivative. For a singular compiled derivative there is no Lean
    representer certificate and no end-to-end certificate, so (D) is
    assumed, checked neither in Lean nor numerically; it is emitted as an
    open condition. When the structural part of the form is not established
    (``form.not_established``) the statement is withheld.
    """
    from .dsl_report import NONPARAMETRIC_JOINT, REGRESSION_VERSION_CONTINUOUS

    version = getattr(model, "regression_version", None)
    tangent = model.tangent_geometry()
    entitled = (version == REGRESSION_VERSION_CONTINUOUS
                and tangent == NONPARAMETRIC_JOINT)
    coordinate, level = form.coordinate, form.level
    coefficient = form.coefficient
    dirac = f"delta({coordinate}* - {level})"
    coeff_text = str(coefficient) if coefficient is not None else "not isolated"
    condition = (
        f"the coefficient gamma = {coeff_text} of {dirac} in the compiled "
        f"point-mass derivative is not zero p({level}, .)-almost everywhere, "
        f"where p({level}, .) is the joint density at {coordinate} = {level}.")
    conditions = (
        f"the coordinate {coordinate} is continuous and its marginal density "
        f"is bounded on a neighbourhood N of the level {level}; p is the "
        f"density (Lebesgue measure in {coordinate} times the dominating "
        "measure of the other coordinates) in the version fixed by the "
        f"declared continuous version, so p({level}, .) is defined.",
        "the target is a well-defined functional on the declared model: the "
        "regressions it evaluates at the level admit the declared continuous "
        "version near the level.",
        f"the declared model contains the paths dP_t = (1 + t s) dP with "
        f"s = b_h({coordinate}) w - E[b_h({coordinate}) w], "
        f"b_h(a) = h^(-1/2) (1 - ((a - {level})/h)^2)^2, for small h > 0 and "
        f"the bounded direction w = sign(gamma) 1(|gamma| <= M) ({_DOC} §12). "
        "In a model that requires a continuous regression version this is an "
        "additional hypothesis.",
        f"the compiled point-mass derivative is phi + gamma * {dirac} with "
        f"phi in L2(P) and int |gamma| p({level}, .) < infinity. This run "
        f"checks only that {dirac} is the one singular term the screen leaves "
        "uncleared and that it enters as a plain linear factor; phi in L2(P) "
        "and the integrability of gamma are not checked.",
        f"hypothesis (D) of {_DOC} §12, Theorem C: paired with the score as a "
        "distribution, the compiled derivative gives the derivative of the "
        "target along these paths. A singular compiled derivative has no Lean "
        "representer certificate and no end-to-end certificate, and this run "
        "makes no numerical check of (D): it rests on the formal symbolic "
        "calculation alone and is an open hypothesis of the statement, assumed "
        "and not checked.",
        *form.extra_conditions,
        condition,
    )
    common = dict(
        shape=SINGULAR_DERIVATIVE, coordinate=coordinate,
        level_parameter=str(level), coefficient=coeff_text,
        coefficient_description=(
            "the coefficient gamma of the singular term of the compiled "
            "point-mass derivative; it is the object the template theorems "
            "evaluate in closed form (1, resp. kappa) and is displayed here "
            "with its non-vanishing as an open condition instead"),
        coefficient_condition=condition,
        regression_version=version, tangent=tangent,
        selected_by=_FROM_COMPILED_DERIVATIVE,
        candidate_screen=_screen_record(regularity,
                                        read_by_general_route=True),
        numerical_corroboration=None,
    )
    if form.not_established:
        # Fail closed: Theorem C's hypothesis is not established, so neither
        # S2 (no EIF) nor S1 (no functional) is stated.
        return NonregularityStatement(
            statement=UNDECIDED_DERIVATIVE_FORM,
            claims_target_has_no_eif=False,
            theorem_reference=(f"{_DOC} §12, Theorem C (its form hypothesis is "
                               "not established; the theorem is not applied)"),
            open_conditions=conditions,
            notes=form.not_established + (
                "A compiled derivative that is not of the form of Theorem C "
                "establishes neither S1 nor S2; nothing is stated about "
                "whether the target has an EIF.",),
            scope=(
                "UNDECIDED: the compiled derivative is singular (S3) but its "
                "form is not the one Theorem C requires, so neither S1 nor S2 "
                "is stated. It is not a Lean certificate, and it does not "
                "upgrade eif_claim, outcome, formal_status or certified_eif."),
            **common,
        )
    if tangent != NONPARAMETRIC_JOINT:
        return _undecided_model_geometry(**common)
    if not entitled:
        reason = []
        if version != REGRESSION_VERSION_CONTINUOUS:
            reason.append(
                "no continuous regression version is declared, so a point "
                "evaluation of the target is not determined by P; only S1 is "
                "available.")
        if tangent != NONPARAMETRIC_JOINT:
            reason.append(
                f"the declared tangent geometry is {tangent!r}; Theorem C "
                "needs the bump submodels in the model, and a restricted model "
                "can restore regularity. S2 is withheld.")
        return NonregularityStatement(
            statement=S1_NON_IDENTIFICATION,
            claims_target_has_no_eif=False,
            theorem_reference=f"{_DOC} §4, Proposition 1",
            open_conditions=conditions,
            notes=tuple(reason),
            scope=(f"Non-identification only ((S1) of {_DOC} §1). Declare a continuous regression version and a "
                   "nonparametric-joint tangent to obtain the S2 statement."),
            **common,
        )
    return NonregularityStatement(
        statement=S2_NONREGULARITY,
        claims_target_has_no_eif=True,
        theorem_reference=(f"{_DOC} §12, Theorem C (the general criterion; "
                           "Theorems A and B of §6 are its template instances)"),
        open_conditions=conditions,
        notes=(
            "The coefficient condition is OPEN: at a law where the displayed "
            "coefficient vanishes on the level set the target may be "
            "regular (the threshold shape at kappa = 0 is such a law).",
            "No regular asymptotically linear estimator exists where the "
            "conditions hold; the convolution-theorem step is cited, not "
            f"reproved ({_DOC} §10 item 4).",
        ),
        scope=_GENERAL_SCOPE,
        **common,
    )
