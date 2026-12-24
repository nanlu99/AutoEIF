"""Decline a point-evaluation target that has no L²(P) gradient.

A statement about the TARGET in a DECLARED MODEL, never about a candidate:

* the target's shape is recognised from its LOWERED form only
  (:func:`autoeif.nonregularity._recognise_shape`: a point evaluation
  ``Σ_l m(c, l) p(l)``, or a threshold decomposition whose point evaluation
  carries the mass above the level), and a production rebuild of that shape
  must lower alpha-equal to it;
* the declared model must contain the nonparametric-joint tangent and a
  continuous version of the regression near the level -- without the version
  the target is not a function of the law (non-identification, which is not
  nonregularity), and a restricted tangent can restore regularity;
* an exact WITNESS is computed at an explicit law ``W`` of the declared model:
  along the bounded scores ``s_h = b_h(A)(Y − m(A, L))``, ``b_h(a) =
  h^{-1/2} K((a − c)/h)``, ``K(u) = (1 − u²)²``, the target is affine in ``t``
  and its derivative ``D(s_h)`` grows like ``h^{-1/2}`` while ``‖s_h‖`` stays
  bounded. Two independent readings must agree exactly: the closed form from the
  law's moments and the recognised operands, and the hash-bound lowered target
  itself evaluated at the tilted law by an exact piecewise-polynomial evaluator.
  A lower bound ``D(s_h)²/‖s_h‖² ≥ C/h`` is checked as a polynomial inequality on
  ``(0, 1/4]``. If an ``L²(P_W)`` element represented the derivative,
  Cauchy–Schwarz would bound that ratio by its squared norm: so there is no
  gradient, influence function or EIF at ``W``. The residual of ``W`` (and of
  ``W0``) is Epanechnikov, whose location Fisher information is infinite, so
  ``W`` lies outside the model ``M_cont`` of ``docs/nonregularity.md`` (it violates
  (M5)): the witness is a self-contained run of the Cauchy–Schwarz argument of
  §6 along tilted paths, not an instance of Theorem A or B (§12, Remark C2).

Exact rationals only: no float, no ``nsimplify``, no ``limit`` in any decision.
The record is not a Lean certificate (``certified = False``), like the exceptional-law obstruction record.
Timeouts, unevaluable atoms, unrecognised syntax, an undeclared version or a
restricted tangent are never nonregularity: each withholds, with its reason.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

import sympy as sp

__all__ = ["KIND", "NonregularTargetError", "PointEvaluationObstruction", "assess",
           "point_evaluation_target", "threshold_target"]

#: The established kind a harness reads; a statement about the TARGET.
KIND = "POINT_EVALUATION_NO_L2_GRADIENT"

_DOC = "docs/nonregularity.md"
_HS = (sp.Rational(1, 4), sp.Rational(1, 16))
_SIGMA2 = sp.Rational(1, 5)           # Var(e), e ~ 3/4 (1 - e²) on [-1, 1]


class NonregularTargetError(ValueError):
    """``derive(..., model=M)`` declines: the target is not pathwise
    differentiable on the declared model. ``.obstruction`` is the record."""

    def __init__(self, obstruction: "PointEvaluationObstruction"):
        self.obstruction = obstruction
        super().__init__(obstruction.summary())


@dataclass(frozen=True)
class PointEvaluationObstruction:
    kind: str
    established: bool
    claims_target_has_no_eif: bool
    statement: str
    withheld_reason: str
    shape: Dict[str, Any]
    model: Dict[str, Any]
    hypotheses_at_witness: Dict[str, Any] = field(default_factory=dict)
    witness: Dict[str, Any] = field(default_factory=dict)
    controls: Dict[str, Any] = field(default_factory=dict)
    theorem_reference: str = ""
    certified: bool = False
    method: str = ("exact rational arithmetic at an exhibited law of the declared model "
                   "(two independent readings); not a Lean certificate")
    selected_by: str = "the declared model and the recognised LOWERED target; no candidate"

    @property
    def target_sha256(self) -> str:
        return self.shape.get("target_sha256", "")

    @property
    def model_sha256(self) -> str:
        return self.model.get("model_sha256", "")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["target_sha256"] = self.target_sha256
        d["model_sha256"] = self.model_sha256
        return d

    def summary(self) -> str:
        if self.established:
            return (f"{self.kind}: the {self.shape.get('template')} target is not pathwise "
                    f"differentiable on the declared model (no L2 gradient at an exhibited "
                    f"law)")
        return f"{self.kind} withheld: {self.withheld_reason}"


# ---------------------------------------------------------------------------
# production builders
# ---------------------------------------------------------------------------
def _sym(v):
    return v.symbol() if hasattr(v, "symbol") else v


def _parts(outcome, exposure, covariate, order):
    from .symbols import JOINT_DENSITY, all_rvs

    f = JOINT_DENSITY
    Y, A, L = (_sym(v) for v in (outcome, exposure, covariate))
    names = [x.name for x in (order or all_rvs())]
    if sorted(names) != sorted(x.name for x in (Y, A, L)):
        raise ValueError(f"the registry holds {names}; the target needs exactly "
                         f"{[Y.name, A.name, L.name]}")
    Yp = sp.Symbol(f"{Y.name}prime", real=True)

    def dens(**vals):
        return f(*[vals[n] for n in names])

    def f_al(a, lv):
        return sp.Integral(dens(**{Y.name: Yp, A.name: a, L.name: lv}), (Yp, -sp.oo, sp.oo))

    def m(a, lv):
        return (sp.Integral(Y * dens(**{Y.name: Y, A.name: a, L.name: lv}), (Y, -sp.oo, sp.oo))
                / f_al(a, lv))
    return Y, A, L, f_al, m


def point_evaluation_target(outcome, exposure, covariate, levels, level, order=None):
    """``Σ_l m(c, l) ∫ f_{A,L}(a, l) da`` -- the dose-response curve at ``c``."""
    from .dsl import Estimand

    Y, A, L, f_al, m = _parts(outcome, exposure, covariate, order)
    Ap = sp.Symbol(f"{A.name}prime", real=True)
    return Estimand(sum(m(level, lv) * sp.Integral(f_al(Ap, lv), (Ap, -sp.oo, sp.oo))
                        for lv in levels))


def threshold_target(outcome, exposure, covariate, levels, level, order=None):
    """``Σ_l ∫ m(a, l) f_{A,L}(a, l) 1(a ≤ c) da + Σ_l m(c, l) ∫ f_{A,L}(a, l) 1(a > c) da``
    -- the threshold policy ``d(a) = min(a, c)``'s g-formula, as the source writes it."""
    from .dsl import Estimand

    Y, A, L, f_al, m = _parts(outcome, exposure, covariate, order)
    # A is continuous, so the value of Heaviside at a = c is a null set and the
    # default Heaviside(0) = 1/2 does not change either integral; the shape
    # recogniser compares this spelling (no second argument) alpha-equally.
    below = sum(sp.Integral(m(A, lv) * f_al(A, lv) * sp.Heaviside(level - A), (A, -sp.oo, sp.oo))
                for lv in levels)
    above = sum(m(level, lv) * sp.Integral(f_al(A, lv) * sp.Heaviside(A - level),
                                           (A, -sp.oo, sp.oo)) for lv in levels)
    return Estimand(below + above)


# ---------------------------------------------------------------------------
# the witness law and its scores (level 0; any level by translation)
# ---------------------------------------------------------------------------
def _bump(a, h):
    """``b_h(a) = h^{-1/2} K(a/h)`` on ``|a| ≤ h`` (level 0); ``h = 4^{-k}``."""
    r = sp.sqrt(h)
    return (1 - (a / h) ** 2) ** 2 / r


def _law(zero_tail: bool):
    """``W``: ``A ~ 3/4 (1 − a²)`` on ``[−1, 1]``; ``W0``: ``A ~ 3/2 (1 − a²)`` on
    ``[−1, 0]`` (no mass above the level). ``L`` uniform on its levels and
    independent of ``A``; ``Y = (A − c) + L + e``, ``e ~ 3/4 (1 − e²)`` on ``[−1, 1]``."""
    lo, hi, k = ((sp.Integer(-1), sp.Integer(0), sp.Rational(3, 2)) if zero_tail
                 else (sp.Integer(-1), sp.Integer(1), sp.Rational(3, 4)))
    return lo, hi, k


def _reading_one(template, h, zero_tail):
    """``D(s_h)`` and ``‖s_h‖²`` from the law's moments and the recognised
    operands: along ``s_h`` the law of ``(A, L)`` is unchanged and ``m_t = m +
    t σ² b_h``, so ``D = σ² b_h(c)`` (point evaluation, coefficient 1) or
    ``σ² [∫_{a ≤ c} b_h g + κ b_h(c)]`` (threshold)."""
    a = sp.Symbol("a", real=True)
    lo, hi, k = _law(zero_tail)
    g = k * (1 - a ** 2)
    b = _bump(a, h)
    # valid for every h in (0, 1]: the bump's support [-h, h] meets [lo, hi]
    # in [-h, h] (W) or [-h, 0]
    lo_b, hi_b = -h, (sp.Integer(0) if zero_tail else h)
    norm2 = _SIGMA2 * sp.integrate(sp.expand(b ** 2 * g), (a, lo_b, hi_b))
    if template == "point":
        D = _SIGMA2 * b.subs(a, 0)
    else:
        kappa = sp.integrate(g, (a, sp.Integer(0), hi)) if hi > 0 else sp.Integer(0)
        D = _SIGMA2 * (sp.integrate(sp.expand(b * g), (a, lo_b, sp.Integer(0)))
                       + kappa * b.subs(a, 0))
    return sp.simplify(D), sp.simplify(norm2)


class _Mark(sp.Function):
    """A density call held while its own integral is evaluated."""


def _reading_two(lowered, roles, levels, level, h, zero_tail):
    """``Ψ(P_t)`` evaluated EXACTLY from the lowered target at the tilted law
    ``dP_t = (1 + t s_h) dP_W``, returned as a polynomial in ``t``.

    Every density call becomes the explicit density of ``P_t``; every integral
    is computed over the law's support, split at the level, at the bump's ends
    and at every Heaviside breakpoint, with Heaviside resolved on each piece.
    Raises on anything it does not recognise -- the caller withholds.
    """
    from .symbols import JOINT_DENSITY

    t = sp.Symbol("t_witness", real=True)
    y_slot, a_slot, l_slot = roles
    lo, hi, k = _law(zero_tail)
    plv = sp.Rational(1, len(levels))

    def density(y, a, lv):
        res = y - a - lv
        b = sp.Function("BUMP")(a) if not a.is_number else (
            _bump(a, h) if abs(a) <= h else sp.Integer(0))
        return plv * k * (1 - a ** 2) * sp.Rational(3, 4) * (1 - res ** 2) * (1 + t * b * res)

    def args_of(call):
        return call.args[y_slot], call.args[a_slot], call.args[l_slot]

    # Each integration variable's ROLE, read once from the lowered target: the
    # density slot it occupies under its own integral. (Read before anything is
    # evaluated -- an inner integral consumes the density calls that would
    # otherwise show an outer variable's role.)
    role_of: dict = {}
    for integ in lowered.atoms(sp.Integral):
        for lim in integ.limits:
            v = lim[0]
            slots = {i for c in integ.function.atoms(sp.Function)
                     if c.func == JOINT_DENSITY for i, x in enumerate(c.args) if x == v}
            if len(slots) != 1 or role_of.get(v, next(iter(slots))) != next(iter(slots)):
                raise ValueError(f"the integration variable {v} has no single density role")
            role_of[v] = next(iter(slots))

    def walk(e):
        if isinstance(e, sp.Integral):
            body = walk(e.function)
            for v, lo_v, hi_v in e.limits:
                if (lo_v, hi_v) != (-sp.oo, sp.oo):
                    raise ValueError(f"unexpected limits for {v}")
                body = integrate(body, v)
            return body
        if getattr(e, "func", None) == JOINT_DENSITY:
            return _Mark(*e.args)
        if not e.args:
            return e
        return e.func(*[walk(x) for x in e.args])

    def integrate(body, v):
        marks = [mk for mk in body.atoms(_Mark) if v in mk.free_symbols]
        slots = {role_of.get(v)}
        if slots == {y_slot}:
            if len(marks) != 1:
                raise ValueError(f"{v}: expected one density call")
            mk = marks[0]
            yv, av, lv = args_of(mk)
            body = body.xreplace({mk: density(yv, av, lv)})
            return sp.expand(sp.integrate(sp.expand(body), (v, av + lv - 1, av + lv + 1)))
        if slots == {a_slot}:
            body = body.xreplace({mk: density(*args_of(mk)) for mk in marks})
            cuts = {lo, hi}
            for x in (-h, sp.Integer(0), h):
                if lo < x < hi:
                    cuts.add(x)
            for hv in body.atoms(sp.Heaviside):
                arg = hv.args[0]
                if v in arg.free_symbols:
                    poly = sp.Poly(arg, v)
                    if poly.degree() != 1:
                        raise ValueError("a nonlinear Heaviside argument")
                    root = -poly.all_coeffs()[1] / poly.all_coeffs()[0]
                    if lo < root < hi:
                        cuts.add(root)
            cuts = sorted(cuts)
            total = sp.Integer(0)
            bsym = sp.Function("BUMP")(v)
            for p, q in zip(cuts, cuts[1:]):
                mid = (p + q) / 2
                piece = body.replace(
                    sp.Heaviside,
                    lambda arg, *rest: sp.Integer(1) if arg.subs(v, mid) > 0 else sp.Integer(0))
                piece = piece.xreplace({bsym: _bump(v, h) if abs(mid) < h else sp.Integer(0)})
                total += sp.integrate(sp.expand(piece), (v, p, q))
            return sp.expand(total)
        raise ValueError(f"{v} occupies slots {sorted(slots)}; not a recognised role")

    at_level = lowered.xreplace({level: sp.Integer(0)})
    val = walk(at_level)
    if val.atoms(_Mark) or val.atoms(sp.Integral):
        raise ValueError("the lowered target was not fully evaluated")
    val = sp.cancel(sp.together(val))
    poly = sp.Poly(sp.expand(val), t)
    return poly


def _alpha_sha(expr) -> str:
    from .exceptional_law import _alpha_sha as sha

    return sha(expr)


def model_sha256(model) -> str:
    from .dsl_report import DSLModelDeclaration, model_record

    record = model_record(model) if isinstance(model, DSLModelDeclaration) else asdict(model)
    return hashlib.sha256(json.dumps(record, sort_keys=True,
                                     default=str).encode()).hexdigest()


def _withheld(reason, shape, model_rec, **kw):
    return PointEvaluationObstruction(
        kind=KIND, established=False, claims_target_has_no_eif=False,
        statement="WITHHELD", withheld_reason=reason, shape=shape, model=model_rec, **kw)


# ---------------------------------------------------------------------------
# assess
# ---------------------------------------------------------------------------
def assess(estimand, *, model) -> Optional[PointEvaluationObstruction]:
    """The statement the declared model and the recognised target support, or
    ``None`` when the target is not one of the two shapes. Never reads a
    candidate; never raises (a failure withholds, with its reason)."""
    from ._pipeline.compiler import lower
    from .dsl_report import NONPARAMETRIC_JOINT, REGRESSION_VERSION_CONTINUOUS
    from .nonregularity import POINT_EVALUATION, _recognise_shape
    from .symbols import all_rvs, is_continuous

    expr = getattr(estimand, "expr", None)
    if expr is None or model is None:
        return None
    try:
        lowered = lower(expr)
    except Exception:
        return None
    observation = tuple(model.observation)
    declared_levels = {q.name for q in getattr(model, "scalar_parameters", ())}
    levels = tuple(sorted((x for x in lowered.free_symbols
                           if isinstance(x, sp.Symbol) and x.name in declared_levels),
                          key=lambda x: x.name))
    continuous_slots = tuple((i, v.name) for i, v in enumerate(observation) if v.continuous)
    if not levels or not continuous_slots:
        return None
    try:
        found = _recognise_shape(lowered, continuous_slots, levels, len(observation))
    except Exception:
        found = None
    if found is None:
        return None
    template_name, coordinate, level = found
    template = "point" if template_name == POINT_EVALUATION else "threshold"
    shape = {"template": template_name, "coordinate": coordinate, "level_parameter": level.name,
             "target_sha256": _alpha_sha(lowered), "checks": []}
    model_rec = {"model_sha256": model_sha256(model), "tangent": model.tangent_geometry(),
                 "regression_version": model.declared_regression_version(),
                 "supports": [asdict(b) for b in getattr(model, "supports", ())]}

    # the registry must be the declared observation, in order, with its domains
    rvs = list(all_rvs())
    if [(r.name, bool(is_continuous(r))) for r in rvs] != \
            [(v.name, bool(v.continuous)) for v in observation]:
        return _withheld("the declared observation is not the registered one "
                         "(names, order or domains)", shape, model_rec)
    # roles: the exposure is the recognised coordinate; the outcome the other
    # continuous coordinate; the covariate the discrete one, enumerated
    names = [v.name for v in observation]
    others_c = [v.name for v in observation if v.continuous and v.name != coordinate]
    discrete = [v.name for v in observation if not v.continuous]
    if len(observation) != 3 or len(others_c) != 1 or len(discrete) != 1:
        return _withheld("the witness is built for (outcome, continuous exposure, discrete "
                         "covariate)", shape, model_rec)
    roles = (names.index(others_c[0]), names.index(coordinate), names.index(discrete[0]))
    from .symbols import JOINT_DENSITY

    cov_levels = sorted({c.args[roles[2]] for c in lowered.atoms(sp.Function)
                         if c.func == JOINT_DENSITY and c.args[roles[2]].is_number})
    if not cov_levels:
        return _withheld("the covariate's enumerated levels could not be read", shape,
                         model_rec)
    shape["covariate_levels"] = [str(x) for x in cov_levels]
    by_name = {r.name: r for r in rvs}
    builder = point_evaluation_target if template == "point" else threshold_target
    try:
        rebuilt = builder(by_name[others_c[0]], by_name[coordinate], by_name[discrete[0]],
                          cov_levels, level, order=rvs)
        same = _alpha_sha(lower(rebuilt.expr)) == shape["target_sha256"]
    except Exception as exc:
        return _withheld("rebuilding the recognised shape with the library's builder "
                         f"failed: {exc}", shape, model_rec)
    if not same:
        return _withheld("the library's rebuild of the recognised shape does not lower "
                         "alpha-equal to the target", shape, model_rec)
    shape["checks"].append("production rebuild lowers alpha-equal to the target")

    # the declared model's gates
    if model.tangent_geometry() != NONPARAMETRIC_JOINT:
        return _withheld("UNDECIDED: the declared tangent is not the nonparametric joint "
                         "geometry; a restricted model can restore regularity "
                         f"({_DOC} §7, Remark 2)", shape, model_rec)
    if model.declared_regression_version() != REGRESSION_VERSION_CONTINUOUS:
        return _withheld(f"Non-identification only ((S1) of {_DOC} §1): no continuous "
                         "regression version is declared, so the target is not a function "
                         "of the law (non-identification is not "
                         f"nonregularity; {_DOC} §4, Proposition 1)", shape, model_rec)
    bounds = list(getattr(model, "supports", ()))
    zero_tail = False
    for b in bounds:
        if b.coordinate == coordinate and b.upper == level.name:
            zero_tail = True
        else:
            return _withheld(f"UNSUPPORTED support declaration {asdict(b)}: only "
                             f"P({coordinate} <= {level.name}) = 1 is understood", shape,
                             model_rec)
    if zero_tail and template == "threshold":
        rows = []
        for h in _HS:
            D, n2 = _reading_one(template, h, zero_tail=True)
            rows.append({"h": str(h), "D": str(D), "norm2": str(n2)})
        return _withheld(
            "COEFFICIENT_VANISHES: the declared support puts no mass above the level, so "
            "the point evaluation's coefficient kappa = P(A > c) is 0 and the target is "
            f"E[Y] on the model -- regular ({_DOC} §7, Proposition 2)", shape, model_rec,
            controls={"zero_tail_W0": {"in_declared_model": True, "rows": rows,
                                       "note": "D(s_h) -> 0: bounded"}})

    # the witness, by two readings
    witness_law = "W0 (A ~ 3/2 (1 - (a-c)^2) on [c-1, c])" if zero_tail else \
        "W (A ~ 3/4 (1 - (a-c)^2) on [c-1, c+1])"
    rows = []
    try:
        for h in _HS:
            D1, n2 = _reading_one(template, h, zero_tail)
            poly = _reading_two(lowered, roles, cov_levels, level, h, zero_tail)
            if poly.degree() > 1:
                return _withheld(f"Psi(P_t) is not affine in t at h = {h}", shape, model_rec)
            D2 = poly.coeff_monomial(sp.Symbol("t_witness", real=True))
            rows.append({"h": str(h), "D_reading_moments": str(D1),
                         "D_reading_lowered_target": str(D2), "norm2": str(n2),
                         "ratio_times_h": str(sp.simplify(D1 ** 2 * h / n2)),
                         "psi_W": str(poly.coeff_monomial(1))})
            if sp.simplify(D1 - D2) != 0:
                return _withheld(f"the two readings disagree at h = {h}: {D1} vs {D2}",
                                 shape, model_rec, witness={"rows": rows})
    except Exception as exc:
        return _withheld(f"the witness could not be evaluated ({type(exc).__name__}: {exc}); "
                         "a failed evaluation is not nonregularity", shape, model_rec,
                         witness={"rows": rows})
    # the lower bound D^2 / ||s||^2 >= C / h on (0, 1/4], as a polynomial inequality
    hs = sp.Symbol("h", positive=True)
    D_h, n2_h = _reading_one(template, hs, zero_tail)
    C = sp.Rational(21, 64) if template == "point" else sp.Rational(21, 256)
    diff = sp.together(sp.expand(D_h ** 2 * hs) - C * n2_h)
    num, den = sp.fraction(diff)

    def strip(poly):                       # h^k > 0 on (0, 1/4]: drop it
        while not poly.is_zero and poly.eval(0) == 0:
            poly = poly.quo(sp.Poly(hs, hs))
        return poly
    pnum = strip(sp.Poly(sp.expand(num), hs))
    pden = strip(sp.Poly(sp.expand(den), hs))
    positive_on = (not pnum.is_zero
                   and pnum.count_roots(0, sp.Rational(1, 4)) == 0
                   and pden.count_roots(0, sp.Rational(1, 4)) == 0
                   and (pnum.eval(sp.Rational(1, 8)) / pden.eval(sp.Rational(1, 8))) > 0)
    if not positive_on:
        return _withheld("the lower bound D^2/||s||^2 >= C/h could not be verified on "
                         "(0, 1/4]", shape, model_rec, witness={"rows": rows})
    kappa = None
    if template == "threshold":
        lo, hi, k = _law(zero_tail)
        a = sp.Symbol("a", real=True)
        kappa = sp.integrate(k * (1 - a ** 2), (a, 0, hi)) if hi > 0 else sp.Integer(0)
        if not kappa > 0:
            return _withheld("kappa = P(A > c) is 0 at the witness law", shape, model_rec)
    statement = (
        f"At the exhibited law {witness_law} of the declared model, along the bounded "
        f"scores s_h = b_h({coordinate})(Y - m), b_h(a) = h^(-1/2) (1 - ((a-c)/h)^2)^2, the "
        f"target is affine in t with derivative D(s_h) satisfying D^2/||s_h||^2 >= {C}/h "
        f"for every h in (0, 1/4]. No element of L2(P_W) represents the derivative "
        f"(Cauchy-Schwarz), so the target has no gradient, influence function or EIF at "
        f"that law: it is not pathwise differentiable on the declared model.")
    return PointEvaluationObstruction(
        kind=KIND, established=True, claims_target_has_no_eif=True,
        statement=statement, withheld_reason="", shape=shape, model=model_rec,
        hypotheses_at_witness={
            "law": witness_law, "covariate": f"uniform on {[str(x) for x in cov_levels]}",
            "outcome": "Y = (A - c) + L + e, e ~ 3/4 (1 - e^2) on [-1, 1], sigma^2 = 1/5",
            "continuous_joint_density": True, "regression_continuous": True,
            "exposure_density_at_level": "3/2" if zero_tail else "3/4",
            **({"kappa": str(kappa)} if kappa is not None else {}),
        },
        witness={"rows": rows, "lower_bound": f"D^2/||s||^2 >= {C}/h on (0, 1/4]",
                 "closed_forms": {"D": str(D_h), "norm2": str(n2_h)},
                 "evaluated_from": "the law and the lowered target; no candidate"},
        theorem_reference=(f"{_DOC} §6, Theorem {'A' if template == 'point' else 'B'}; the "
                           "exhibited witness above"))
