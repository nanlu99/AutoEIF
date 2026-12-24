"""Typed builders for the Cox survival targets.

The Cox partial-likelihood score root on the hazard-ratio scale ``w = e^β``
(the DEFAULT scale: the reported target is ``w``; the ``"log"`` scale reports
``β = log w`` instead, by the delta method, :func:`log_scale_candidate`):

    w(P) solves  Ψ(w) := E_P[ Δ (X − S1(T; w) / S0(T; w)) ] = 0,
    S_k(t; w) := E_P[ X^k w^X 1{T ≥ t} ]   (the CLOSED risk set),

written exactly as a specification module writes it -- parameterised nuisances
``S0``/``S1`` called at the observation's own time, through
``ImplicitEstimand`` -- so the DSL lift can compare lowerings. The candidate is
reported on the ``w`` scale (``φ_w = w · φ_β`` under ``β = log w``), unless the
``"log"`` scale is asked for.

The derivation returns two atoms the canonical IR cannot carry: the risk-set
compensator, an average over the data with the observation's ``T*``, ``X*``
held inside, and ``S2`` at the integrated ``T`` in its ``Held`` form. Both are
named here by their DEFINITIONS (:func:`cox_closure_definitions`) through the
generic ``held_family`` closure rule -- an equality by definition, never a
pattern on printed text -- after which the candidate is

    (−Δ X S0(T) + Δ S1(T) − κ(T, X) S0(T)) / (J · S0(T)),
    κ(t, x) = E[Δ w^x 1{T ≤ t} (S1(T)/S0(T)² − x/S0(T))],
    J = E[−Δ S2(T)/(w S0(T)) + Δ S1(T)²/(w S0(T)²)]  (the Jacobian ∂_w Ψ),

with ``w^X`` only inside nuisance definitions.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple

import sympy as sp

if TYPE_CHECKING:
    from .dsl import ImplicitEstimand

__all__ = ["cox_score_root_target", "cox_closure_definitions", "close_cox_score_root",
           "log_scale_candidate",
           "COX_NUISANCES", "cox_score_operator_target", "cox_score_operator_observation",
           "cox_score_operator_provenance", "COX_OPERATOR_NUISANCES", "COX_OPERATOR_MEASURE"]

#: The candidate's nuisance names: the two registered risk-set families and the
#: two the closure names.
COX_NUISANCES = ("S0", "S1", "S2", "kappa")


def _sym(v):
    return v.symbol() if hasattr(v, "symbol") else v


def cox_score_root_target(time, event, covariate, w) -> Tuple["ImplicitEstimand", Tuple]:
    """``(ImplicitEstimand, (S0, S1))``: the Cox score-root estimand.

    ``time``/``event``/``covariate`` are registered RVs (or their registry
    symbols); ``w`` the positive parameter symbol. Registers ``S0`` and ``S1``.
    """
    from .dsl import E, ImplicitEstimand, Nuisance

    T_, d, x = _sym(time), _sym(event), _sym(covariate)
    t = sp.Symbol("t", real=True)
    at_risk = sp.Heaviside(T_ - t, 1)          # 1{T >= t}
    S0 = Nuisance("S0", E(w ** x * at_risk), params=(t,))
    S1 = Nuisance("S1", E(x * w ** x * at_risk), params=(t,))
    score = d * (x - S1(T_) / S0(T_))
    return ImplicitEstimand(parameter=w, equation=E(score)), (S0, S1)


def cox_closure_definitions(time, event, covariate, w) -> List:
    """``S2(t) := E[X² w^X 1{T ≥ t}]`` and ``κ(t, x) := E[Δ w^x 1{T ≤ t}(S1(T)/S0(T)²
    − x/S0(T))]`` -- the two objects the derivation prints in held form."""
    from .conditional_closure import NuisanceDefinition

    T_, d, X = _sym(time), _sym(event), _sym(covariate)
    t, xl = sp.Symbol("t_lvl", real=True), sp.Symbol("x_lvl", real=True)
    S0f, S1f = sp.Function("S0"), sp.Function("S1")
    return [
        NuisanceDefinition(name="S2", target=X ** 2 * w ** X * sp.Heaviside(T_ - t, 1),
                           free=(), fixed=(), params=(t,)),
        NuisanceDefinition(name="kappa",
                           target=d * w ** xl * sp.Heaviside(t - T_, 1)
                           * (S1f(T_) / S0f(T_) ** 2 - xl / S0f(T_)),
                           free=(), fixed=(), params=(t, xl)),
    ]


def close_cox_score_root(raw: sp.Expr, time, event, covariate, w, nuisances) -> sp.Expr:
    """``raw`` with the compensator and ``S2`` named; anything else left unnamed is a
    refusal (``ValueError``), never a partially closed candidate. The Jacobian's
    own average ``J`` -- an expectation of named atoms -- is the one atom allowed
    to remain."""
    from .conditional_closure import close_conditional_means
    from .symbols import Expectation

    res = close_conditional_means(raw, nuisances=nuisances,
                                  definitions=cox_closure_definitions(time, event,
                                                                      covariate, w))
    names = set(COX_NUISANCES)
    stray = []
    for atom in (a for a in sp.preorder_traversal(res.expr) if isinstance(a, Expectation)):
        inner = [b for b in sp.preorder_traversal(atom.args[0])
                 if isinstance(b, Expectation) or type(b).__name__ == "Held"]
        held = [s for s in atom.args[0].free_symbols if s.name.endswith("_star")]
        heads = {type(f).__name__ for f in atom.args[0].atoms(sp.Function)}
        if len(atom.args) != 1 or inner or held or not heads <= names | {"Heaviside"}:
            stray.append(str(atom))
    if stray:
        raise ValueError(f"the Cox closure left atoms unnamed: {stray[:2]}")
    if "held_family" not in res.rules:
        raise ValueError("the risk-set compensator was not named by its definition")
    return res.expr


def log_scale_candidate(raw: sp.Expr, w) -> sp.Expr:
    """The influence function of ``β = log w`` from that of ``w``: the delta method.

    ``β(P) = log w(P)`` is a smooth bijective image of ``w(P)``, so ``dβ = dw / w`` and
    ``φ_β = φ_w / w`` (at ``w = w(P)``, a constant of the law). ``raw`` is the CLOSED
    ``w``-scale candidate (:func:`close_cox_score_root`): ``N / (J · S0(T))`` with the one
    remaining average ``J = E[−Δ S2(T)/(w S0(T)) + Δ S1(T)²/(w S0(T)²)]`` (the Jacobian
    ``∂_w Ψ``) and ``N`` free of ``w``. Dividing by ``w`` and pulling the constant ``w``
    into that expectation (linearity of ``E``) makes the Jacobian ``w J = E[−Δ S2(T)/S0(T)
    + Δ S1(T)²/S0(T)²] = −I_β``, the information, and ``w`` disappears:

        φ_β = N / (−I_β · S0(T)) = (U + κ(T, X)) / I_β,
        where U = Δ (X − S1(T)/S0(T)) and N / S0(T) = −(U + κ(T, X)).

    Every other quantity (``S0``, ``S1``, ``S2``, ``κ``) is a nuisance defined at the
    root ``w`` and is unchanged. Anything that does not have this shape -- an average
    that still mentions ``w`` after absorbing it, or ``w`` anywhere else -- is a refusal
    (``ValueError``), never a partially transformed candidate.
    """
    from .symbols import Expectation

    scaled = raw / w
    swaps = {}
    for atom in (a for a in sp.preorder_traversal(raw) if isinstance(a, Expectation)):
        if w not in atom.args[0].free_symbols:
            continue
        inner = sp.expand(w * atom.args[0])
        if w in inner.free_symbols:
            raise ValueError(f"the average {atom} is not homogeneous of degree -1 in {w}; "
                             f"the delta method cannot absorb {w}")
        swaps[atom] = atom.func(inner, *atom.args[1:]) / w
    if not swaps:
        raise ValueError(f"the w-scale candidate has no average carrying {w}; expected "
                         f"the Jacobian")
    out = scaled.xreplace(swaps)
    if w in out.free_symbols:
        raise ValueError(f"the delta method left {w} in the candidate: {out}")
    return out


# ---------------------------------------------------------------------------
# The Cox coefficient θ through the score operator
# ---------------------------------------------------------------------------
#: The candidate's nuisance names: the closed risk-set moments, registered by
#: their DEFINITIONS (:func:`cox_score_operator_target`).
COX_OPERATOR_NUISANCES = ("L0", "L1", "L2")

#: The registered measure the candidate integrates against: the baseline hazard
#: ``Λ``, whose increment the score operator writes ``dLambda(t)``.
COX_OPERATOR_MEASURE = "Lambda"


def cox_score_operator_target(time: str, event: str, covariate: str, theta: str):
    """``(CoxModel, (L0, L1, L2))``: the Cox score-operator estimand.

    :func:`autoeif.tangent.operators.cox.cox_ph_model` with the role names (it
    registers the three RVs: a continuous time, a discrete event, a continuous
    covariate) and the parameter ``θ``; it returns the ``EfficientScoreEstimand``
    whose ``nuisance_score_operator`` is the :class:`CoxScoreOperator`. The risk-set
    moments the operator writes as bare functions ``L_k(s, θ)`` are then REGISTERED
    by their definitions, the closed risk set

        ``L_k(s, θ) := E[1{time ≥ s} covariate^k e^{θ covariate}]``,

    as two-parameter nuisance families (the operator's own call arity), so the
    derivation's atoms denote what the certificate's ``Registered.L*_def`` say they
    denote.
    """
    import sympy as _sp

    from .dsl import E, Nuisance
    from .tangent.operators.cox import cox_ph_model

    th = _sp.Symbol(theta, real=True)
    cm = cox_ph_model(name_T=time, name_Delta=event, name_Z=covariate, theta=th)
    Y, Z = cm.Y.symbol(), cm.Z.symbol()
    s_lvl, th_lvl = _sp.Symbol("s_lvl", real=True), _sp.Symbol("theta_lvl", real=True)
    at_risk = _sp.Heaviside(Y - s_lvl, 1)             # 1{time >= s}: the CLOSED risk set
    registered = tuple(
        Nuisance(name, E(at_risk * Z ** k * _sp.exp(th_lvl * Z)), params=(s_lvl, th_lvl))
        for k, name in enumerate(COX_OPERATOR_NUISANCES))
    return cm, registered


def cox_score_operator_observation(raw, cm):
    """``raw`` with the RV symbols ``(Y, Δ, Z)`` replaced by the observation's.

    The score operator writes the efficient score in the RV symbols themselves
    (``CoxScoreOperator._Y`` etc.): it composes operator equations and integrates
    nothing over the observation, so every ``Y``, ``Δ``, ``Z`` in its output --
    the upper limit of the risk-window integral included -- is the coordinate of
    the observation the influence function is evaluated at. That is the starred
    symbol in the canonical IR's convention; leaving them bare would read them as
    leftover integration variables, which the IR refuses.
    """
    from .symbols import get_star

    rvs = (cm.Y.symbol(), cm.Delta.symbol(), cm.Z.symbol())
    return raw.xreplace({v: get_star(v) for v in rvs})


def cox_score_operator_provenance(raw):
    """What the score-operator derivation's output depends on.

    The ordinary dependency record analyses the LOWERED estimand; this route has
    none -- it differentiates nothing, it composes the four declared operator
    equations -- so the record is read off the derivation's returned expression
    instead, by the same analysis (:func:`autoeif.provenance.analyse`). The
    registered risk-set moments are law-dependent there by their registered
    definitions. One head is classified here and nowhere else: ``dLambda``, the
    increment of the cumulative baseline hazard ``Λ``. It is the Cox model's
    infinite-dimensional NUISANCE PARAMETER -- its scores ``B a`` are part of the
    model's tangent space -- so it varies with ``P`` by the model's definition; it
    has no closed-form definition as an expectation to register. Any OTHER head the
    analysis cannot place stays ``unknown`` and is reported as such.
    """
    from .provenance import LAW_SOURCE, Provenance, ProvenanceReport, analyse

    base = analyse(raw)
    increment = f"d{COX_OPERATOR_MEASURE}"
    sources = {src for src in base.root.sources
               if not (src.kind == "unknown" and src.name == increment)}
    if any(name == increment for name, _ in base.by_head):
        sources.add(LAW_SOURCE)
    by_head = tuple(sorted((name, "law" if name == increment else kind)
                           for name, kind in base.by_head))
    return ProvenanceReport(root=Provenance(frozenset(sources)), by_head=by_head)
