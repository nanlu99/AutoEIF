"""Sequential (longitudinal) intervention estimands: the class and its constructor.

The class
---------
Observations arrive in stages ``t = 1, ..., T``. At stage ``t`` the covariates
``L_t`` are seen, then the action ``A_t`` is taken; the history is
``H_t = (L_1, A_1, ..., A_{t-1}, L_t)`` and ``Y`` is the terminal outcome. An
*intervention* is a family of maps ``d_t(a_t, h_t)`` from the natural value of
the action and the history to an action -- a modified treatment policy in the
sense of Diaz, Williams, Hoffman and Schenck (2023), which contains the static
(``d_t = const``) and dynamic (``d_t`` ignores ``a_t``) regimes as the cases in
which the map does not look at the natural value.

The target is the mean outcome under the intervention, identified by the
sequential regression::

    m_{T+1} = Y
    m_t(a_t, h_t) = E_P[ m_{t+1}(d_{t+1}(A_{t+1}, H_{t+1}), H_{t+1}) | A_t = a_t, H_t = h_t ]
    theta(P)      = E_P[ m_1(d_1(A_1, H_1), H_1) ]

That recursion IS the class. Nothing about it depends on ``T`` or on the names
of the coordinates, and the constructor
below takes the recursion literally: every ``m_t`` is a
:class:`~autoeif.dsl.Nuisance` parameterised by its action argument, the next
stage's regression is called *inside* the conditional expectation at the
intervened action, and the whole thing is handed to the ordinary
:func:`autoeif.derive`. The compiler's capture-avoiding substitution
(:mod:`autoeif._pipeline.compiler`) and the implicit-parameter machinery
(:class:`autoeif.dsl.ImplicitEstimand`) are what make the recursion
expressible without unrolling it by hand.

What the class is NOT
---------------------
* A Markov decision process with a stationary transition kernel and a policy
  over states: that model has a smaller tangent space and a different
  influence function, and it has its own constructor
  (:func:`autoeif.mdp.mdp_dr_ope_model`). Declaring ``markov=True`` here is
  refused with a pointer there rather than silently answering a different
  question.
* An intervention that looks into the future. ``d_t`` may depend on ``a_t``
  and on ``H_t`` only; a map that mentions a later covariate, a later action
  or the outcome is not a regime, and the constructor refuses it.

Stochastic regimes
------------------
A :class:`Stage` may carry a ``kernel`` instead of a map: ``q_t(a | h_t)``, the
probability the intervention assigns to each level. The kernel receives the
stage's own treatment mechanism ``g_t`` (a parameterised nuisance,
``g_t(a) = P(A_t = a | H_t)``), so a regime that is a functional of the observed
mechanism -- the incremental propensity score intervention
``delta g_t(1) / (delta g_t(1) + 1 - g_t(1))`` -- is written as such and the
derivative is taken through ``g_t``. That is the term a deriver that treated
the intervention as fixed would drop, and it is why the mechanism is declared
here rather than left implicit.

Discrete actions
----------------
The intervened regression ``m_{t+1}(d_{t+1}(A_{t+1}, H_{t+1}), ·)`` is written
as a sum over the declared support of the action::

    sum_{a in S} m_{t+1}(a, ·) * 1{ d_{t+1}(A_{t+1}, H_{t+1}) = a }

so that the density is never evaluated at an expression of the coordinates.
This is Theorem 2, case (i) of Diaz, Williams, Hoffman and Schenck (2023),
``g^d_t(a | h) = sum_s 1{d(s, h) = a} g_t(s | h)``, and it is why every action
declares its support. The
indicator ``1{expr = a}`` for a ``{0, 1}``-valued ``expr`` is ``expr`` or
``1 - expr``; for a larger finite support it is a ``Piecewise``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

import sympy as sp

from .dsl import RV, E, Estimand, Nuisance, Prob

__all__ = [
    "Stage",
    "SequentialModel",
    "SequentialOrderError",
    "sequential_intervention_model",
]


class SequentialOrderError(ValueError):
    """The specification is not a sequential intervention.

    Raised when an intervention map depends on a coordinate that is not yet
    observed at its stage, or when the specification names a different class
    (a Markov decision process) that has its own constructor.
    """


@dataclass(frozen=True)
class Stage:
    """One stage of a longitudinal design.

    ``intervention`` receives the natural value of the action as a SymPy
    expression and the history as a mapping ``{name: symbol}`` of every
    coordinate observed before the action is taken, and returns the
    intervened action as an expression valued in ``support``.
    """

    covariates: Tuple[RV, ...]
    action: RV
    #: A deterministic regime: ``d_t(a_t, h_t)``, an expression valued in
    #: ``support``. Exactly one of ``intervention`` and ``kernel`` is given.
    intervention: Optional[Callable[[sp.Expr, Mapping[str, sp.Symbol]], sp.Expr]] = None
    #: A stochastic regime: ``kernel(level, h_t, mechanism)`` returns
    #: ``q_t(level | h_t)``, the probability the intervention assigns to
    #: ``level``. ``mechanism`` is the stage's own treatment mechanism
    #: ``g_t`` as a parameterised nuisance, so a regime that is a functional
    #: of the observed mechanism -- the incremental propensity score
    #: intervention ``delta g / (delta g + 1 - g)`` -- is stated as such and
    #: differentiated through ``g_t``. The kernel must not look at the natural
    #: value: a stochastic regime draws the action afresh.
    kernel: Optional[Callable[[object, Mapping[str, sp.Symbol], Nuisance], sp.Expr]] = None
    support: Tuple = (0, 1)

    def __post_init__(self):
        if (self.intervention is None) == (self.kernel is None):
            raise ValueError("a Stage takes exactly one of intervention= (a "
                             "deterministic map) or kernel= (a stochastic regime)")


@dataclass(frozen=True)
class SequentialModel:
    """What :func:`sequential_intervention_model` builds."""

    stages: Tuple[Stage, ...]
    outcome: RV
    estimand: Estimand
    #: ``m_1 .. m_T`` as parameterised nuisances (parameter = the action level).
    regressions: Dict[str, Nuisance] = field(default_factory=dict)
    #: ``g_1 .. g_T``, the treatment mechanisms, declared for naming.
    mechanisms: Dict[str, Nuisance] = field(default_factory=dict)
    #: The intervened-action indicators ``1{d_t(A_t, H_t) = a}`` per stage.
    indicators: Dict[str, Dict[object, sp.Expr]] = field(default_factory=dict)

    @property
    def horizon(self) -> int:
        return len(self.stages)

    @property
    def nuisances(self) -> list:
        return list(self.regressions.values()) + list(self.mechanisms.values())


def _indicator(expr: sp.Expr, level, support: Tuple) -> sp.Expr:
    """``1{expr = level}`` for ``expr`` valued in ``support``."""
    if expr.is_number:
        return sp.S.One if sp.simplify(expr - level) == 0 else sp.S.Zero
    if tuple(support) == (0, 1):
        return expr if level == 1 else 1 - expr
    return sp.Piecewise((1, sp.Eq(expr, level)), (0, True))


def sequential_intervention_model(
    *,
    stages: Sequence[Stage],
    outcome: RV,
    name: str = "m",
    mechanism_name: str = "g",
    markov: bool = False,
) -> SequentialModel:
    """Build the sequential-regression estimand for a longitudinal intervention.

    Parameters
    ----------
    stages
        The stages in temporal order. Coordinates must have been declared as
        ``RV`` objects in temporal order as well, so that the joint density's
        argument order is the observation order.
    outcome
        The terminal outcome ``Y``.
    name, mechanism_name
        Prefixes for the per-stage regression and mechanism nuisances.
    markov
        Must be ``False``. A stationary Markov model is a different class with
        its own constructor; see the module docstring.
    """
    if markov:
        raise SequentialOrderError(
            "a Markov decision process with a stationary kernel and a policy "
            "over states is a different model with a smaller tangent space; "
            "use autoeif.mdp.mdp_dr_ope_model, not the sequential-intervention "
            "constructor")
    stages = tuple(stages)
    if not stages:
        raise ValueError("a sequential intervention needs at least one stage")

    # The history available at each stage, as symbols, and the set of every
    # coordinate observed AFTER the action of that stage. The second is what
    # an intervention may not mention.
    histories: list = []
    seen: Dict[str, sp.Symbol] = {}
    for t, stage in enumerate(stages, start=1):
        for L in stage.covariates:
            seen[L.name] = L.symbol()
        histories.append(dict(seen))
        seen[stage.action.name] = stage.action.symbol()
    later_than: list = []
    all_coords = dict(seen)
    all_coords[outcome.name] = outcome.symbol()
    for t, stage in enumerate(stages, start=1):
        visible = set(histories[t - 1].values()) | {stage.action.symbol()}
        later_than.append({s for s in all_coords.values() if s not in visible})

    # The treatment mechanisms, one per stage, as parameterised nuisances.
    # Declared first because a stochastic regime may be a functional of them.
    mechanisms: Dict[str, Nuisance] = {}
    for t, stage in enumerate(stages, start=1):
        g_param = sp.Symbol(f"{stage.action.name}_g", real=True)
        mechanisms[f"{mechanism_name}_{t}"] = Nuisance(
            f"{mechanism_name}_{t}",
            Prob(sp.Eq(stage.action.symbol(), g_param), given=tuple(histories[t - 1].values())),
            params=(g_param,))

    # The weight the intervention puts on each level of the action, per stage:
    # an indicator ``1{d_t(A_t, H_t) = a}`` for a deterministic regime, the
    # kernel ``q_t(a | H_t)`` for a stochastic one. Both are checked for
    # ordering: nothing observed after A_t may enter.
    indicators: Dict[str, Dict[object, sp.Expr]] = {}
    for t, stage in enumerate(stages, start=1):
        a_nat = stage.action.symbol()
        if stage.intervention is not None:
            d_expr = sp.sympify(stage.intervention(a_nat, histories[t - 1]))
            weights = {level: _indicator(d_expr, level, stage.support) for level in stage.support}
            to_check = [d_expr]
        else:
            kernel = stage.kernel
            assert kernel is not None
            g_t = mechanisms[f"{mechanism_name}_{t}"]
            weights = {level: sp.sympify(kernel(level, histories[t - 1], g_t))
                       for level in stage.support}
            to_check = list(weights.values())
            if any(w.has(a_nat) for w in to_check):
                raise SequentialOrderError(
                    f"the kernel at stage {t} mentions the natural value "
                    f"{stage.action.name}; a stochastic regime draws the action "
                    f"afresh and may depend on the history and the mechanism only")
        illegal = set().union(*(w.free_symbols for w in to_check)) & later_than[t - 1]
        if illegal:
            raise SequentialOrderError(
                f"the intervention at stage {t} depends on "
                f"{sorted(str(s) for s in illegal)}, which is not observed when "
                f"A_{t} = {stage.action.name} is taken; a regime may look at the "
                f"natural value and the history only")
        indicators[stage.action.name] = weights

    # The recursion, from the terminal stage back to the first.
    regressions: Dict[str, Nuisance] = {}
    T = len(stages)
    for t in range(T, 0, -1):
        stage = stages[t - 1]
        a_param = sp.Symbol(f"{stage.action.name}_level", real=True)
        if t == T:
            body = outcome.symbol()
        else:
            nxt = stages[t]
            m_next = regressions[f"{name}_{t + 1}"]
            body = sp.Add(*[
                m_next(level) * indicators[nxt.action.name][level]
                for level in nxt.support
            ])
        conds = (sp.Eq(stage.action.symbol(), a_param),) + tuple(histories[t - 1].values())
        regressions[f"{name}_{t}"] = Nuisance(
            f"{name}_{t}", E(body, given=conds), params=(a_param,))

    first = stages[0]
    m_1 = regressions[f"{name}_1"]
    target = sp.Add(*[
        m_1(level) * indicators[first.action.name][level] for level in first.support
    ])
    estimand = Estimand(E(target))
    return SequentialModel(
        stages=stages, outcome=outcome, estimand=estimand,
        regressions=regressions, mechanisms=mechanisms, indicators=indicators,
    )
