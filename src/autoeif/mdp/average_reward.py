"""Average-reward (γ = 1) MDP DR-OPE factory.

Returns an :class:`autoeif.dsl.EfficientScoreEstimand` carrying an
:class:`MDPStationaryOperator` (γ = 1) so :func:`autoeif.derive`
dispatches to ``_derive_via_stationary_operator``, which REFUSES the average-reward
regime: the boxed form of Liu-Li-Tang-Zhou 2018, Theorem 3 uses ``h(S)`` where the
exact first variation needs the state-action function ``q(S, A) = r + P h``, so it is
not the efficient influence function. The factory declares the operator and the
model; no influence function is derived from it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import sympy as sp

from ..dsl import RV, EfficientScoreEstimand, Fixed
from ..tangent.operators import MDPStationaryOperator
from .finite_horizon import PI_E_DESCRIPTION


@dataclass(frozen=True)
class AverageRewardModel:
    """Bundle returned by :func:`average_reward_dr_ope_model`."""

    S: RV
    A: RV
    R: RV
    pi_e: sp.Function
    operator: MDPStationaryOperator
    estimand: EfficientScoreEstimand


def average_reward_dr_ope_model(
    *,
    name_S: str = "S",
    name_A: str = "A",
    name_R: str = "R",
    pi_e: Optional[sp.Function] = None,
) -> AverageRewardModel:
    """Assemble the average-reward MDP DR-OPE bundle.

    Targets the ergodic stationary distribution ``d^π`` and the average
    reward ``η = E_{d^π}[r(S, A)]``. The bias function ``h`` solves the
    Poisson equation ``h - T^π h = r - η``.

    The returned bundle declares the operator and the model only:
    :func:`autoeif.derive` REFUSES the average-reward regime (``ValueError``) and
    returns no influence function for ``bundle.estimand`` (see the module
    docstring).
    """
    if pi_e is None:
        # The shared decision-process builders declare the
        # default evaluation policy fixed and known (Kallus and Uehara, JMLR
        # p. 4: "a given (known) target evaluation policy"), as
        # `mdp_dr_ope_model` does. Same SymPy head, so nothing derived changes.
        Fixed("pi_e", arity=2, description=PI_E_DESCRIPTION)
        pi_e = sp.Function("pi_e")

    S = RV(name_S, continuous=True)
    A = RV(name_A, continuous=False)
    R = RV(name_R, continuous=True)

    op = MDPStationaryOperator(
        gamma=sp.Integer(1),
        pi=pi_e,
        state_symbol=S.symbol(),
        action_symbol=A.symbol(),
    )

    eta = sp.Symbol("eta")
    score_expr = sp.Symbol("ordinary_score_placeholder_avg_reward")

    from ..tangent import NonparametricConditionalTangent
    estimand = EfficientScoreEstimand(
        parameter=eta,
        tangent_space=NonparametricConditionalTangent(conditioner=S.symbol()),
        score_expr=score_expr,
        nuisance_stationary_operator=op,
    )

    return AverageRewardModel(
        S=S, A=A, R=R, pi_e=pi_e, operator=op, estimand=estimand,
    )


__all__ = ["AverageRewardModel", "average_reward_dr_ope_model"]
