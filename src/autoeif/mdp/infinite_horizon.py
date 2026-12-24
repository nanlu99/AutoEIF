"""Discounted infinite-horizon (0 ≤ γ < 1) policy value from i.i.d. transitions.

The estimand of Kallus and Uehara, *Efficiently breaking the curse of horizon in
off-policy evaluation with double reinforcement learning*, Operations Research
70(6), 3282-3302 (2022; arXiv:1909.05850v6), p. 5: the normalised discounted value

    ρ(P) = (1 − γ) E_{ν0}[v(s_0)],   q = r̄_P + γ P_P^{π_e} q,   v(s) = Σ_a π_e(a | s) q(s, a),

of a FIXED, KNOWN evaluation policy ``π_e`` from a FIXED, KNOWN initial law
``ν0 = p^{(0)}_{π_e}``, observed through n i.i.d. transitions ``(S, A, R, S_next)``
(the transition-sampling setting, p. 5). :func:`autoeif.derive` differentiates it
through its Bellman fixed point (:mod:`autoeif.fixed_point`): the implicit-function
rule, the adjoint rule with ``ν0`` (Lemma 1, Eq. (11)), the ordinary engine and
sifter on the Bellman operator, and definitional renaming only. The result is
Theorem 3's (p. 16) ``w(S) η(S, A) (R + γ v(S_next) − q(S, A))``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import sympy as sp

from ..dsl import RV, Fixed
from ..fixed_point import GAMMA_ONE_REFUSAL, ONE_MINUS_GAMMA, DiscountedValueEstimand
from .finite_horizon import PI_E_DESCRIPTION

#: How the default initial law is declared (as for π^e):
#: Kallus and Uehara p. 5, "we assume an evaluation policy π_e and the initial
#: distribution p^{(0)}_{π_e}(s_0) we want to evaluate are known".
NU0_DESCRIPTION = ("known initial-state law ν0 = p^(0)_{π_e}(s) of the evaluation "
                   "policy, fixed: it does not move with P (Kallus and Uehara 2022, p. 5)")


@dataclass(frozen=True)
class InfiniteHorizonModel:
    """Bundle returned by :func:`infinite_horizon_dr_ope_model`.

    ``S, A, R, S_next`` are the transition's coordinates (registered in that order,
    the joint density's argument order); ``gamma`` the discount; ``pi_e`` and
    ``nu0`` the heads of the fixed evaluation policy (called ``pi_e(a, s)``) and the
    fixed initial law; ``estimand`` the
    :class:`~autoeif.fixed_point.DiscountedValueEstimand`.
    """

    S: RV
    A: RV
    R: RV
    S_next: RV
    gamma: sp.Expr
    pi_e: sp.Function
    nu0: sp.Function
    estimand: DiscountedValueEstimand


def infinite_horizon_dr_ope_model(
    *,
    gamma,
    name_S: str = "S",
    name_A: str = "A",
    name_R: str = "R",
    name_S_next: str = "S_next",
    pi_e: Optional[sp.Function] = None,
    nu0: Optional[sp.Function] = None,
    state_continuous: bool = True,
    normalisation=ONE_MINUS_GAMMA,
    model: str = "M3",
) -> InfiniteHorizonModel:
    """Assemble the discounted policy value of Kallus and Uehara (2022, p. 5).

    ``gamma`` is an exact rational in ``[0, 1)`` or a SymPy symbol, which this
    builder declares in ``[0, 1)`` (its documented domain). ``γ = 1`` is refused:
    that is the average-reward problem (:func:`autoeif.average_reward_dr_ope_model`),
    a separate scope. ``pi_e`` and ``nu0`` default to declared :class:`~autoeif.dsl.Fixed`
    heads ``pi_e`` (arity two, ``pi_e(a, s)``) and ``nu0`` (arity one); a caller
    passing its own must declare them ``Fixed`` too, or the derivation refuses.
    ``model`` is Kallus and Uehara's model the value is posed in: ``"M3"`` (Definition
    3, the default: the transition law with ``s' ⟂ r | (s, a)``) or ``"M3b"`` (the
    data's state law and behaviour policy also known); it does not change the derived
    influence function, which lies in both models' tangent spaces.
    """
    g = sp.sympify(gamma)
    if g.is_Number:
        if g == 1:
            raise ValueError("infinite_horizon_dr_ope_model: " + GAMMA_ONE_REFUSAL)
        if not g.is_Rational or not (0 <= g < 1):
            raise ValueError(
                f"infinite_horizon_dr_ope_model: γ = {g} must be an exact rational in "
                f"[0, 1) (Kallus and Uehara p. 5)")
    elif not isinstance(g, sp.Symbol):
        raise ValueError(f"infinite_horizon_dr_ope_model: γ = {g} must be a rational in "
                         f"[0, 1) or a symbol")
    if pi_e is None:
        # The shared decision-process builders declare the evaluation policy
        # fixed and known.
        Fixed("pi_e", arity=2, description=PI_E_DESCRIPTION)
        pi_e = sp.Function("pi_e")
    if nu0 is None:
        Fixed("nu0", arity=1, description=NU0_DESCRIPTION)
        nu0 = sp.Function("nu0")

    # Registered in the transition's order: the joint density f(s, a, r, s').
    S = RV(name_S, continuous=state_continuous)
    A = RV(name_A, continuous=False)
    R = RV(name_R, continuous=True)
    S_next = RV(name_S_next, continuous=state_continuous)

    estimand = DiscountedValueEstimand(
        state=S, action=A, next_state=S_next, reward=R.symbol(),
        policy=pi_e, initial_law=nu0, gamma=g,
        gamma_declared_in_unit_interval=isinstance(g, sp.Symbol),
        normalisation=normalisation, model=model,
    )
    return InfiniteHorizonModel(S=S, A=A, R=R, S_next=S_next, gamma=g, pi_e=pi_e,
                                nu0=nu0, estimand=estimand)


__all__ = ["InfiniteHorizonModel", "infinite_horizon_dr_ope_model", "NU0_DESCRIPTION"]
