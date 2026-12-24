"""Finite-horizon MDP off-policy evaluation — public surface.

The infinite-horizon discounted and average-reward builders live in
:mod:`.infinite_horizon` and :mod:`.average_reward` and are exported at the top
level as :func:`autoeif.infinite_horizon_dr_ope_model` and
:func:`autoeif.average_reward_dr_ope_model`.

Users construct an :class:`MDPModel` by
calling :func:`mdp_dr_ope_model`, then pass ``model.estimand`` to
:func:`autoeif.derive` together with the model's identity bundle
(``model.identities()``) to obtain the efficient influence function of the model the
builder declares (Kallus and Uehara, JMLR 2020):

* ``history="full"`` -- their non-Markov model M1, Theorem 1:
  ``U(S_0) + Σ_t λ_t (V_{t+1} − Q_t) − Ψ`` (``V_H := R``), cumulative ratios
  ``λ_t = ρ_0⋯ρ_t`` and full-history regressions and values;
* ``history="markov"`` (the default) -- their Markov model M2, Theorem 3, from two stages
  on: the projection of Theorem 1's function onto M2's tangent space, with ``ρ_0`` at
  stage 0 and the marginal ratios ``μ_t = E[λ_t | S_t, A_t]`` after it, and the Markov
  readings ``Q_t(S_t, A_t)``, ``V_t(S_t)``.

The estimand is built in importance-weighted form ``Ψ(P) = E_P[R Π_t ρ_t]`` with
behaviour-policy ratios ``π^b_t`` written as quotients of joint marginals, so the Gâteaux
engine differentiates them via the standard quotient/product rules.
:func:`compact_dr_ope_eif` prints the same form from the coordinate record (display and
bookkeeping; the certified object is the derivation's output).
"""
from ._notation import (
    compact_dr_ope_eif,
    compact_dr_ope_eif_symbolic,
    cumulative_is_weight,
    stage_weight,
    td_residual,
)
from ._types import MDPModel
from .finite_horizon import mdp_dr_ope_model

__all__ = [
    "MDPModel",
    "mdp_dr_ope_model",
    "compact_dr_ope_eif",
    "compact_dr_ope_eif_symbolic",
    "cumulative_is_weight",
    "stage_weight",
    "td_residual",
]
