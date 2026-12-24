"""MDP model dataclasses: ``MDPModel``, the finite-horizon bundle, and the estimand
subclasses that carry its coordinate record and declared model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Tuple

import sympy as sp

from ..dsl import RV, Estimand

if TYPE_CHECKING:
    from ._coordinates import TrajectoryCoordinates


@dataclass(frozen=True)
class TrajectoryEstimand(Estimand):
    """An :class:`~autoeif.dsl.Estimand` that carries the trajectory's coordinate
    record, so the positional contract is checked again when the
    derivation RUNS, not only when the model is built: a registry reset and laid out
    otherwise between the two (``reset_registry()``, the coordinates registered state
    first) would otherwise give a corrupted derivative without a trace.
    :func:`autoeif.derive` calls :meth:`check_coordinates` first. The record does not
    take part in equality or hashing: the functional is ``expr``.
    """

    coordinates: Optional["TrajectoryCoordinates"] = field(default=None, compare=False)

    def check_coordinates(self) -> None:
        if self.coordinates is None:
            return
        from ..symbols import all_rvs

        self.coordinates.check_registry([r.name for r in all_rvs()])


@dataclass(frozen=True)
class ModelDeclaringEstimand(TrajectoryEstimand):
    """An :class:`~autoeif.dsl.Estimand` whose builder declares the statistical model
    its identity bundle reads the trajectory in.

    ``statistical_model`` is Kallus and Uehara's label (JMLR p. 4): ``"M1"``, the
    non-Markov model in which every factor of the trajectory law is free
    (``mdp_dr_ope_model(history="full")``), or ``"M2"``, the Markov model
    (``mdp_dr_ope_model(history="markov")`` from two stages on). The functional is
    ``expr``, exactly as an ordinary ``Estimand``; the declaration is what lets a
    consumer -- the semantic lift to the typed kind ``trajectory_policy_value`` with
    model ``nmdp`` or ``mdp`` -- tell the non-Markov model (``nmdp``) from the Markov
    one (``mdp``), whose estimand is the same expression.

    ``trajectory`` is the stage record the model's factorisation is generated
    from. For ``"M2"`` the efficient influence function is the PROJECTION of the
    derived one onto the tangent space the factorisation compiler derives from M2's
    factorisation; :func:`autoeif.derive` applies it through
    :meth:`project_onto_model`, once, after the identity loop. ``"M1"``'s tangent
    space is all of ``L²₀(P)``: nothing to project.
    """

    statistical_model: str = ""
    trajectory: Optional["TrajectoryCoordinates"] = field(default=None, compare=False)

    def project_onto_model(self, result):
        """``Π_T`` of the derivation's result for the declared model (in place)."""
        if self.statistical_model != "M2" or self.trajectory is None:
            return result
        from ._projection import apply_markov_projection

        return apply_markov_projection(result, self.trajectory,
                                       self.trajectory.compile_tangent("M2"))


@dataclass(frozen=True)
class MDPModel:
    """Finite-horizon MDP off-policy evaluation bundle.

    Returned by :func:`mdp_dr_ope_model`. Bundles:

    * ``S_list`` / ``A_list`` — state and action :class:`RV`\\ s.
    * ``R`` — terminal reward :class:`RV`.
    * ``pi_e`` — evaluation policy as a free SymPy ``Function`` symbol;
      it does not depend on ``P`` and survives Gâteaux differentiation
      as a constant.
    * ``estimand`` — importance-weighted :class:`Estimand`
      ``Ψ = E_P[(∏_{t<H} ρ_t) R]`` over the ``H`` stages.
    * ``nuisances`` — named handles, keyed as the rules print them:
      ``pi_b_t``, ``rho_t``, the regressions ``Q_t`` (``Q`` at one stage), the
      values ``V_t`` (the root named ``U``; also ``EV_t`` at one stage) and, in
      the Markov model from two stages on, the projection's ``mu_t`` for
      ``t ≥ 1``.
    * ``marginal_ratios`` — one entry ``pi_b_t`` per stage: the literal SymPy
      ``Integral``-fraction expression for ``π^b_t``, for inspection only.
    * ``coordinates`` — the explicit stage record: each stage's state and
      action, the reward, and the joint density's argument order. The
      stage-generic rules read the stage structure from it, never from names.
    * ``history`` — which statistical model the identity bundle names its objects
      in. ``"full"``: Kallus and Uehara's non-Markov model M1 -- every
      trajectory factor free, every regression and value reads the whole history.
      ``"markov"`` (the default): Kallus and Uehara's Markov model M2
      -- the same stage-generic refold, then M2's almost-sure identities (the
      Markov readings of the ratios, regressions and values), then the projection
      onto M2's tangent space (on the estimand). At one stage the two coincide. The
      functional is the same either way.
    """

    S_list: Tuple[RV, ...]
    A_list: Tuple[RV, ...]
    R: RV
    pi_e: sp.Function
    estimand: Estimand
    nuisances: dict
    marginal_ratios: dict
    horizon: int = 2
    coordinates: Optional["TrajectoryCoordinates"] = None
    history: str = "markov"

    @property
    def statistical_model(self) -> str:
        """The model the identity bundle's names are read in (Kallus and Uehara 2020,
        p. 4): ``"M1"`` (non-Markov, every factor free) or ``"M2"`` (Markov)."""
        return "M1" if self.history == "full" else "M2"

    def trajectory_coordinates(self) -> "TrajectoryCoordinates":
        """The stage record; built from ``S_list``/``A_list``/``R`` (trajectory
        order) for a model constructed without one."""
        if self.coordinates is not None:
            return self.coordinates
        from ._coordinates import TrajectoryCoordinates

        return TrajectoryCoordinates.from_lists(self.S_list, self.A_list, self.R)

    def identities(self) -> list:
        """Convenience: full identity bundle for refolding the raw EIF.

        One stage or ``history="full"``: the stage-generic full-history rules
        (:mod:`._identities.stagewise`). The Markov model (the
        default) from two stages on: the same rules followed by M2's almost-sure
        identities; the model's efficient
        influence function is then the tangent-space projection the estimand applies in
        :func:`autoeif.derive`. A registry that does not lay the joint density out in
        trajectory order is refused with a
        :class:`~autoeif.mdp._coordinates.CoordinateContractError` naming both orders.
        """
        from ._identities import (
            mdp_dr_ope_identities,
            mdp_dr_ope_textbook_form,
        )
        return [
            *mdp_dr_ope_identities(model=self),
            *mdp_dr_ope_textbook_form(model=self),
        ]


__all__ = ["MDPModel", "TrajectoryEstimand", "ModelDeclaringEstimand"]
