"""Concrete :class:`autoeif.tangent.score_operator.ScoreOperator` subclasses.

Shipped: :class:`CoxScoreOperator` for the Cox proportional-hazards model.
The package also exports :class:`MDPStationaryOperator`, a
``StationaryDistributionOperator`` for the MDP visitation density. Adding a
model is a self-contained subclass of :class:`ScoreOperator`.
"""
from .cox import CoxModel, CoxScoreOperator, cox_ph_model
from .mdp_stationary import MDPStationaryOperator

__all__ = ["CoxScoreOperator", "CoxModel", "cox_ph_model", "MDPStationaryOperator"]
