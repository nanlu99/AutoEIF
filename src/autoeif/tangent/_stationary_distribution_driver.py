"""``derive()`` dispatch driver for ``StationaryDistributionOperator``.

Mirrors :mod:`autoeif.tangent._score_operator_driver` for the
infinite-horizon MDP path. When an :class:`EfficientScoreEstimand`
carries a non-``None`` ``nuisance_stationary_operator`` field,
:func:`autoeif.derive` dispatches here.

Both regimes are refused. The discounted value (``0 ≤ γ < 1``) is DERIVED
from its Bellman fixed point by :mod:`autoeif.fixed_point`
(:class:`autoeif.fixed_point.DiscountedValueEstimand`, built by
:func:`autoeif.infinite_horizon_dr_ope_model`); the average-reward
efficient influence function (``γ = 1``) is not derived by this package.
"""
from __future__ import annotations


def _derive_via_stationary_operator(estimand, *, nuisances=None):
    """Refuse: no regime of the stationary operator is derived here (see module doc)."""
    op = estimand.nuisance_stationary_operator
    if op is None:
        raise ValueError(
            "_derive_via_stationary_operator requires "
            "EfficientScoreEstimand.nuisance_stationary_operator to be set"
        )
    if op.gamma == 1:
        raise ValueError(
            "the average-reward regime (gamma = 1) is not served by the stationary-operator "
            "driver: the average-reward EIF is not derived by this package, so no influence "
            "function is returned")
    raise ValueError(
        "the discounted regime (0 <= gamma < 1) is not served by the stationary-operator "
        "driver. Build the "
        "discounted value with autoeif.infinite_horizon_dr_ope_model, whose "
        "DiscountedValueEstimand autoeif.derive differentiates through its Bellman fixed "
        "point (autoeif.fixed_point)")


__all__ = ["_derive_via_stationary_operator"]
