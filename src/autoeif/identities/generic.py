"""Generic (model-agnostic) model identities.

Every probability density integrates to 1 over its full support. The
refolder pass ``_collapse_total_density_to_unity`` applies this
automatically when ``derive(...)`` is called for an explicit Estimand
*with* user-supplied nuisances. For ImplicitEstimand and for callers
that pass no nuisances, the rule does not run — ``probability_normalisation()``
restores it as an opt-in identity.
"""
from __future__ import annotations

import sympy as sp

from ._core import ModelIdentity


def probability_normalisation() -> ModelIdentity:
    """Return the identity ``∫ f(*all_rvs) d(*all_rvs) = 1``.

    The joint density integrates to 1 by definition. autoeif's engine
    leaves this Integral in raw form because it doesn't track measure
    semantics; this identity collapses it.
    """
    return ModelIdentity.expectation_equals(
        integrand=sp.S.One,
        equals=sp.S.One,
        description="∫ f(*all_rvs) d(*all_rvs) = 1 (probability normalisation)",
        assumptions=("f is a probability density",),
    )


__all__ = ["probability_normalisation"]
