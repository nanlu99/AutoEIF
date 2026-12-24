"""Non-certifying SymPy tangent expressions.

``TangentSpace`` helpers support symbolic exploration, not model-bound
certification. In particular, symmetry is a score-pattern shortcut and
composition does not check orthogonality/commutation. The separate typed
``tangent_space.TangentSpec`` API carries certification obligations; the Cox
score-operator proof route has its own structural and Lean checks.

Public API:

- :class:`TangentSpace` — abstract base for any L_2(P)-closed subspace.
- :class:`NonparametricConditionalTangent` — Hines/Vansteelandt geometry.
- :class:`SymmetricLocationTangent` — Stein adaptivity (vdV §25.27).
- :class:`ConditionalMomentTangent` — regression IBP (vdV §25.28).
- :class:`AdditiveTangent`, :class:`IntersectionTangent` — composition operators.
- :func:`ordinary_score`, :func:`cond_expectation` — score helpers.
- :func:`_derive_efficient_score` — the driver invoked by
  ``autoeif.derive`` for an :class:`EfficientScoreEstimand`.
"""
from ._base import TangentSpace, cond_expectation, ordinary_score
from ._driver import _derive_efficient_score
from .additive import AdditiveTangent
from .conditional_moment import ConditionalMomentTangent
from .intersection import IntersectionTangent
from .nonparametric import NonparametricConditionalTangent
from .operators import CoxScoreOperator
from .score_operator import ScoreOperator
from .stationary_distribution_operator import StationaryDistributionOperator
from .symmetric_location import SymmetricLocationTangent

__all__ = [
    "TangentSpace",
    "NonparametricConditionalTangent",
    "SymmetricLocationTangent",
    "ConditionalMomentTangent",
    "AdditiveTangent",
    "IntersectionTangent",
    "ordinary_score",
    "cond_expectation",
    "_derive_efficient_score",
    "ScoreOperator",
    "StationaryDistributionOperator",
    "CoxScoreOperator",
]
