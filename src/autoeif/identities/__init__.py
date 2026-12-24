"""Identity framework + pre-built bundles for famous models.

The framework lives in :mod:`._core`;
the per-model bundles (Cox, score, generic) and the post-pass expectation
recogniser are siblings inside this package.
"""
from ._core import ModelIdentity, apply_identities
from .cox import (
    bartlett_score_identity,
    cox_ph_identities,
    cox_textbook_form,
    cumulative_hazard_decomposition,
    fisher_information_alias,
    risk_set_aliases,
)
from .expectation_recognition import (
    classify_centring_integral,
    recognise_expectations,
    unfold_expectations,
)
from .generic import probability_normalisation
from .score import score_based_identities

__all__ = [
    # Framework
    "ModelIdentity",
    "apply_identities",
    # Generic bundle
    "probability_normalisation",
    # Cox bundle
    "bartlett_score_identity",
    "risk_set_aliases",
    "cumulative_hazard_decomposition",
    "fisher_information_alias",
    "cox_ph_identities",
    "cox_textbook_form",
    # Score bundle
    "score_based_identities",
    # Expectation recognition (auto-identity in the unified loop)
    "recognise_expectations",
    "unfold_expectations",
    "classify_centring_integral",
]
