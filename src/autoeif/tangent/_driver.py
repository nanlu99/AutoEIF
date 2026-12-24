"""Tangent-space pipeline driver.

Wired into ``autoeif.derive`` via the ``EfficientScoreEstimand`` branch.
"""
from __future__ import annotations

import sympy as sp

from ._base import ordinary_score


def _scalar_or_matrix_solve(fisher: sp.Expr, eff_score: sp.Expr) -> sp.Expr:
    """Compute Ĩ⁻¹ · ℓ̃ for scalar or vector parameters."""
    if isinstance(fisher, sp.MatrixBase):
        return fisher.inv() * eff_score
    return eff_score / fisher


def _derive_efficient_score(estimand, nuisances=None) -> sp.Expr:
    """Expression construction only, with no certification claim.

    The tangent's ``certification_scope()`` applies to the returned expression;
    this driver does not validate the model or prove projection obligations.

    Steps:
        1. Compute the ordinary score (or use the user's pre-supplied one).
        2. Project onto Ṗ_η via the tangent-space's ``project``.
        3. Subtract to get the efficient score ℓ̃.
        4. Compute the efficient information Ĩ.
        5. EIF = Ĩ⁻¹ ℓ̃.
        6. Apply the tangent-space's ``simplify_hook`` for model-specific
           cancellations (e.g., the §25.28 IBP identity).
    """
    from .._pipeline.refolder import refold

    if estimand.score_expr is not None:
        score = estimand.score_expr
    else:
        score = ordinary_score(estimand.log_density, estimand.parameter)

    eff_score = estimand.tangent_space.orthogonal_complement_project(score)
    eff_score = estimand.tangent_space.simplify_hook(eff_score)
    fisher = estimand.tangent_space.fisher_information(eff_score)
    eif = _scalar_or_matrix_solve(fisher, eff_score)
    eif = estimand.tangent_space.simplify_hook(eif)
    if nuisances:
        eif = refold(eif, list(nuisances))
    return eif
