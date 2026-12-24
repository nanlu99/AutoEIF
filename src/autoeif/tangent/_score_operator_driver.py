"""Driver for the score-operator route.

Activated when an :class:`EfficientScoreEstimand` is constructed with a
non-``None`` ``nuisance_score_operator`` field. The driver mirrors the
textbook construction in van der Vaart, *Asymptotic Statistics* (1998),
§25.12 step-by-step: it builds the
adjoint-projected ordinary score, divides by the closed-form
information multiplier, applies the score operator back to the data
side, subtracts to obtain ``ℓ̃``, and divides by the efficient Fisher
information ``Ĩ`` to land at the EIF.

It is a sibling of the tangent-projection driver in :mod:`._driver`,
dispatched to when the estimand declares a score operator.
"""
from __future__ import annotations

import sympy as sp

from ._base import ordinary_score
from ._driver import _scalar_or_matrix_solve


def _derive_via_score_operator(estimand, nuisances=None) -> sp.Expr:
    """Compute the EIF via the declared score operator.

    Steps (the operator equations of van der Vaart §25.12):

    1. ``B*ℓ      := op.adjoint_apply(ℓ_θ)``       — adjoint of the θ-score
    2. ``a*       := op.info_inv_apply(B*ℓ)``      — solve ``B*B a* = B*ℓ_θ``
    3. ``proj     := op.apply(a*)``                — the nuisance score ``B a*``
    4. ``ℓ̃       := ℓ_θ − proj``                   — the efficient score
    5. ``Ĩ       := op.efficient_information(ℓ̃)`` — ``Ĩ = E[ℓ̃²]``
    6. ``EIF     := Ĩ⁻¹·ℓ̃``

    The result still passes through the canonicalisation
    pipeline (``refold`` + the unified identity / expectation-
    recogniser loop in :func:`autoeif.derive`), so ``E[1{s≤Y}·Z^k·…]``
    integrals automatically collapse to named ``L_k``-style atoms.
    """
    from .._pipeline.refolder import refold

    op = estimand.nuisance_score_operator
    if op is None:
        raise ValueError(
            "_derive_via_score_operator requires a non-None "
            "nuisance_score_operator on the EfficientScoreEstimand"
        )

    if estimand.score_expr is not None:
        score = estimand.score_expr
    else:
        score = ordinary_score(estimand.log_density, estimand.parameter)

    eff_score = op.efficient_score(score)
    # NOTE: do not ``sp.expand`` here — the operator's ``efficient_score``
    # may have already merged Stieltjes integrals into the canonical form
    # (e.g. CoxScoreOperator combines two ``∫_0^Y . dΛ`` terms into one).
    # Expanding would distribute and undo the merge.
    fisher = op.efficient_information(eff_score)
    eif = _scalar_or_matrix_solve(fisher, eff_score)

    if nuisances:
        eif = refold(eif, list(nuisances))
    return eif


__all__ = ["_derive_via_score_operator"]
