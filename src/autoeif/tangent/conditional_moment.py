"""Conditional-moment tangent space (van der Vaart §25.28).

The §25.28 IBP identity ``∫ -e·η₂(x,e) de = ∫ η(x,e) de`` collapses
``E[(-η₂/η)·g(X)·e | X] → g(X)``, yielding the canonical double machine
learning (DML) score.
"""
from __future__ import annotations

import sympy as sp

from ._base import (
    TangentSpace,
    _l2_inner_product,
    _opaque_conditional_expectation,
)


class ConditionalMomentTangent(TangentSpace):
    """Tangent set: ``{a(X, e) : E[e·a | X] = 0}``.

    Used for regression-style models ``Y = g_θ(X) + e`` with the moment
    restriction ``E[e | X] = 0`` (vdV §25.28). The tangent set for the
    nuisance density η is the orthocomplement of ``eH = {e·h(X) : h}``:

        Ṗ_η = ``{a(X, e) : E[e·a | X] = 0}``
        eH = ``{e·h(X) : h ∈ L_2(P_X)}``
        Ṗ_η ⊕ eH = L_2⁰(P)   (the model is "full" over the eH subspace)

    The projection onto the tangent space is

        Π_{Ṗ_η}(s) = s − Π_{eH}(s),    Π_{eH}(b) = e · E[b·e | X] / E[e²|X],

    so the efficient score is

        ℓ̃ = s − Π_{Ṗ_η}(s) = Π_{eH}(s).

    For the textbook score ``s = −(η₂/η)·ġ_θ(X)``, the integration-by-parts
    identity ``∫ −e·η₂(x,e) de = ∫ η(x,e) de`` collapses
    ``E[(−η₂/η)·ġ_θ(X)·e | X] = ġ_θ(X)``, yielding the canonical DML
    score ``(Y − g_θ(X))·ġ_θ(X) / E[e²|X]``.

    The IBP rule fires automatically when ``score_factor`` is provided
    (the symbol representing ``∂_e log η = η₂/η``, so that the score is
    ``−score_factor · h(X)``); otherwise the
    projection stays in opaque form for the user to refold.
    """

    def __init__(
        self,
        residual: sp.Expr,
        conditioner: sp.Symbol,
        score_factor=None,
    ):
        super().__init__()
        self.residual = residual
        self.conditioner = conditioner
        self.score_factor = score_factor
        object.__setattr__(self, "cite", "vdV §25.28")

    def project(self, score: sp.Expr) -> sp.Expr:
        e = self.residual
        x = self.conditioner

        # IBP fast path: when score factors as ``-score_factor(x, e) · h(x)``
        # with score_factor the declared density-log-derivative symbol,
        # E[(-score_factor)·e | X] = 1 by integration by parts, so
        # Π_{eH}(score) = e · h(x) / E[e²|X].
        if self.score_factor is not None:
            h_x = self._extract_x_only_factor(score)
            if h_x is not None:
                cond_E_e_sq = sp.Symbol(
                    f"E_resid_sq_given_{x.name}", positive=True
                )
                pi_eH = e * h_x / cond_E_e_sq
                return sp.expand(score - pi_eH)

        # General path: opaque conditional-expectation atoms.
        cond_E_se = _opaque_conditional_expectation(score * e, given=x, name="cond_E")
        cond_E_e_sq = _opaque_conditional_expectation(e ** 2, given=x, name="cond_E")
        pi_eH = e * cond_E_se / cond_E_e_sq
        return sp.expand(score - pi_eH)

    def _extract_x_only_factor(self, score: sp.Expr):
        """Return ``h(x)`` if ``score = ±score_factor(x, e) · h(x)`` with ``h``
        depending only on the conditioner. Returns ``None`` otherwise.
        """
        if self.score_factor is None:
            return None
        e = self.residual
        sf = self.score_factor

        # Match patterns of the form  c · sf(...) · h(x)  where c is
        # numeric, sf is the declared score factor (an UndefinedFunction
        # subclass), and h(x) depends only on the conditioner / nuisances.
        sf_call = None
        for node in sp.preorder_traversal(score):
            if isinstance(node, sp.Function) and type(node) is sf:
                sf_call = node
                break
        if sf_call is None:
            return None

        # Quotient: divide out the score-factor call, check the rest is x-only.
        rest = sp.simplify(score / sf_call)
        if rest.has(e):
            return None
        return -rest  # Sign convention: Π_{eH}((-sf)·h) = e·h/E[e²|X].

    def fisher_information(self, eff_score: sp.Expr) -> sp.Expr:
        """Default: Ĩ = E[ℓ̃²]. Refolds to the textbook
        ``E[ġ_θ ġ_θᵀ(X) / E(e²|X)]`` when the IBP rule has fired in
        ``project``. Returns the opaque ``E[ℓ̃²]``; it is not reduced to the
        textbook form.
        """
        return _l2_inner_product(eff_score, eff_score)
