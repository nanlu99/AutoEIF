"""Score operators for infinite-dimensional nuisances.

This module is the *dual* of :mod:`autoeif.tangent._base`. Where
:class:`TangentSpace` describes the **image** — the closed L_2(P)
subspace spanned by nuisance scores — :class:`ScoreOperator` describes
the **map itself**, a bounded linear operator

    ``B_{θ,η}: L²(μ) → L²(P_{θ,η})``

from the parameterising L²-space of an infinite-dimensional nuisance
``η`` into the data L²-space. It exposes ``apply``, ``adjoint_apply``,
and ``info_inv_apply`` so the engine can compute the canonical efficient
score

    ``ℓ̃_θ = ℓ_θ − B (B*B)⁻¹ B* ℓ_θ``

step-by-step, matching the textbook derivation in van der Vaart,
*Asymptotic Statistics* (1998), §25.12, whose Cox proportional-hazards
example is the instance in :mod:`autoeif.tangent.operators.cox`.

Why a separate class from :class:`TangentSpace`?
------------------------------------------------
``TangentSpace`` only needs ``project = B(B*B)⁻¹B*`` as a black-box
projector. For some semiparametric models (e.g. Cox), the textbook
derivation is *constructive*: it specifies ``B``, observes that
``B*B`` is a multiplication operator, inverts it trivially, and reads
off ``ℓ̃`` in closed form. Exposing the four building blocks
(``apply``, ``adjoint_apply``, ``info_apply``, ``info_inv_apply``)
mirrors that derivation faithfully and lets the resulting EIF
*structurally* equal the textbook formula — no Bartlett-residual
slack — for any model that fits this template.

Tangent-space adapter
---------------------
Every ``ScoreOperator`` exposes :meth:`to_tangent_space` returning a
``TangentSpace`` adapter whose ``project`` is the composition
``B ∘ (B*B)⁻¹ ∘ B*``. The adapter can be passed to
``EfficientScoreEstimand`` as ``tangent_space=``, which uses the
tangent-projection driver instead of the score-operator driver.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import sympy as sp

from ._base import TangentSpace, _l2_inner_product


@dataclass
class ScoreOperator(ABC):
    """Abstract score operator ``B: L²(μ) → L²(P)``.

    Concrete subclasses MUST implement:

    - :meth:`apply` — compute ``B·a`` as a SymPy expression in the
      data RVs (the ``L²(P)`` side).
    - :meth:`adjoint_apply` — compute ``B*·g`` as a SymPy expression
      in the parameterising variable ``s`` (the ``L²(μ)`` side).
    - :meth:`info_inv_apply` — compute ``(B*B)⁻¹·a``, which is
      typically a closed-form division by the multiplier when ``B*B``
      is a multiplication operator (the common case).

    The default :meth:`info_apply` falls back to
    ``adjoint_apply ∘ apply`` so subclasses with no closed-form
    ``B*B`` still work; subclasses with a known multiplier should
    override for efficiency and human-readability.
    """

    cite: str = field(default="", init=False)  # textbook citation

    # ------------------------------------------------------------------
    # Required interface
    # ------------------------------------------------------------------
    @abstractmethod
    def apply(self, a: sp.Expr) -> sp.Expr:
        """Return ``B·a``: the image of ``a`` in ``L²(P)``."""

    @abstractmethod
    def adjoint_apply(self, g: sp.Expr) -> sp.Expr:
        """Return ``B*·g``: the adjoint applied to ``g ∈ L²(P)``.

        Result lives in ``L²(μ)`` and is typically a function of the
        parameterising variable (``s`` for Cox).
        """

    @abstractmethod
    def info_inv_apply(self, a: sp.Expr) -> sp.Expr:
        """Return ``(B*B)⁻¹·a``.

        For Cox and many other survival/transformation models, ``B*B``
        is a multiplication operator with multiplier ``m(s)``, so the
        inverse is just division: ``a(s) / m(s)``.
        """

    # ------------------------------------------------------------------
    # Defaults; subclasses may override
    # ------------------------------------------------------------------
    def info_apply(self, a: sp.Expr) -> sp.Expr:
        """Return ``(B*B)·a``. Defaults to ``adjoint_apply ∘ apply``."""
        return self.adjoint_apply(self.apply(a))

    def efficient_score(self, ordinary_score: sp.Expr) -> sp.Expr:
        """Compute ``ℓ̃ = ℓ − B(B*B)⁻¹B*ℓ`` (the canonical projection).

        This is the one-line statement of the textbook efficient-score
        construction. It is what gives the score-operator route its
        clean output: the four operator calls compose into the
        *structural* form of the EIF, with no Bartlett-vanishing slack.
        """
        return ordinary_score - self.apply(
            self.info_inv_apply(self.adjoint_apply(ordinary_score))
        )

    def efficient_information(self, eff_score: sp.Expr) -> sp.Expr:
        """Default: ``Ĩ = E[ℓ̃²]`` (or ``E[ℓ̃ ℓ̃ᵀ]`` for vector θ).

        Subclasses with closed-form Fisher information override.
        """
        if isinstance(eff_score, sp.MatrixBase):
            n = eff_score.shape[0]
            entries = [
                [_l2_inner_product(eff_score[i], eff_score[j]) for j in range(n)]
                for i in range(n)
            ]
            return sp.Matrix(entries)
        return _l2_inner_product(eff_score, eff_score)

    # ------------------------------------------------------------------
    # Adapter to the TangentSpace ABC
    # ------------------------------------------------------------------
    def to_tangent_space(self) -> "TangentSpace":
        """Wrap this operator as a :class:`TangentSpace`.

        The adapter's ``project`` is ``B (B*B)⁻¹ B*`` — exactly the
        ``L_2(P)``-orthogonal projection onto the image of ``B``.
        Lets users plug a ``ScoreOperator`` into the
        ``EfficientScoreEstimand`` API through the tangent-projection
        driver instead of the score-operator driver, e.g. as a check
        that both routes agree.
        """
        op = self

        @dataclass
        class _ScoreOperatorTangent(TangentSpace):
            cite: str = field(default=self.cite, init=False)

            def project(self_inner, score: sp.Expr) -> sp.Expr:  # noqa: N805
                return op.apply(op.info_inv_apply(op.adjoint_apply(score)))

            def fisher_information(self_inner, eff_score: sp.Expr) -> sp.Expr:  # noqa: N805
                return op.efficient_information(eff_score)

        return _ScoreOperatorTangent()


__all__ = ["ScoreOperator"]
