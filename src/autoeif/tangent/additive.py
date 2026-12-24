"""Direct-sum (Ṗ₁ ⊕ Ṗ₂) tangent-space composition."""
from __future__ import annotations

import sympy as sp

from ._base import TangentSpace


class AdditiveTangent(TangentSpace):
    """Direct-sum composition: Ṗ = Ṗ₁ ⊕ Ṗ₂ ⊕ … (orthogonal pieces).

    Used when the joint-density factorises (e.g., f(X)·f(e|X) gives one
    tangent piece per factor). The projection onto a direct sum is the sum
    of individual projections — but only when the summands are pairwise
    orthogonal (the usual setting for product-density models).
    """

    def __init__(self, spaces: list[TangentSpace]):
        super().__init__()
        self.spaces = list(spaces)
        object.__setattr__(self, "cite", "; ".join(s.cite for s in self.spaces))

    def project(self, score: sp.Expr) -> sp.Expr:
        return sp.expand(sum((s.project(score) for s in self.spaces), sp.S.Zero))
