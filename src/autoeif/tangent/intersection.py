"""Intersection (Ṗ₁ ∩ Ṗ₂) tangent-space composition."""
from __future__ import annotations

import sympy as sp

from ._base import TangentSpace


class IntersectionTangent(TangentSpace):
    """Intersection: Ṗ = Ṗ₁ ∩ Ṗ₂.

    Used when the model imposes multiple constraints (e.g., symmetric
    AND zero-mean error). The exact projection onto an intersection
    requires alternating projections (von Neumann); this class is a
    one-shot composition that's exact when the two subspaces commute
    (i.e., Π₁ Π₂ = Π₂ Π₁).
    """

    def __init__(self, spaces: list[TangentSpace]):
        super().__init__()
        self.spaces = list(spaces)
        object.__setattr__(self, "cite", "; ".join(s.cite for s in self.spaces))

    def project(self, score: sp.Expr) -> sp.Expr:
        out = score
        for s in self.spaces:
            out = s.project(out)
        return out
