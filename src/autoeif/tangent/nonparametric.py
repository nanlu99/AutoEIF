"""Nonparametric conditional tangent space (Hines/Vansteelandt; vdV §25).

The forward / geometric analogue of the algebraic Rule-4 residual-zeroing
shortcut in the Gâteaux pipeline.
"""
from __future__ import annotations

import sympy as sp

from ._base import (
    TangentSpace,
    _opaque_expectation,
    cond_expectation,
)


class NonparametricConditionalTangent(TangentSpace):
    """Tangent set = mean-zero functions of the conditioner X alone.

    Ṗ_η = ``{a(X) : E[a]=0}``. The orthocomplement is
    ``{r(V,X) : E[r|X]=0}`` (the X-residuals). For any score ``s(O)``,

        Π_{Ṗ_η}(s) = E[s | X] − E[s].

    The mean centering is automatic when the score itself is mean-zero
    (which is true of any valid score).

    This subclass is the *forward / geometric* analogue of the
    algebraic shortcut in :mod:`autoeif._pipeline.sifter` that cancels
    ``E[X-residual·g(X)] = 0`` inside the Gateaux pipeline: this class
    projects forward onto the same tangent set.
    """

    def __init__(self, conditioner: sp.Symbol):
        super().__init__()
        self.conditioner = conditioner
        object.__setattr__(self, "cite", "Hines/Vansteelandt; vdV §25 nonparametric")

    def project(self, score: sp.Expr) -> sp.Expr:
        # E[score | X] − E[score]; the mean centering keeps the result
        # mean-zero so it lives in Ṗ_η.
        cond_E = cond_expectation(score, given=self.conditioner)
        unconditional_E = _opaque_expectation(score, name="E_uncond")
        return cond_E - unconditional_E
