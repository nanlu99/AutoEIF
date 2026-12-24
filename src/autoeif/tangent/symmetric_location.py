"""Symmetric-location tangent space (van der Vaart §25.27).

Encodes Stein's adaptivity: the location score is odd, the symmetric-density
tangent set is even, so projection is identically zero.
"""
from __future__ import annotations

import sympy as sp

from ._base import TangentSpace, _opaque_expectation


class SymmetricLocationTangent(TangentSpace):
    """Tangent set: mean-zero functions of ``|x − center|``, i.e., even
    functions of ``(x − center)`` with η as a symmetric density.

    The textbook adaptivity result (Stein 1956, vdV §25.27) says:

        score(x) = -η'(x − θ) / η(x − θ)   is odd in (x − θ)
        Ṗ_η = even functions of (x − θ)
        ⇒ Π_{Ṗ_η}(score) = 0   (orthogonal by parity)

    This class encodes that result: when the input score matches the
    textbook location-score pattern AND the supplied density is registered
    as symmetric, ``project`` returns ``sp.S.Zero`` symbolically.

    For non-symmetric densities or non-canonical
    scores, the projection falls through to an opaque atom (non-zero),
    making the simplifier safe against silent symmetry assumptions.
    """

    def __init__(self, var: sp.Symbol, center: sp.Expr, density):
        super().__init__()
        self.var = var
        self.center = center
        self.density = density
        object.__setattr__(self, "cite", "vdV §25.27")

    def project(self, score: sp.Expr) -> sp.Expr:
        from ..symbols import is_symmetric_function

        # Linearity at the zero element: Π(0) == 0 unconditionally.
        if sp.simplify(score) == 0:
            return sp.S.Zero

        if not is_symmetric_function(self.density):
            # Density not declared symmetric — refuse to apply adaptivity.
            return _opaque_expectation(score, name="proj_sym_unknown")

        # Recognise the canonical location-score pattern:
        #   score = -d/d(var) [density(var − center)] / density(var − center)
        k = self._location_scale(score)
        if k is not None:
            # Stein adaptivity: location score is odd → projection is zero. A
            # constant multiple (a reparametrised centre c·θ gives c·l) is odd too,
            # and the projection is linear, so it is zero as well.
            return sp.S.Zero

        # Fallback: opaque non-zero projection (no adaptivity is claimed
        # for arbitrary scores against this tangent space).
        return _opaque_expectation(score, name="proj_sym")

    def _location_scale(self, score: sp.Expr):
        """``k`` when ``score == k · l(var − center)`` with ``l`` the canonical location
        score ``-η'/η`` and ``k`` free of ``var``; else ``None``."""
        u = self.var - self.center
        canonical = -sp.diff(self.density(u), self.var) / self.density(u)
        if sp.simplify(canonical) == 0:
            return None
        k = sp.simplify(score / canonical)
        if k.has(self.var) or k == 0:
            return None
        return k

    def fisher_information(self, eff_score: sp.Expr) -> sp.Expr:
        """Classical Fisher information for location: I_η = ∫(η'/η)² η dz.

        Returned as a named opaque positive scalar so users can reason
        about the EIF symbolically without materialising the integral. For a
        score ``k·l`` (``k`` free of ``x``) the information is ``k²·I_η``.
        """
        k = self._location_scale(eff_score)
        if k is None:
            # Not a recognised multiple of the location score: I_η says nothing about
            # it, so return the opaque E[ℓ̃²], not I_η.
            return super().fisher_information(eff_score)
        # Var(k·l) = k²·I_η  (efficient information of a reparametrised centre c·θ is c²·I_η)
        return k ** 2 * sp.Symbol("I_eta", positive=True)
