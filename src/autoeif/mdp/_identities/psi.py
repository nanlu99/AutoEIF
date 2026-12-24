"""ψ centring alias.

Substitutes the surviving unconditional ``Expectation(R · Π_t ρ_t)``
for the SymPy symbol ``psi`` so the boxed sequential-DR EIF reads with
an explicit ``− Ψ`` centring term.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from ...identities._core import ModelIdentity

if TYPE_CHECKING:
    from .._types import MDPModel


def _psi_centring_alias(*, model: "MDPModel") -> ModelIdentity:
    """Alias the unconditional ``E_P[R · Π_t ρ_t]`` to the centring symbol ``psi``.

    The IPW form ``Ψ = E_P[Π_t ρ_t · R]`` is the policy value; after
    Gâteaux differentiation it surfaces in the EIF as a centring shift.
    Naming it ``psi`` makes the boxed sequential-DR form ``... − Ψ``
    explicit. The stage-generic centring (full-history ratios) is used.
    """
    from .stagewise import checked_coordinates, psi_centring

    return psi_centring(checked_coordinates(model))


__all__ = ["_psi_centring_alias"]
