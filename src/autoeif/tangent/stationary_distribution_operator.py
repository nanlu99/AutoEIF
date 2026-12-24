"""Stationary-distribution operator ABC for infinite-horizon MDP estimands.

Mirrors :class:`autoeif.tangent.ScoreOperator` in spirit but encapsulates
a different mathematical object: the Gâteaux differential of a
discounted-visitation density ``d^π`` (or, for ``γ=1``, the ergodic
stationary distribution) that solves a Bellman fixed-point equation

    d^π = (1−γ) · ν_0 ⊗ π + γ · 𝒯_π* d^π    (γ < 1)
    d^π = 𝒯_π* d^π,    ∫ d^π = 1                (γ = 1)

The Gâteaux derivative through this fixed point is

    ∂_t d^π_{P_t} = (I − γ 𝒯_π*)^{-1} · [∂_t (1−γ) ν_0 π
                                          + γ ∂_t 𝒯_π* · d^π]

— i.e. an IFT-style application of the resolvent ``(I − γ 𝒯_π*)^{-1}``
(or the deviation matrix for γ=1; cf. Liu et al. 2018, Cao 2007).

Concrete subclasses install the *sentinel* SymPy ``Function`` atoms that
:meth:`resolvent_apply` emits (one for ``γ < 1``, one for ``γ = 1``).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import sympy as sp


@dataclass
class StationaryDistributionOperator(ABC):
    """Abstract operator for the Gâteaux derivative of ``d^π``.

    ``gamma`` is the discount factor, ``γ ∈ [0, 1]``; ``γ == 1`` selects the
    average-reward (ergodic) regime. ``resolvent_apply_marker`` is the
    sentinel SymPy Function a concrete subclass emits when
    :meth:`resolvent_apply` is called with ``γ < 1``; subclasses populate it in
    ``__post_init__``. ``deviation_apply_marker`` is the sentinel
    :meth:`resolvent_apply` emits when ``γ == 1``.
    """

    # The fields are described in prose, not in a numpydoc ``Attributes``
    # section: napoleon would emit a ``py:attribute`` directive per name beside
    # autodoc's own for the dataclass field, a duplicate-object error under -W.

    gamma: sp.Expr
    resolvent_apply_marker: Optional[sp.FunctionClass] = field(default=None, init=False)
    deviation_apply_marker: Optional[sp.FunctionClass] = field(default=None, init=False)

    @abstractmethod
    def transition_operator_apply(self, g: sp.Expr) -> sp.Expr:
        """Return ``𝒯_π* g`` — the policy-induced transition operator
        applied to a function ``g(s, a)``."""

    @abstractmethod
    def resolvent_apply(self, g: sp.Expr) -> sp.Expr:
        """Return ``(I − γ 𝒯_π*)^{-1} g`` for ``γ < 1`` (or the deviation
        matrix applied to ``g`` for ``γ = 1``).

        Concrete implementations emit
        ``self.resolvent_apply_marker(g, *conditioning)`` (or
        ``self.deviation_apply_marker(...)`` for γ=1).
        """

    @abstractmethod
    def visitation_density(self) -> sp.Function:
        """Return the symbolic atom ``d^π(s, a)``, a SymPy ``Function`` atom."""

    def gateaux_dpi(self, observation_star: tuple) -> sp.Expr:
        """Default Gâteaux derivative ``∂_t d^π`` via IFT applied to the
        Bellman fixed point. Subclasses may override.

        Returns the symbolic IFT expression
        ``(I − γ 𝒯_π*)^{-1} [∂_t (1−γ) ν_0 π + γ ∂_t 𝒯_π* d^π]``.
        """
        # The default is a structural placeholder — concrete subclasses
        # are expected to provide a closed-form derivation when the math
        # supports it.
        return self.resolvent_apply(sp.Symbol("partial_t_d_pi"))


__all__ = ["StationaryDistributionOperator"]
