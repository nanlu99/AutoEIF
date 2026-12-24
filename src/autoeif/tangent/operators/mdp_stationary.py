"""Concrete ``StationaryDistributionOperator`` for the MDP visitation density.

For ``γ < 1`` (discounted) the resolvent is ``(I − γ 𝒯_π*)^{-1}``; for
``γ = 1`` (ergodic) it is the deviation matrix. Both regimes share the
same operator class — instantiate with the appropriate ``gamma``.

The implementation emits **sentinel** SymPy ``Function`` calls from
:meth:`resolvent_apply` (``ResolventApplied`` for ``γ < 1``,
``DeviationApplied`` for ``γ = 1``); no identity rule consumes them.
This operator does not serve the discounted value: that value is DERIVED
through its Bellman fixed point by :mod:`autoeif.fixed_point`, and the
stationary driver refuses ``γ < 1``; it does not derive the average-reward
value (``γ = 1``) either.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import sympy as sp

from ..stationary_distribution_operator import StationaryDistributionOperator


@dataclass
class MDPStationaryOperator(StationaryDistributionOperator):
    """Concrete operator for an MDP's discounted (or ergodic) visitation
    density ``d^π(s, a)``.

    Parameters
    ----------
    gamma : sp.Expr
        Discount factor; ``γ ∈ [0, 1]``. ``γ == 1`` selects the
        average-reward (ergodic) regime. A number is checked against
        ``[0, 1]``; a symbol only against its own SymPy assumptions (an
        undeclared symbol is accepted, its domain being the caller's
        premise -- see ``__post_init__``).
    pi : sp.Function | None
        Target policy ``π(a|s)``. If ``None``, a fresh
        ``sp.Function("pi")`` is created.
    state_symbol, action_symbol : sp.Symbol | None
        State / action variable names used in :meth:`visitation_density`.
        Defaults to ``s`` and ``a``.
    """

    pi: Optional[sp.Function] = None
    state_symbol: Optional[sp.Symbol] = None
    action_symbol: Optional[sp.Symbol] = None

    def __post_init__(self):
        # γ in its declared domain [0, 1] (γ = 1 the ergodic regime).
        g = sp.sympify(self.gamma)
        if g.is_Number and not (g.is_Rational and 0 <= g <= 1):
            raise ValueError(f"MDPStationaryOperator: γ = {g} must be an exact rational in "
                             f"[0, 1] (γ = 1 the average-reward regime)")
        # A symbolic γ is checked only as far as its SymPy assumptions decide:
        # a symbol declared negative, or provably above 1, is refused. A symbol
        # with no declared bounds is NOT checked here -- this operator is a
        # marker emitter and has no premise of its own; the domain is the
        # caller's premise (``autoeif.fixed_point`` refuses an undeclared
        # symbolic discount, ``DiscountedValueEstimand.gamma_declared_in_unit_interval``).
        if not g.is_Number:
            if g.is_negative or (g - 1).is_positive:
                raise ValueError(f"MDPStationaryOperator: γ = {g} is declared outside "
                                 f"[0, 1] by its assumptions")
        if self.pi is None:
            object.__setattr__(self, "pi", sp.Function("pi"))
        if self.state_symbol is None:
            object.__setattr__(self, "state_symbol", sp.Symbol("s", real=True))
        if self.action_symbol is None:
            object.__setattr__(self, "action_symbol", sp.Symbol("a", real=True))

        # Register sentinels for resolvent / deviation application.
        object.__setattr__(
            self, "resolvent_apply_marker", sp.Function("ResolventApplied"),
        )
        object.__setattr__(
            self, "deviation_apply_marker", sp.Function("DeviationApplied"),
        )

    # ------------------------------------------------------------------
    # Operator primitives
    # ------------------------------------------------------------------
    def transition_operator_apply(self, g: sp.Expr) -> sp.Expr:
        """Emit a ``T_pi_apply(g, s, a)`` sentinel."""
        T_pi = sp.Function("T_pi_apply")
        return T_pi(g, self.state_symbol, self.action_symbol)

    def resolvent_apply(self, g: sp.Expr) -> sp.Expr:
        """Emit ``ResolventApplied(g, s, a)`` for ``γ < 1`` or
        ``DeviationApplied(g, s, a)`` for ``γ = 1``."""
        marker = (self.deviation_apply_marker if self.gamma == 1
                  else self.resolvent_apply_marker)
        assert marker is not None, (
            "resolvent/deviation markers are installed by __post_init__; "
            "a subclass that skips it has no sentinel to emit")
        return marker(g, self.state_symbol, self.action_symbol)

    def visitation_density(self) -> sp.Expr:
        """Return ``d^π(s, a)`` as a SymPy ``Function`` call."""
        d_pi = sp.Function("d_pi")
        return d_pi(self.state_symbol, self.action_symbol)


__all__ = ["MDPStationaryOperator"]
