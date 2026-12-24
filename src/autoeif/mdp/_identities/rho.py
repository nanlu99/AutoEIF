"""ρ_t importance-weight collapse.

After the ``π^b_t`` named atoms are installed, this rewrite
substitutes ``π^b_t(a, ...) → π^e(a, s_t) / ρ_t(a, s_t)`` and calls
``cancel`` to collapse the cross-term π^e factors. It consumes the π^b
atoms, so it must come after the π^b_t aliases in the bundle (the identity
loop applies rules in list order).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import sympy as sp

from ...identities._core import ModelIdentity
from ...identities.equality import EqualityKind

if TYPE_CHECKING:
    from .._types import MDPModel


def _rho_t_collapse(*, model: "MDPModel") -> ModelIdentity:
    """Collapse ρ_t := π^e / π^b_t at two stages, in the Markov model M2.

    Rewrites ``π^b_0(a, s) → π^e(a, s) / ρ_0(a, s)`` and
    ``π^b_1(a, s0, a0, s) → π^e(a, s) / ρ_1(a, s)`` everywhere, then
    ``cancel`` collapses the resulting common ``π^e`` factors so the
    importance-weighted leading term emerges as ``ρ_0 · ρ_1 · R``.

    The stage-1 rewrite is the Markov reading ``ρ_1(a, s0, a0, s) = ρ_1(a, s)``:
    an almost-sure equality in M2 only (the behaviour policy reads the current
    state), false in the full-history model M1. The identity is scoped
    ``model="M2"``, so the identity loop refuses it on an estimand that does not
    declare M2.

    It must come after ``_pi_b_0_alias`` / ``_pi_b_1_alias`` in the bundle (the
    identity loop applies rules in list order).
    """
    pi_e = model.pi_e
    pi_b_0 = sp.Function("pi_b_0")
    pi_b_1 = sp.Function("pi_b_1")
    rho_0 = sp.Function("rho_0")
    rho_1 = sp.Function("rho_1")

    aw, sw = sp.symbols("_mdp_rho_a _mdp_rho_s", cls=sp.Wild)
    s0w, a0w, s1w, a1w = sp.symbols(
        "_mdp_rho1_s0 _mdp_rho1_a0 _mdp_rho1_s1 _mdp_rho1_a1", cls=sp.Wild,
    )

    def _apply(expr: sp.Expr) -> sp.Expr:
        rewritten = expr.replace(pi_b_0(aw, sw), pi_e(aw, sw) / rho_0(aw, sw))
        rewritten = rewritten.replace(
            pi_b_1(a1w, s0w, a0w, s1w),
            pi_e(a1w, s1w) / rho_1(a1w, s1w),
        )
        return sp.cancel(rewritten)

    return ModelIdentity.custom(
        fn=_apply,
        description="collapse ρ_t := π^e/π^b_t (rewrite π^b → π^e/ρ + cancel)",
        assumptions=(
            "definition: ρ_0(a, s) = π^e(a|s) / π^b_0(a|s)",
            "definition: ρ_1(a, s) = π^e(a|s) / π^b_1(a|s)  (Markov: π^b_1 only depends on s)",
        ),
        equality=EqualityKind.ALMOST_SURE,
        model="M2",
    )


def _rho_t_collapse_for_horizon(*, model: "MDPModel") -> ModelIdentity:
    """Return the ρ-collapse identity covering all H stages.

    One stage, and three or more: the stage-generic collapse
    (:func:`.stagewise.stage_rho_collapse`, generated per stage from the coordinate
    record, full-history arguments). Two stages: ``_rho_t_collapse``, with the Markov
    reading ``ρ_1(a1, s1)`` (an almost-sure equality in M2, scoped ``model="M2"``;
    used only when this helper is called directly at two stages).
    """
    from .stagewise import checked_coordinates, stage_rho_collapse

    coords = checked_coordinates(model)
    if model.horizon == 2:
        return _rho_t_collapse(model=model)
    return stage_rho_collapse(coords, model.pi_e)


__all__ = ["_rho_t_collapse", "_rho_t_collapse_for_horizon"]
