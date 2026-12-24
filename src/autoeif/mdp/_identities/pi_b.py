"""π^b_t marginal-ratio aliases (forward stage sweep).

Each alias factors the joint-density marginal of the stage-``t`` action history as

    f(s_0, a_0, ..., s_t, a_t) = π^b_t(a_t, s_0, a_0, ..., s_t) · f(s_0, ..., s_t)

and calls ``cancel`` to collapse common factors. The rule is written once for a
general stage (:func:`.stagewise.stage_pi_b_alias`): the two density heads
are found by their recorded density BINDINGS (what each generated head denotes),
never by their names, and arguments are matched by the binding's coordinate
order. ``_pi_b_0_alias`` / ``_pi_b_1_alias`` are the H = 2 instances.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from ...identities._core import ModelIdentity

if TYPE_CHECKING:
    from .._types import MDPModel


#: The H = 2 aliases' wording.
_TWO_STAGE_WORDING = {
    0: ("alias π^b_0(a0|s0) := f(s0,a0) / f(s0)  via factoring + cancel",
        "definition: π^b_0(a0|s0) = f(s0, a0) / f(s0)"),
    1: ("alias π^b_1(a1|s0,a0,s1) := f(s0,a0,s1,a1) / f(s0,a0,s1)",
        "definition: π^b_1(a1|s0,a0,s1) = f(s0,a0,s1,a1) / f(s0,a0,s1)"),
}


def _two_stage_alias(model: "MDPModel", t: int) -> ModelIdentity:
    """Stage ``t`` of the H = 2 bundle: the STAGE-GENERIC alias
    (:func:`.stagewise.stage_pi_b_alias`, heads found by their density bindings),
    with the two-stage bundle's wording."""
    from .stagewise import stage_pi_b_alias

    description, assumption = _TWO_STAGE_WORDING[t]
    return stage_pi_b_alias(model.trajectory_coordinates(), t,
                            description=description, assumption=assumption)


def _pi_b_0_alias(*, model: "MDPModel") -> ModelIdentity:
    """Factor f(s0, a0) = π^b_0(a0|s0) · f(s0) and ``cancel`` to collapse."""
    return _two_stage_alias(model, 0)


def _pi_b_1_alias(*, model: "MDPModel") -> ModelIdentity:
    """Factor f(s0,a0,s1,a1) = π^b_1(a1|s0,a0,s1) · f(s0,a0,s1)."""
    return _two_stage_alias(model, 1)


def _pi_b_t_alias(*, model: "MDPModel", t: int) -> ModelIdentity:
    """Stagewise π^b_t alias, generated for stage ``t`` from the model's coordinate
    record (:func:`.stagewise.stage_pi_b_alias`).

    The generic rule at every stage; at two stages with the two-stage bundle's
    wording.
    """
    from .stagewise import checked_coordinates, stage_pi_b_alias

    coords = checked_coordinates(model)
    if not 0 <= t < model.horizon:
        raise ValueError(f"stage {t} is outside 0..{model.horizon - 1}")
    if model.horizon == 2:
        return _two_stage_alias(model, t)
    return stage_pi_b_alias(coords, t)


def _pi_b_t_aliases_for_horizon(*, model: "MDPModel"):
    """Return a list of one ``_pi_b_t_alias`` per stage."""
    return [_pi_b_t_alias(model=model, t=t) for t in range(model.horizon)]


__all__ = [
    "_pi_b_0_alias",
    "_pi_b_1_alias",
    "_pi_b_t_alias",
    "_pi_b_t_aliases_for_horizon",
]
