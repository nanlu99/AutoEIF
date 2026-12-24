"""The Markov model's almost-sure identities.

Kallus and Uehara's Markov decision process M2 (JMLR 2020, p. 3): "A (time-varying)
Markov decision process (MDP) is an NMDP where transitions and emissions depend only
on the recent state and action and the time index t, P_{st}(st | H_{at−1}) =
P_{st}(st | st−1, at−1) and P_{rt}(rt | H_{at}) = P_{rt}(rt | st, at), and where we
restrict to policies that depend only on the recent state, πt(at | H_{st}) =
πt(at | st)."

Inside that model, the full-history objects the stage-generic refold names
(:mod:`.stagewise`) are almost surely their Markov readings:

* the density ratio ``ρ_t(a_t, H_s(t)) = π^e(a_t | s_t)/π^b_t(a_t | H_s(t)) =
  ρ_t(a_t, s_t)`` (the behaviour policy reads the current state only);
* the regression ``Q_t(H_a(t)) = E[V_{t+1} | H_a(t)] = Q_t(s_t, a_t)`` (the
  transition and the emission read the current state and action only, and the
  later values are Markov);
* the value ``V_t(H_s(t)) = E_{π^e}[Q_t | H_s(t)] = V_t(s_t)`` (the evaluation
  policy reads the current state only, as printed: ``π^e(a | s)``).

Each is an :attr:`~autoeif.identities.equality.EqualityKind.ALMOST_SURE` equality in
M2 -- function-preserving at every law of the model -- and is generated per stage
``t ≥ 1`` from the coordinate record (at ``t = 0`` the history is ``s_0`` and every
reading coincides). Each renames an atom only where its arguments are EXACTLY the
observation's own history (the starred coordinates in time order); a partial or
free argument list is left alone, so no rule reaches inside an average the
stage-generic rules still have to name.

What is NOT here, and never may be: ``λ_t → μ_t``. The cumulative ratio ``λ_t =
Π_{k ≤ t} ρ_k`` and its Markov marginalisation ``μ_t = E[λ_t | s_t, a_t]`` are
different random variables (equal only in expectation against ``(s_t, a_t)``-
measurable functions); replacing one by the other is the tangent-space projection
(:mod:`autoeif.mdp._projection`), a separate pass with proof obligations. These rules
are the Markov model's (``history="markov"``) and never the full-history model's
(``history="full"``, the model M1, where they are false): each carries
``model="M2"``, and the identity loop refuses it on an estimand that does not
declare M2.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

import sympy as sp

from ...identities._core import ModelIdentity
from ...identities.equality import EqualityKind
from .stagewise import regression_name, value_name

if TYPE_CHECKING:
    from .._coordinates import TrajectoryCoordinates

__all__ = ["markov_ratio_alias", "markov_regression_alias", "markov_value_alias",
           "markov_bundle", "M2_SOURCE"]

#: Where M2 is defined, quoted in every rule's assumption string.
M2_SOURCE = "Kallus and Uehara 2020, JMLR p. 3"


def _stars(rvs) -> tuple:
    return tuple(rv.star() for rv in rvs)


def _names(rvs) -> str:
    return ", ".join(rv.name for rv in rvs)


def _rename(head_name: str, full_args: tuple, markov_args: tuple):
    head = sp.Function(head_name)

    def is_t(n):
        return (isinstance(n, sp.Function) and type(n).__name__ == head_name
                and tuple(n.args) == full_args)

    def _apply(expr: sp.Expr) -> sp.Expr:
        return expr.replace(is_t, lambda n: head(*markov_args))
    return _apply


def markov_ratio_alias(coords: "TrajectoryCoordinates", t: int) -> ModelIdentity:
    """``ρ_t(a_t, H_s(t)) = ρ_t(a_t, s_t)`` a.s. in M2 (the Markov behaviour policy)."""
    if t < 1:
        raise ValueError("at stage 0 the history is the initial state; nothing to rename")
    a, s, hist = coords.action(t), coords.state(t), coords.state_history(t)
    full = (a.star(),) + _stars(hist)
    markov = (a.star(), s.star())
    return ModelIdentity.custom(
        fn=_rename(f"rho_{t}", full, markov),
        description=f"M2: ρ_{t}({a.name}, {_names(hist)}) = ρ_{t}({a.name}, {s.name})",
        assumptions=(
            f"Markov model M2 ({M2_SOURCE}: \"we restrict to policies that depend only on "
            f"the recent state, πt(at | H_st) = πt(at | st)\"): ρ_{t}({a.name}, "
            f"{_names(hist)}) = π^e({a.name} | {s.name}) / π^b_{t}({a.name} | "
            f"{_names(hist)}) = ρ_{t}({a.name}, {s.name}) almost surely",),
        equality=EqualityKind.ALMOST_SURE,
        model="M2",
    )


def markov_regression_alias(coords: "TrajectoryCoordinates", t: int) -> ModelIdentity:
    """``Q_t(H_a(t)) = Q_t(s_t, a_t)`` a.s. in M2 (Markov transitions and emission)."""
    if t < 1:
        raise ValueError("at stage 0 the action history is (s_0, a_0); nothing to rename")
    name = regression_name(coords, t)
    a, s, hist = coords.action(t), coords.state(t), coords.action_history(t)
    T = coords.horizon - 1
    what = (f"E_P[{coords.reward.name} | {_names(hist)}]" if t == T
            else f"E_P[{value_name(t + 1)} | {_names(hist)}]")
    return ModelIdentity.custom(
        fn=_rename(name, _stars(hist), (s.star(), a.star())),
        description=f"M2: {name}({_names(hist)}) = {name}({s.name}, {a.name})",
        assumptions=(
            f"Markov model M2 ({M2_SOURCE}: \"transitions and emissions depend only on "
            f"the recent state and action\"): {name}({_names(hist)}) = {what} = "
            f"{name}({s.name}, {a.name}) almost surely",),
        equality=EqualityKind.ALMOST_SURE,
        model="M2",
    )


def markov_value_alias(coords: "TrajectoryCoordinates", t: int) -> ModelIdentity:
    """``V_t(H_s(t)) = V_t(s_t)`` a.s. in M2 (and ``π^e(a | s)`` Markov, as printed)."""
    if t < 1:
        raise ValueError("at stage 0 the state history is s_0; nothing to rename")
    name = value_name(t)
    s, hist = coords.state(t), coords.state_history(t)
    return ModelIdentity.custom(
        fn=_rename(name, _stars(hist), (s.star(),)),
        description=f"M2: {name}({_names(hist)}) = {name}({s.name})",
        assumptions=(
            f"Markov model M2 ({M2_SOURCE}) with the Markov evaluation policy π^e(a | s): "
            f"{name}({_names(hist)}) = E_{{π^e}}[{regression_name(coords, t)} | "
            f"{_names(hist)}] = {name}({s.name}) almost surely",),
        equality=EqualityKind.ALMOST_SURE,
        model="M2",
    )


def markov_bundle(coords: "TrajectoryCoordinates") -> List[ModelIdentity]:
    """The Markov readings for every stage ``t ≥ 1``: ratio, regression, value."""
    out: List[ModelIdentity] = []
    for t in range(1, coords.horizon):
        out.append(markov_ratio_alias(coords, t))
        out.append(markov_regression_alias(coords, t))
        out.append(markov_value_alias(coords, t))
    return out
