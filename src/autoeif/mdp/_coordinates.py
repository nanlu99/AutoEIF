"""Explicit stage and coordinate metadata for a finite-horizon trajectory.

The MDP add-on's rewriting rules are stage-generic: they find their objects by this
explicit record, not by literal names or a ``horizon == 2`` test. The rules
(:mod:`._identities.stagewise`) read the stage structure from THIS record: which
coordinate is the state and the action of stage ``t``, which is the reward, and how
the joint density lays its arguments out. Nothing here is inferred from a name.

The positional contract
-----------------------
The Gâteaux engine and the expectation recogniser
(``identities.expectation_recognition``) read the joint density
``f(...)`` POSITIONALLY against the coordinates' registration order. A trajectory
whose joint density is laid out in a different order from the registry is
differentiated against the wrong coordinates. :meth:`TrajectoryCoordinates
.check_registry` states that contract and refuses a violation with both orders,
instead of letting a derivation or a rewrite run on a corrupted derivative.

Any other registration order would pair the joint density's arguments with the wrong
coordinates from two stages on, so the builder registers in trajectory order
(``_estimand._trajectory_rvs``) and checks this contract when it builds (:func:`autoeif.mdp.mdp_dr_ope_model`); the rules check
it again when they are generated (``_identities.stagewise.checked_coordinates``).
A registry laid out otherwise -- coordinates registered earlier in another order,
or a coordinate that is not the trajectory's -- is refused loudly with both orders.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from ..dsl import RV

__all__ = ["CoordinateContractError", "StageCoordinates", "TrajectoryCoordinates"]


class CoordinateContractError(ValueError):
    """The trajectory's coordinates violate a contract the derivation relies on; the
    message says which and why."""


@dataclass(frozen=True)
class StageCoordinates:
    """One decision stage: its state and its action."""

    index: int
    state: RV
    action: RV


@dataclass(frozen=True)
class TrajectoryCoordinates:
    """The stages, the terminal reward and the joint density's argument order."""

    stages: Tuple[StageCoordinates, ...]
    reward: RV
    joint_order: Tuple[str, ...]

    @classmethod
    def from_lists(cls, S_list: Sequence[RV], A_list: Sequence[RV], R: RV,
                   joint_order: Optional[Sequence[str]] = None) -> "TrajectoryCoordinates":
        """Stages ``(S_t, A_t)`` in order; the joint order defaults to the
        trajectory order ``(S_0, A_0, …, S_{H-1}, A_{H-1}, R)``."""
        if len(S_list) != len(A_list) or not S_list:
            raise ValueError("a trajectory needs one state and one action per stage")
        stages = tuple(StageCoordinates(t, S, A) for t, (S, A) in enumerate(zip(S_list, A_list)))
        if joint_order is None:
            joint_order = tuple(n for st in stages for n in (st.state.name, st.action.name)) \
                + (R.name,)
        names = [st.state.name for st in stages] + [st.action.name for st in stages] + [R.name]
        if len(set(names)) != len(names):
            raise ValueError(f"the trajectory's coordinates are not distinct: {names}")
        if sorted(joint_order) != sorted(names):
            raise ValueError(f"the joint order {list(joint_order)} is not a permutation of "
                             f"the trajectory's coordinates {names}")
        return cls(stages=stages, reward=R, joint_order=tuple(joint_order))

    @property
    def horizon(self) -> int:
        return len(self.stages)

    def state(self, t: int) -> RV:
        return self.stages[t].state

    def action(self, t: int) -> RV:
        return self.stages[t].action

    def state_history(self, t: int) -> Tuple[RV, ...]:
        """``H_s(t) = (S_0, A_0, …, A_{t-1}, S_t)``."""
        out = []
        for k in range(t + 1):
            out.append(self.stages[k].state)
            if k < t:
                out.append(self.stages[k].action)
        return tuple(out)

    def action_history(self, t: int) -> Tuple[RV, ...]:
        """``H_a(t) = (S_0, A_0, …, S_t, A_t)``."""
        return self.state_history(t) + (self.stages[t].action,)

    def all_coordinates(self) -> Tuple[RV, ...]:
        """``(S_0, A_0, …, S_{H-1}, A_{H-1}, R)``: every coordinate once."""
        return tuple(rv for st in self.stages for rv in (st.state, st.action)) + (self.reward,)

    def history_factors(self) -> tuple:
        """Kallus and Uehara's non-Markov model M1 (JMLR p. 4) as a factorisation: the
        chain in trajectory order, every factor reading the WHOLE history before it."""
        from ..model_compiler import Factor

        order = self.joint_order
        return tuple(Factor(c, tuple(order[:j])) for j, c in enumerate(order))

    def markov_factors(self) -> tuple:
        """Kallus and Uehara's Markov model M2 (JMLR p. 3) as a factorisation,
        GENERATED from the stage record: ``p(s_0) Π_t π^b_t(a_t | s_t)
        Π_t p(s_{t+1} | s_t, a_t) · p(R | s_T, a_T)`` -- each factor names its parents,
        so every factor after ``p(a_0 | s_0)`` and ``p(s_1 | s_0, a_0)`` declares a
        conditional independence."""
        from ..model_compiler import Factor

        out = [Factor(self.state(0).name, ())]
        T = self.horizon - 1
        for t in range(self.horizon):
            s, a = self.state(t).name, self.action(t).name
            out.append(Factor(a, (s,)))
            nxt = self.state(t + 1).name if t < T else self.reward.name
            out.append(Factor(nxt, (s, a)))
        return tuple(out)

    def compile_tangent(self, model: str):
        """The model's tangent space, DERIVED by the factorisation compiler from its
        factorisation (``"M1"``: all of ``L²₀(P)``; ``"M2"``: ``⊕ B(v | pa(v))``)."""
        from ..model_compiler import compile_factorized

        if model == "M1":
            return compile_factorized(self.joint_order, self.history_factors())
        if model == "M2":
            return compile_factorized(self.joint_order, self.markov_factors(),
                                      declared_independence=True)
        raise ValueError(f"no factorisation is encoded for model {model!r}; known: M1, M2")

    def check_registry(self, registered: Sequence[str]) -> None:
        """The positional contract: the registered coordinates, in registration
        order, must be the joint density's arguments in its own order -- and each
        registered coordinate must have the KIND the record declares: a name registered earlier is reused with its earlier kind
        (``symbols.register_rv``), and the kind decides the point mass the engine
        perturbs by (Dirac for a continuous coordinate, Kronecker for a discrete
        one), so a name match alone would not make the derivative this record's."""
        from ..symbols import _REGISTRY

        registered = tuple(registered)
        if registered != self.joint_order:
            raise CoordinateContractError(
                f"density-coordinate contract violated: the derivation reads the joint "
                f"density f({', '.join(self.joint_order)}) POSITIONALLY against the "
                f"registration order of the coordinates, which is "
                f"({', '.join(registered)}); the two orders differ, so the derivative "
                f"would be taken against the wrong coordinates")
        def kind(continuous: bool) -> str:
            return "continuous" if continuous else "discrete"

        wrong = [f"{rv.name} (registered {kind(_REGISTRY[rv.name].continuous)}, declared "
                 f"{kind(rv.continuous)})" for rv in self.all_coordinates()
                 if rv.name in _REGISTRY and _REGISTRY[rv.name].continuous != rv.continuous]
        if wrong:
            raise CoordinateContractError(
                f"density-coordinate contract violated: coordinate kind(s) differ from "
                f"the trajectory record: {', '.join(wrong)}; the kind decides the point "
                f"mass the derivation perturbs by, so the derivative would not be this "
                f"trajectory's")

