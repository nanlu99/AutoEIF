"""Bounded, inspectable selection of proof routes by their obligations.

Planning is not certification. Applicability and derivative requirements come
from the route implementations; no benchmark identity is an input.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..ir import IRNode, candidate_hash
from ..spec import ProblemSpec


@dataclass(frozen=True)
class RouteAttempt:
    name: str
    applicable: bool
    reason: str
    derivative_binding: str


@dataclass(frozen=True)
class RoutePlan:
    selected: Any
    attempts: tuple[RouteAttempt, ...]
    candidate_sha256: str
    budget: int

    def to_dict(self) -> dict[str, Any]:
        return {"selected": self.selected.name if self.selected else None,
                "candidate_sha256": self.candidate_sha256,
                "budget_routes": self.budget,
                "selection": "ordered_existing_theorem_instantiation",
                "certification_established": False,
                "attempts": [{"route": a.name, "applicable": a.applicable,
                              "reason": a.reason, "derivative_binding": a.derivative_binding}
                             for a in self.attempts]}


def plan_routes(spec: ProblemSpec, candidate: IRNode, *, max_routes: int = 64) -> RoutePlan:
    """Try the established short-theorem-first order and record each refusal.

    The full retained derivative binding remains the pipeline's independent
    gate. This planner neither reconstructs it from a candidate nor licenses a
    missing derivative. Selected raw-counting normalization is separately
    reported by the pipeline because it has additional source obligations.
    """
    from .routes import ALL_ROUTES, declared_dag_reason

    if type(max_routes) is not int or not 1 <= max_routes <= 128:
        raise ValueError("max_routes must be an integer in 1..128")
    routes = list(ALL_ROUTES)
    if spec.model.kind == "factorized":
        from .retained_projection_codegen import RetainedChainProjection
        routes.insert(0, RetainedChainProjection())
        # only a factorisation that DECLARES a conditional independence is
        # offered the conditional DAG-block route, after the retained-chain route
        # (which refuses it).
        if declared_dag_reason(spec):
            from .dag_projection_codegen import DAGBlockProjection
            routes.insert(1, DAGBlockProjection())
    attempts = []
    selected = None
    for route in routes[:max_routes]:
        applies = route.applies(spec, candidate)
        attempts.append(RouteAttempt(route.name, bool(applies),
                                     route.description if applies else route.why_not(spec, candidate),
                                     route.derivative_binding))
        if applies:
            selected = route
            break
    if selected is None and len(routes) > max_routes:
        attempts.append(RouteAttempt("resource_budget", False,
                                     "route attempt budget exhausted; no mathematical conclusion", "none"))
    return RoutePlan(selected, tuple(attempts), candidate_hash(candidate), max_routes)
