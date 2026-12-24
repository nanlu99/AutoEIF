"""Compile the finite-history tables carried by the sampling design, without evaluating an experiment.

``finite_history_v1`` lives only inside sampling_design.policy.definition.
Its nuisance array describes past-only estimated values for one experimental
increment check; it is NOT a ProblemSpec field or a requirement that users
declare/guess EIF nuisances to derive their functional. Inputs without it and the design
assessment are unaffected. Compilation proves neither sampling assumptions nor
conditional centering, design validity, efficiency, a CLT or valid inference.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from typing import Any

from .sampling_design import SamplingDesignError
from .spec import ProblemSpec, SpecError
from .target import TargetError, _rational

History = tuple[tuple[Fraction, Fraction, Fraction], ...]


class FiniteHistoryContractError(SamplingDesignError):
    """An unsupported or malformed finite-history contract, not a math verdict."""


class FiniteHistoryResourceLimit(FiniteHistoryContractError):
    """Declared enumeration exceeds an engineering budget, not impossibility."""


@dataclass(frozen=True)
class FiniteHistoryRoles:
    context: str
    action: str
    outcome: str


@dataclass(frozen=True)
class FiniteHistoryLevels:
    context: tuple[Fraction, ...]
    action: tuple[Fraction, ...]
    outcome: tuple[Fraction, ...]


@dataclass(frozen=True)
class TargetPolicyRow:
    x: Fraction
    probabilities: tuple[Fraction, ...]


@dataclass(frozen=True)
class BehaviorRow:
    round: int
    history: History
    x: Fraction
    probabilities: tuple[Fraction, ...]


@dataclass(frozen=True)
class NuisanceValue:
    x: Fraction
    a: Fraction
    value: Fraction


@dataclass(frozen=True)
class NuisanceRow:
    round: int
    history: History
    values: tuple[NuisanceValue, ...]


@dataclass(frozen=True)
class FiniteHistoryContract:
    """Immutable tables in declared order, with detached source declarations.

    Probabilities follow ``levels.action``, never sorted action labels. History
    triples have context/action/outcome order; table-row order is retained.
    ``to_dict`` returns the design record, not a success report.
    Full source/target/law evidence and experiment evaluation belong downstream.
    """

    roles: FiniteHistoryRoles
    levels: FiniteHistoryLevels
    target_policy_id: str
    target_policy: tuple[TargetPolicyRow, ...]
    behavior: tuple[BehaviorRow, ...]
    nuisance: tuple[NuisanceRow, ...]
    horizon: int
    exploration_lower_bound: Fraction
    terminal_leaves: int
    definition_json: str
    sampling_design_json: str

    def to_definition(self) -> dict[str, Any]:
        return json.loads(self.definition_json)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self.sampling_design_json)

    def target_table(self) -> dict[tuple[Fraction, Fraction], Fraction]:
        """A detached copy in numeric_policy.Table's (action, state) order."""
        return {(a, row.x): p for row in self.target_policy
                for a, p in zip(self.levels.action, row.probabilities)}


def _object(value: Any, keys: set[str], path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(type(k) is not str for k in value):
        raise FiniteHistoryContractError(f"{path}: expected an object")
    if set(value) != keys:
        raise FiniteHistoryContractError(
            f"{path}: missing keys {sorted(keys - set(value))}; "
            f"unknown keys {sorted(set(value) - keys)}")
    return value


def _array(value: Any, path: str) -> list:
    if type(value) is not list:
        raise FiniteHistoryContractError(f"{path}: expected an ordered JSON array")
    return value


def _exact(value: Any, path: str) -> Fraction:
    # The bounded exact-rational input grammar (128 digits) of the spec layer,
    # including its rejection of floats, bools and arbitrary text.
    try:
        return _rational(value)
    except TargetError as exc:
        raise FiniteHistoryContractError(f"{path}: {exc}") from exc


def _levels(value: Any, path: str) -> tuple[Fraction, ...]:
    values = tuple(_exact(v, f"{path}[{i}]") for i, v in enumerate(_array(value, path)))
    if not values or len(set(values)) != len(values):
        raise FiniteHistoryContractError(f"{path}: levels must be nonempty and distinct")
    return values


def _probabilities(value: Any, actions: tuple[Fraction, ...], path: str,
                   lower: Fraction = Fraction(0)) -> tuple[Fraction, ...]:
    values = tuple(_exact(v, f"{path}[{i}]") for i, v in enumerate(_array(value, path)))
    if len(values) != len(actions):
        raise FiniteHistoryContractError(f"{path}: probability vector must follow action order")
    if any(p < 0 for p in values) or sum(values, Fraction(0)) != 1:
        raise FiniteHistoryContractError(f"{path}: probabilities must be nonnegative and sum to 1")
    if any(p < lower for p in values):
        raise FiniteHistoryContractError(f"{path}: declared exploration lower bound is violated")
    return values


def _history(row: Mapping[str, Any], levels: FiniteHistoryLevels,
              horizon: int, path: str) -> tuple[int, History]:
    t = row["round"]
    if type(t) is not int or not 1 <= t <= horizon:
        raise FiniteHistoryContractError(f"{path}.round: expected an integer in 1..horizon")
    values = _array(row["history"], f"{path}.history")
    if len(values) != t - 1:
        raise FiniteHistoryContractError(f"{path}.history: exactly round-1 past triples required")
    history = []
    for i, raw in enumerate(values):
        triple = _array(raw, f"{path}.history[{i}]")
        if len(triple) != 3:
            raise FiniteHistoryContractError(f"{path}.history[{i}]: expected [x,a,y]")
        x, a, y = (_exact(v, f"{path}.history[{i}][{j}]") for j, v in enumerate(triple))
        if x not in levels.context or a not in levels.action or y not in levels.outcome:
            raise FiniteHistoryContractError(f"{path}.history[{i}]: undeclared level")
        history.append((x, a, y))
    return t, tuple(history)


def _budget(branches: int, horizon: int, max_leaves: int) -> tuple[int, int]:
    if type(max_leaves) is not int or max_leaves < 1:
        raise FiniteHistoryContractError("max_leaves: expected a positive integer")
    # The prefix-work guard also protects the degenerate one-branch tree,
    # whose terminal count alone would not limit an enormous declared horizon.
    if horizon > max_leaves:
        raise FiniteHistoryResourceLimit("finite-history engineering resource limit: "
                                         "round/prefix work exceeds max_leaves")
    leaves, prefixes = 1, 0
    for _ in range(horizon):
        prefixes += leaves
        if leaves > max_leaves // branches:
            raise FiniteHistoryResourceLimit("finite-history engineering resource limit: "
                                             "terminal leaves exceed max_leaves")
        leaves *= branches
    return leaves, prefixes


def compile_finite_history_contract(
        spec: ProblemSpec, *, max_leaves: int = 4096) -> FiniteHistoryContract:
    """Compile explicit design-carried tables; no target/candidate/history evaluation.

    Every declared history is covered, even if a later population-law input
    gives it zero probability. Initial history is exactly empty. Nuisance data
    are arbitrary finite exact values chosen for an increment check, not truth
    declarations and not a nuisance requirement on the functional compiler.
    Fresh-iid contexts/stable outcome conditionals remain declared assumptions;
    table compilation does not establish their truth from observations.
    """
    if not isinstance(spec, ProblemSpec):
        raise FiniteHistoryContractError("expected a typed ProblemSpec")
    try:
        spec.validate()
    except (SpecError, AttributeError, TypeError, ValueError) as exc:
        raise FiniteHistoryContractError(f"invalid source specification: {exc}") from exc
    design = spec.sampling_design
    if design is None or design.kind not in ("iid", "adaptive"):
        raise FiniteHistoryContractError("an explicit iid/adaptive sampling design is required")
    if design.policy.kind not in ("fixed", "adaptive") or design.policy.predictable is not True:
        raise FiniteHistoryContractError("an explicit predictable fixed/adaptive policy is required")
    if design.propensity.knowledge != "known" or design.propensity.recorded is not True:
        raise FiniteHistoryContractError("propensities must be known and recorded")
    if (design.horizon.kind != "fixed" or design.horizon.value is None
            or design.stopping.kind != "fixed_horizon" or design.stopping.definition is not None):
        raise FiniteHistoryContractError("fixed horizon and unmodified fixed_horizon stopping required")
    if design.stationarity == "nonstationary":
        raise FiniteHistoryContractError("nonstationary declarations are outside the stable regime")
    lower = design.positivity.lower_bound
    if design.positivity.declared is not True or lower is None or lower <= 0:
        raise FiniteHistoryContractError("an explicit positive exploration lower bound is required")
    if design.policy.definition is None:
        raise FiniteHistoryContractError("policy.definition must contain finite_history_v1")
    d = _object(design.policy.definition.to_dict(), {
        "kind", "roles", "levels", "regime", "target_policy", "behavior", "nuisance"},
        "finite_history_v1")
    if d["kind"] != "finite_history_v1":
        raise FiniteHistoryContractError("unsupported policy.definition kind")
    names = _object(d["roles"], {"context", "action", "outcome"}, "roles")
    if any(type(v) is not str or not v for v in names.values()) or len(set(names.values())) != 3:
        raise FiniteHistoryContractError("roles: three distinct source coordinate names required")
    roles = FiniteHistoryRoles(names["context"], names["action"], names["outcome"])
    role_order = (roles.context, roles.action, roles.outcome)
    params = spec.estimand.params
    if (spec.estimand.kind != "trajectory_policy_value"
            or params.get("stages") != (role_order,) or params.get("state_measure") != "counting"
            or set(spec.model.observation) != set(role_order)):
        raise FiniteHistoryContractError("source must be matching one-stage counting trajectory_policy_value")
    if design.reveal_order != role_order:
        raise FiniteHistoryContractError("reveal_order must be context, action, outcome in source roles")
    regime = _object(d["regime"], {"contexts", "outcomes"}, "regime")
    if regime["contexts"] != "fresh_iid" or regime["outcomes"] != "stable_conditional":
        raise FiniteHistoryContractError("regime requires fresh_iid contexts and stable_conditional outcomes")
    raw_levels = _object(d["levels"], {"context", "action", "outcome"}, "levels")
    levels = FiniteHistoryLevels(*(_levels(raw_levels[key], f"levels.{key}")
                                  for key in ("context", "action", "outcome")))
    horizon = design.horizon.value
    leaves, prefix_count = _budget(
        len(levels.context) * len(levels.action) * len(levels.outcome), horizon, max_leaves)
    target = _object(d["target_policy"], {"id", "rows"}, "target_policy")
    if type(target["id"]) is not str or target["id"] != params.get("policy"):
        raise FiniteHistoryContractError("target_policy.id must match the source's fixed policy id")
    target_rows = _array(target["rows"], "target_policy.rows")
    behavior_rows = _array(d["behavior"], "behavior")
    nuisance_rows = _array(d["nuisance"], "nuisance")
    if (len(target_rows) != len(levels.context)
            or len(behavior_rows) != prefix_count * len(levels.context)
            or len(nuisance_rows) != prefix_count):
        raise FiniteHistoryContractError("complete target/behavior/nuisance table coverage required")
    targets, seen_target = [], set()
    for i, raw in enumerate(target_rows):
        path = f"target_policy.rows[{i}]"
        row = _object(raw, {"x", "probabilities"}, path)
        x = _exact(row["x"], path + ".x")
        if x not in levels.context or x in seen_target:
            raise FiniteHistoryContractError(f"{path}: duplicate or undeclared context")
        seen_target.add(x)
        targets.append(TargetPolicyRow(x, _probabilities(row["probabilities"], levels.action, path)))
    triples = tuple(product(levels.context, levels.action, levels.outcome))
    histories = {(t, h) for t in range(1, horizon + 1)
                 for h in product(triples, repeat=t - 1)}
    expected_behavior = {(t, h, x) for t, h in histories for x in levels.context}
    behavior, seen_behavior = [], set()
    fixed_vectors: dict[Fraction, tuple[Fraction, ...]] = {}
    for i, raw in enumerate(behavior_rows):
        path = f"behavior[{i}]"
        row = _object(raw, {"round", "history", "x", "probabilities"}, path)
        t, h = _history(row, levels, horizon, path)
        x = _exact(row["x"], path + ".x")
        key = (t, h, x)
        if key not in expected_behavior or key in seen_behavior:
            raise FiniteHistoryContractError(f"{path}: duplicate or undeclared history/context")
        seen_behavior.add(key)
        vector = _probabilities(row["probabilities"], levels.action, path, lower)
        if design.kind == "iid" or design.policy.kind == "fixed":
            if x in fixed_vectors and fixed_vectors[x] != vector:
                raise FiniteHistoryContractError("iid/fixed policy declarations require history-invariant tables")
            fixed_vectors[x] = vector
        behavior.append(BehaviorRow(t, h, x, vector))
    nuisance, seen_nuisance = [], set()
    value_keys = set(product(levels.context, levels.action))
    for i, raw in enumerate(nuisance_rows):
        path = f"nuisance[{i}]"
        row = _object(raw, {"round", "history", "values"}, path)
        t, h = _history(row, levels, horizon, path)
        if (t, h) not in histories or (t, h) in seen_nuisance:
            raise FiniteHistoryContractError(f"{path}: duplicate or undeclared past history")
        seen_nuisance.add((t, h))
        values = _array(row["values"], path + ".values")
        if len(values) != len(value_keys):
            raise FiniteHistoryContractError(f"{path}: complete nuisance (x,a) values required")
        compiled_values, seen_values = [], set()
        for j, entry in enumerate(values):
            item_path = f"{path}.values[{j}]"
            item = _object(entry, {"x", "a", "value"}, item_path)
            x, a = _exact(item["x"], item_path + ".x"), _exact(item["a"], item_path + ".a")
            if (x, a) not in value_keys or (x, a) in seen_values:
                raise FiniteHistoryContractError(f"{item_path}: duplicate or undeclared (x,a)")
            seen_values.add((x, a))
            compiled_values.append(NuisanceValue(x, a, _exact(item["value"], item_path + ".value")))
        nuisance.append(NuisanceRow(t, h, tuple(compiled_values)))
    # Equal counts + membership + no duplicates prove full coverage, without
    # filling defaults or discarding extra rows. Source list order is retained.
    return FiniteHistoryContract(
        roles, levels, target["id"], tuple(targets), tuple(behavior), tuple(nuisance),
        horizon, lower, leaves, design.policy.definition.canonical_json,
        json.dumps(design.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False))
