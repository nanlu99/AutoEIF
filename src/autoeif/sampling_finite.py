"""Exact, bounded conditional-centering checks for finite history tables.

The experiment law is p(X) pi_t(A | history, X) q(Y | X, A), with
p and q extracted from the supplied population, and pi re-executed from the
declared tables at every history. PASS concerns this experiment only. It is
neither a proof of the declared sampling assumptions nor an efficiency or
inference verdict. No candidate EIF is substituted into the derivation path.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .bundle import spec_record
from .numeric import DiscreteLaw
from .sampling_finite_contract import (
    FiniteHistoryContract,
    FiniteHistoryContractError,
    FiniteHistoryResourceLimit,
    History,
    compile_finite_history_contract,
)
from .spec import ProblemSpec, SpecError
from .target import TargetError, _rational


class FiniteHistoryEvaluationError(FiniteHistoryContractError):
    """UNSUPPORTED population input, not a failed mathematical check."""

    status = "UNSUPPORTED"


@dataclass(frozen=True)
class ContextMoment:
    """Conditional moments given both the past and current context.

    These means need not vanish: the centering claim conditions on the past
    BEFORE the next context is revealed.
    """

    x: Fraction
    probability: Fraction
    increment_mean: Fraction
    second_moment: Fraction


@dataclass(frozen=True)
class PreContextNode:
    round: int
    history: History
    reach_probability: Fraction
    increment_mean: Fraction
    second_moment: Fraction
    context_moments: tuple[ContextMoment, ...]


@dataclass(frozen=True)
class FiniteHistoryEvaluation:
    """Detached exact evidence for one source/design/population triple.

    Identity hashes are SHA-256 digests of canonical JSON.
    Source identity uses bundle.spec_record; the source revision and public
    replay/acceptance envelope remain the caller's responsibility.
    """

    status: str
    target: Fraction
    nodes: tuple[PreContextNode, ...]
    terminal_leaves: int
    declared_terminal_leaves: int
    source_spec_json: str
    source_spec_sha256: str
    sampling_design_json: str
    sampling_design_sha256: str
    law_json: str
    law_sha256: str
    conditional_centering: bool

    @property
    def conditional_centering_established(self) -> bool:
        return self.conditional_centering

    @property
    def design_validity_established(self) -> bool:
        return False

    @property
    def sequential_efficiency_established(self) -> bool:
        return False

    @property
    def clt_established(self) -> bool:
        return False

    @property
    def ci_validity_established(self) -> bool:
        return False

    @property
    def confidence_interval_validity_established(self) -> bool:
        return False

    @property
    def ok(self) -> bool:
        return self.status == "PASS"

    def to_dict(self) -> dict[str, Any]:
        """Return detached JSON-compatible evidence; all numbers stay exact."""
        return {
            "status": self.status, "target": str(self.target),
            "terminal_leaves": self.terminal_leaves,
            "declared_terminal_leaves": self.declared_terminal_leaves,
            "source_spec": json.loads(self.source_spec_json),
            "source_spec_sha256": self.source_spec_sha256,
            "sampling_design": json.loads(self.sampling_design_json),
            "sampling_design_sha256": self.sampling_design_sha256,
            "law": json.loads(self.law_json), "law_sha256": self.law_sha256,
            "conditional_centering_established": self.conditional_centering,
            "design_validity_established": False,
            "sequential_efficiency_established": False,
            "clt_established": False, "ci_validity_established": False,
            "confidence_interval_validity_established": False,
            "scope": "exact conditional centering given past, for this finite experiment law",
            "nodes": [{
                "round": node.round,
                "history": [[str(v) for v in triple] for triple in node.history],
                "reach_probability": str(node.reach_probability),
                "increment_mean": str(node.increment_mean),
                "second_moment": str(node.second_moment),
                "context_moments": [{
                    "x": str(item.x), "probability": str(item.probability),
                    "increment_mean": str(item.increment_mean),
                    "second_moment": str(item.second_moment),
                } for item in node.context_moments],
            } for node in self.nodes],
        }


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _exact(value: Any, path: str) -> Fraction:
    if type(value) not in (int, Fraction):
        raise FiniteHistoryEvaluationError(f"{path}: exact Fraction or integer required; no floats/bools")
    return Fraction(value)


def _population(law: DiscreteLaw, contract: FiniteHistoryContract):
    """Validate rather than trusting DiscreteLaw's normalization-only check."""
    if not isinstance(law, DiscreteLaw):
        raise FiniteHistoryEvaluationError("population must be a DiscreteLaw")
    roles = (contract.roles.context, contract.roles.action, contract.roles.outcome)
    if (type(law.coords) is not tuple or len(law.coords) != 3
            or any(type(c) is not str for c in law.coords)
            or len(set(law.coords)) != 3 or set(law.coords) != set(roles)):
        raise FiniteHistoryEvaluationError("population coordinates must be the three distinct declared roles")
    if (type(law.support) is not tuple or type(law.probs) is not tuple
            or not law.support or len(law.support) != len(law.probs)):
        raise FiniteHistoryEvaluationError("population requires nonempty immutable support/probability tuples of equal length")
    if type(law.label) is not str:
        raise FiniteHistoryEvaluationError("population label must be text")
    indices = tuple(law.coords.index(c) for c in roles)
    levels = (contract.levels.context, contract.levels.action, contract.levels.outcome)
    atoms, masses, seen = [], [], set()
    for i, (point, mass) in enumerate(zip(law.support, law.probs)):
        if type(point) is not tuple or len(point) != 3:
            raise FiniteHistoryEvaluationError(f"population.support[{i}]: atom arity must match coordinates")
        exact = tuple(_exact(v, f"population.support[{i}][{j}]") for j, v in enumerate(point))
        if exact in seen:
            raise FiniteHistoryEvaluationError(f"population.support[{i}]: duplicate atom")
        seen.add(exact)
        atom = tuple(exact[j] for j in indices)
        if any(v not in allowed for v, allowed in zip(atom, levels)):
            raise FiniteHistoryEvaluationError(f"population.support[{i}]: undeclared level")
        p = _exact(mass, f"population.probs[{i}]")
        if p < 0:
            raise FiniteHistoryEvaluationError(f"population.probs[{i}]: negative probability")
        atoms.append(atom)
        masses.append(p)
    if sum(masses, Fraction(0)) != 1:
        raise FiniteHistoryEvaluationError("population probabilities must sum to exactly one")
    px = {x: Fraction(0) for x in contract.levels.context}
    pxa = {(x, a): Fraction(0) for x in contract.levels.context for a in contract.levels.action}
    joint = dict(zip(atoms, masses))
    for (x, a, _), p in zip(atoms, masses):
        px[x] += p
        pxa[x, a] += p
    q = {}
    for x in contract.levels.context:
        if not px[x]:
            continue
        for a in contract.levels.action:
            if not pxa[x, a]:
                raise FiniteHistoryEvaluationError(
                    f"outcome conditional unsupported at reachable context x={x}, action a={a}: "
                    "population P(X=x,A=a)=0; exploratory design requires an identified q(Y|x,a)")
            for y in contract.levels.outcome:
                q[x, a, y] = joint.get((x, a, y), Fraction(0)) / pxa[x, a]
    record = {"coords": list(law.coords),
              "support": [[str(_exact(v, "atom")) for v in pt] for pt in law.support],
              "probs": [str(p) for p in masses], "label": law.label}
    return px, q, _canonical(record)


def evaluate_finite_history(
        spec: ProblemSpec, law: DiscreteLaw, *, max_leaves: int = 4096,
) -> FiniteHistoryEvaluation:
    """Check E[D_t | complete past]=0 at every positive-probability node.

    D_t = sum_a eta(a|X)mhat_t(past,X,a)
          + eta(A|X)/pi_t(A|past,X)*(Y-mhat_t(past,X,A)) - Psi.

    Psi is the fixed-policy population value, computed from p(X), q(Y|X,A)
    and the explicit eta table. Arbitrarily incorrect past-only mhat values
    are valid. Population observational action masses identify q, but are
    never substituted for the experimental pi. Unsupported contracts/laws
    raise precise errors; FiniteHistoryResourceLimit remains separate from
    mathematical FAIL. All declared leaves are budgeted before enumeration.
    """
    contract = compile_finite_history_contract(spec, max_leaves=max_leaves)
    px, q, law_json = _population(law, contract)
    eta = contract.target_table()  # numeric_policy.Table ordering: (action, state)
    target = sum((px[x] * eta[a, x] * y * q[x, a, y]
                  for x in contract.levels.context if px[x]
                  for a in contract.levels.action for y in contract.levels.outcome), Fraction(0))
    behavior = {(row.round, row.history, row.x): row.probabilities for row in contract.behavior}
    nuisance = {(row.round, row.history): {(v.x, v.a): v.value for v in row.values}
                for row in contract.nuisance}
    frontier: list[tuple[History, Fraction]] = [((), Fraction(1))]
    nodes = []
    for t in range(1, contract.horizon + 1):
        following = []
        for history, reach in frontier:
            estimates = nuisance[t, history]
            context_moments = []
            mean, second = Fraction(0), Fraction(0)
            for x in contract.levels.context:
                if not px[x]:
                    continue
                augmentation = sum((eta[a, x] * estimates[x, a]
                                    for a in contract.levels.action), Fraction(0))
                cx_mean, cx_second = Fraction(0), Fraction(0)
                probabilities = behavior[t, history, x]
                for a, pi in zip(contract.levels.action, probabilities):
                    for y in contract.levels.outcome:
                        weight = pi * q[x, a, y]
                        if not weight:
                            continue
                        increment = augmentation + eta[a, x] / pi * (y - estimates[x, a]) - target
                        cx_mean += weight * increment
                        cx_second += weight * increment * increment
                        following.append((history + ((x, a, y),), reach * px[x] * weight))
                context_moments.append(ContextMoment(x, px[x], cx_mean, cx_second))
                mean += px[x] * cx_mean
                second += px[x] * cx_second
            nodes.append(PreContextNode(t, history, reach, mean, second, tuple(context_moments)))
        frontier = following
    centered = all(node.increment_mean == 0 for node in nodes)
    source_json = _canonical(spec_record(spec, typed_stages=True))
    design_json = _canonical(contract.to_dict())
    return FiniteHistoryEvaluation(
        "PASS" if centered else "FAIL", target, tuple(nodes), len(frontier), contract.terminal_leaves,
        source_json, _digest(source_json), design_json, _digest(design_json), law_json, _digest(law_json),
        centered)


def _replay_json(value: Any) -> None:
    """Bound plain decoded JSON before serializing or parsing its contents."""
    pending = [(value, 0)]
    items, text_size = 0, 0
    while pending:
        child, depth = pending.pop()
        items += 1
        if depth > 32 or items > 1_000_000:
            raise FiniteHistoryResourceLimit("finite-history replay metadata resource limit: depth/items")
        if type(child) is dict:
            if any(type(key) is not str for key in child):
                raise FiniteHistoryEvaluationError("replay JSON object keys must be plain strings")
            text_size += sum(len(key) for key in child)
            if len(child) + len(pending) + items > 1_000_000:
                raise FiniteHistoryResourceLimit("finite-history replay metadata resource limit: items")
            pending.extend((entry, depth + 1) for entry in child.values())
        elif type(child) is list:
            if len(child) + len(pending) + items > 1_000_000:
                raise FiniteHistoryResourceLimit("finite-history replay metadata resource limit: items")
            pending.extend((entry, depth + 1) for entry in child)
        elif type(child) is str:
            text_size += len(child)
        elif type(child) is int:
            if abs(child) >= 10**128:
                raise FiniteHistoryEvaluationError("replay JSON integer exceeds the 128-digit rational limit")
        elif type(child) is float:
            # The design record permits finite opaque provenance metadata. Mathematical
            # probabilities/tables still pass their separate exact grammars;
            # copied moments must match complete recomputation as JSON.
            if not math.isfinite(child):
                raise FiniteHistoryEvaluationError("replay JSON nonfinite numbers are forbidden")
        elif child is not None and type(child) is not bool:
            raise FiniteHistoryEvaluationError("replay requires plain JSON data")
        if text_size > 16 * 1024 * 1024:
            raise FiniteHistoryResourceLimit("finite-history replay metadata resource limit: text exceeds 16 MiB")


def _replay_object(value: Any, keys: set[str], path: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise FiniteHistoryEvaluationError(f"{path}: expected a plain JSON object")
    if set(value) != keys:
        raise FiniteHistoryEvaluationError(
            f"{path}: missing fields {sorted(keys - set(value))}; unknown fields {sorted(set(value) - keys)}")
    return value


def _replay_exact(value: Any, path: str) -> Fraction:
    if type(value) is not str:
        raise FiniteHistoryEvaluationError(f"{path}: expected a canonical exact rational string")
    try:
        exact = _rational(value)
    except TargetError as exc:
        raise FiniteHistoryEvaluationError(f"{path}: {exc}") from exc
    if str(exact) != value:
        raise FiniteHistoryEvaluationError(f"{path}: noncanonical exact rational string")
    return exact


def replay_finite_history(
        report: dict, *, max_leaves: int = 4096,
) -> FiniteHistoryEvaluation:
    """Recompute complete exact evidence from a saved source and population.

    Accepts plain decoded JSON only, with depth <=32, <=1,000,000 values and
    <=16 MiB total text/key characters; larger metadata is an engineering
    resource limitation. Input population rationals reuse the bounded 128-digit
    grammar. Saved derived moments are never parsed or trusted: full canonical
    JSON must equal a fresh evaluation, distinguishing booleans from integers.
    Hashes check internal consistency, not the writer's identity. This does not
    establish an EIF, efficiency, a CLT, or valid confidence intervals.
    """
    if type(max_leaves) is not int or max_leaves < 1:
        raise FiniteHistoryEvaluationError("max_leaves: expected a positive integer")
    _replay_json(report)
    saved = _replay_object(report, {
        "status", "target", "terminal_leaves", "declared_terminal_leaves", "source_spec",
        "source_spec_sha256", "sampling_design", "sampling_design_sha256", "law", "law_sha256",
        "conditional_centering_established", "design_validity_established",
        "sequential_efficiency_established", "clt_established", "ci_validity_established",
        "confidence_interval_validity_established", "scope", "nodes",
    }, "finite-history report")
    for field, hash_field in (("source_spec", "source_spec_sha256"),
                              ("sampling_design", "sampling_design_sha256"), ("law", "law_sha256")):
        digest = saved[hash_field]
        if (type(digest) is not str or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise FiniteHistoryEvaluationError(f"{hash_field}: expected a lowercase SHA256 digest")
        if _digest(_canonical(saved[field])) != digest:
            raise FiniteHistoryEvaluationError(f"{field}: identity hash mismatch")
    try:
        source = ProblemSpec.from_dict(saved["source_spec"])
        source.validate()
    except (SpecError, TypeError, ValueError, KeyError, AttributeError) as exc:
        raise FiniteHistoryEvaluationError(f"replay source specification is invalid: {exc}") from exc
    if _canonical(spec_record(source, typed_stages=True)) != _canonical(saved["source_spec"]):
        raise FiniteHistoryEvaluationError("replay source specification is noncanonical or loses typed source data")
    # Preflight declared work before population decoding or history evaluation.
    contract = compile_finite_history_contract(source, max_leaves=max_leaves)
    if _canonical(contract.to_dict()) != _canonical(saved["sampling_design"]):
        raise FiniteHistoryEvaluationError("replay sampling design disagrees with the source specification")
    row = _replay_object(saved["law"], {"coords", "support", "probs", "label"}, "replay law")
    if (type(row["coords"]) is not list or type(row["support"]) is not list
            or type(row["probs"]) is not list or type(row["label"]) is not str):
        raise FiniteHistoryEvaluationError("replay law requires coordinate/support/probability arrays and a text label")
    cells = len(contract.levels.context) * len(contract.levels.action) * len(contract.levels.outcome)
    if len(row["support"]) > cells or len(row["probs"]) > cells:
        raise FiniteHistoryEvaluationError("replay law has more atoms than the declared distinct finite cells")
    points = []
    for i, point in enumerate(row["support"]):
        if type(point) is not list or len(point) != 3:
            raise FiniteHistoryEvaluationError(f"replay law.support[{i}]: expected an arity-three JSON array")
        points.append(tuple(_replay_exact(v, f"replay law.support[{i}][{j}]") for j, v in enumerate(point)))
    probabilities = tuple(_replay_exact(p, f"replay law.probs[{i}]") for i, p in enumerate(row["probs"]))
    try:
        law = DiscreteLaw(tuple(row["coords"]), tuple(points), probabilities, row["label"])
    except (ValueError, TypeError) as exc:
        raise FiniteHistoryEvaluationError(f"replay population is invalid: {exc}") from exc
    fresh = evaluate_finite_history(source, law, max_leaves=max_leaves)
    if _canonical(fresh.to_dict()) != _canonical(saved):
        raise FiniteHistoryEvaluationError("saved finite-history report disagrees with complete fresh evaluation")
    return fresh
