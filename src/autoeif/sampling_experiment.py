"""Bounded exact information geometry for the declared shared-kernel experiment.

This adapter concerns only the finite, full-support model compiled from the declared design:
L(h) = product_t p(x_t) pi_t(a_t | h_<t,x_t) q(y_t | x_t,a_t).
The unknown p and q are SHARED across rounds. The policy, target policy and
deterministic horizon stay fixed along every path; observational action masses
only identify q. No estimator, asymptotic efficiency, QMD, CLT or interval is
certified here. Numerical exact checks are not Lean proofs.

Finite-model justification (conditional on the declared experiment): at an
interior finite simplex, derivatives of all differentiable normalized paths
are p*u and q*v with E_p u=0 and E_q[v|x,a]=0. Conversely each such pair has
the legal two-sided path p*(1+e*u), q*(1+e*v) locally. Reference-cell contrasts
span each of these centered spaces. Differentiating the finite likelihood
product gives S=sum_t(u(X_t)+v(X_t,A_t,Y_t)); pi has no derivative. Thus the
reported score span is the complete tangent of this particular finite model.
Its increments are martingale differences. Positive p, q and exploration make
the first-round variance positive for every nonzero (u,v), so the score map is
injective. Differentiating the original fixed-policy mean gives a linear
action d. The unique solution of G*beta=d therefore supplies the centered
Riesz representer in this score span; any other representer differs by an
orthogonal vector and has at least its variance. The implementation checks
rank and every pairing exactly rather than treating this argument as a
formal certificate or establishing the sampling assumptions from data.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from typing import Any

from .bundle import spec_record
from .numeric import DiscreteLaw
from .numeric_policy import Dual, psi_policy_value
from .projection import _solve_exact, inner, mean
from .sampling_finite import (
    FiniteHistoryEvaluationError,
    _canonical,
    _digest,
    _population,
    _replay_exact,
    _replay_json,
    _replay_object,
)
from .sampling_finite_contract import (
    FiniteHistoryResourceLimit,
    History,
    compile_finite_history_contract,
)
from .spec import ProblemSpec, SpecError


class FiniteExperimentError(FiniteHistoryEvaluationError):
    """Unsupported finite experiment or inconsistent replay, not nonidentification."""


@dataclass(frozen=True)
class FiniteExperimentBudget:
    """Explicit engineering caps, independent of scientific support."""

    max_leaves: int
    max_basis: int = 64
    max_gram_work: int = 1_000_000

    def validate(self) -> None:
        for field in ("max_leaves", "max_basis", "max_gram_work"):
            if type(getattr(self, field)) is not int or getattr(self, field) < 1:
                raise FiniteExperimentError(f"budget.{field}: expected a positive integer")


@dataclass(frozen=True)
class ExperimentDirection:
    """One reference-cell contrast; arrays follow declared cell ordering."""

    kind: str
    cell: tuple[Fraction, ...]
    reference: Fraction
    u: tuple[Fraction, ...]
    v: tuple[Fraction, ...]
    local_radius: Fraction
    target_action: Fraction


@dataclass(frozen=True)
class ExperimentTrajectory:
    history: History
    probability: Fraction
    scores: tuple[Fraction, ...]
    candidate: Fraction


@dataclass(frozen=True)
class FiniteExperimentEvaluation:
    """Immutable exact finite-instance evidence, not an inference certificate."""

    status: str
    target: Fraction
    basis: tuple[ExperimentDirection, ...]
    trajectories: tuple[ExperimentTrajectory, ...]
    gram: tuple[tuple[Fraction, ...], ...]
    coefficients: tuple[Fraction, ...]
    rank: int
    candidate_mean: Fraction
    variance: Fraction
    pairing_residuals: tuple[Fraction, ...]
    source_spec_json: str
    sampling_design_json: str
    law_json: str
    kernels_json: str
    execution_budget: FiniteExperimentBudget

    @property
    def ok(self) -> bool:
        return self.status == "PASS"

    @property
    def finite_experiment_representation_established(self) -> bool:
        return self.ok

    @property
    def sequential_efficiency_established(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        records = {"source_spec": json.loads(self.source_spec_json),
                   "sampling_design": json.loads(self.sampling_design_json),
                   "law": json.loads(self.law_json),
                   "shared_kernels": json.loads(self.kernels_json)}
        return {
            "schema": "finite_shared_kernel_experiment_v1", "status": self.status,
            "execution_budget": {field: getattr(self.execution_budget, field)
                                 for field in ("max_leaves", "max_basis", "max_gram_work")},
            "resource_policy": "recorded caps must cover actual work; replay enforces caller caps independently, allows different adequate caps, and returns caller-budget provenance",
            **records,
            **{key + "_sha256": _digest(_canonical(value)) for key, value in records.items()},
            "model": "full-support shared p(X), q(Y|X,A); fixed known predictable policy",
            "likelihood": "product_t p(x_t)*pi_t(a_t|history,x_t)*q(y_t|x_t,a_t)",
            "score": "sum_t (u(x_t)+v(x_t,a_t,y_t)); no policy score",
            "target_binding": "source one-stage trajectory_policy_value; fixed eta; numeric_policy.psi_policy_value",
            "target_definition": "sum_x p(x) sum_a eta(a|x) sum_y q(y|x,a)*y; one-stage source recursion reduces exactly to this mean",
            "target": str(self.target),
            "path": "p_e=p*(1+e*u), q_e=q*(1+e*v), abs(e)<local_radius; eta/pi/horizon fixed",
            "basis_order": "context nonreference cells, then context/action/outcome nonreference cells; declared level order",
            "basis": [{"kind": b.kind, "cell": list(map(str, b.cell)),
                       "reference": str(b.reference), "u": list(map(str, b.u)),
                       "v": list(map(str, b.v)), "local_radius": str(b.local_radius),
                       "target_action": str(b.target_action)} for b in self.basis],
            "nominal_dimension": len(self.basis), "rank": self.rank,
            "identification": "full_rank" if self.rank == len(self.basis) else "rank_deficient",
            "redundancy": "none" if self.rank == len(self.basis) else "unsupported",
            "gram": [list(map(str, row)) for row in self.gram],
            "coefficients": list(map(str, self.coefficients)),
            "candidate_mean": str(self.candidate_mean), "variance": str(self.variance),
            "pairing_residuals": list(map(str, self.pairing_residuals)),
            "trajectories": [{"history": [list(map(str, triple)) for triple in t.history],
                              "probability": str(t.probability),
                              "scores": list(map(str, t.scores)),
                              "candidate": str(t.candidate)} for t in self.trajectories],
            "finite_experiment_representation_established": self.ok,
            # The finite-model argument in the module docstring is separate from
            # these exact computations; no universal/formal efficiency upgrade.
            "finite_experiment_canonical_gradient_established": False,
            "design_validity_established": False, "sequential_efficiency_established": False,
            "universal_geometry_established": False, "formally_verified": False,
            "qmd_established": False, "clt_established": False,
            "ci_validity_established": False, "compiled_dependencies_authenticated": False,
            "scope": "exact full-basis finite-experiment score/target/Gram representation checks; finite-model spanning argument is not a formal certificate",
        }


def _rank(matrix: list[list[Fraction]]) -> int:
    """Exact elimination to expose redundancy before the Gram solver runs."""
    rows = [row[:] for row in matrix]
    rank = 0
    for col in range(len(rows)):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][col]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        value = rows[rank][col]
        rows[rank] = [v / value for v in rows[rank]]
        for i in range(rank + 1, len(rows)):
            scale = rows[i][col]
            rows[i] = [v - scale * w for v, w in zip(rows[i], rows[rank])]
        rank += 1
    return rank


def evaluate_finite_experiment(
        spec: ProblemSpec, law: DiscreteLaw, *, budget: FiniteExperimentBudget,
) -> FiniteExperimentEvaluation:
    """Construct complete shared-kernel scores, original-target action and G beta=d.

    No supplied/expected EIF is an input or runtime oracle. The finite-history nuisance tables
    remain source-bound but do not enter this experiment's likelihood/tangent.
    Zero-support kernels and restricted population models are explicitly outside
    this adapter. Resource refusals are engineering limits, not math verdicts.
    """
    if not isinstance(budget, FiniteExperimentBudget):
        raise FiniteExperimentError("an explicit FiniteExperimentBudget is required")
    budget.validate()
    contract = compile_finite_history_contract(spec, max_leaves=budget.max_leaves)
    if spec.model.kind != "nonparametric":
        raise FiniteExperimentError("shared-kernel adapter requires nonparametric population kernels; restricted models unsupported")
    if spec.model.assumptions or spec.model.structured_assumptions:
        raise FiniteExperimentError("additional population assumptions require a separate legal-path contract; unsupported by this full-simplex adapter")
    xs, actions, ys = (contract.levels.context, contract.levels.action, contract.levels.outcome)
    dimension = len(xs) - 1 + len(xs) * len(actions) * (len(ys) - 1)
    if dimension > budget.max_basis:
        raise FiniteHistoryResourceLimit("finite-experiment engineering resource limit: basis exceeds max_basis")
    if contract.terminal_leaves * max(1, dimension * dimension) > budget.max_gram_work:
        raise FiniteHistoryResourceLimit("finite-experiment engineering resource limit: Gram work exceeds max_gram_work")
    px, q, law_json = _population(law, contract)
    cells = tuple(product(xs, actions, ys))
    if any(px[x] <= 0 for x in xs) or any(q.get(cell, Fraction(0)) <= 0 for cell in cells):
        raise FiniteExperimentError("full-support p(X) and q(Y|X,A) required; zero-support faces unsupported")
    eta = contract.target_table()
    roles = (contract.roles.context, contract.roles.action, contract.roles.outcome)
    # The compiled source has exactly one stage, counting state measure and
    # fixed eta. Its original trajectory recursion is therefore
    # sum_x p(x) sum_a eta(a|x) E[Y|x,a], precisely psi_policy_value's
    # definition (including arbitrary action labels). Equal, fixed assignment
    # below is just a carrier; its conditionals recover exactly q.
    carrier = {cell: px[cell[0]] * q[cell] / len(actions) for cell in cells}
    target = psi_policy_value(carrier, roles, roles, eta).a
    basis = []
    basis_cells: list[tuple[str, tuple[Fraction, ...]]] = [
        ("context", (x,)) for x in xs[:-1]]
    basis_cells.extend(("outcome", (x, a, y)) for x, a, y in product(xs, actions, ys[:-1]))
    for kind, cell in basis_cells:
        u = tuple((Fraction(int(x == cell[0])) - (px[cell[0]] / px[xs[-1]]) * int(x == xs[-1]))
                  if kind == "context" else Fraction(0) for x in xs)
        v = tuple((Fraction(int(c == cell)) - q[cell] / q[cell[0], cell[1], ys[-1]]
                   * int(c == (cell[0], cell[1], ys[-1])))
                  if kind == "outcome" else Fraction(0) for c in cells)
        if sum((px[x] * value for x, value in zip(xs, u)), Fraction(0)):
            raise FiniteExperimentError("internal context score is not centered")
        vd = dict(zip(cells, v))
        if any(sum((q[x, a, y] * vd[x, a, y] for y in ys), Fraction(0)) for x in xs for a in actions):
            raise FiniteExperimentError("internal outcome score is not conditionally centered")
        ud = dict(zip(xs, u))
        differentiated = {c: Dual(mass, mass * (ud[c[0]] + vd[c])) for c, mass in carrier.items()}
        action = psi_policy_value(differentiated, roles, roles, eta).b
        # abs(e)<1/(2 max|score|) ensures each local factor >=1/2.
        radius = Fraction(1, 2) / max(map(abs, u + v))
        basis.append(ExperimentDirection(kind, cell, xs[-1] if kind == "context" else ys[-1],
                                         u, v, radius, action))
    one_round = [{c: b.u[xs.index(c[0])] + b.v[i] for i, c in enumerate(cells)} for b in basis]
    behavior = {(r.round, r.history, r.x): r.probabilities for r in contract.behavior}
    frontier: list[tuple[History, Fraction, tuple[Fraction, ...]]] = [((), Fraction(1), (Fraction(0),) * dimension)]
    for t in range(1, contract.horizon + 1):
        following = []
        for history, reach, scores in frontier:
            for x in xs:
                for a, pi in zip(actions, behavior[t, history, x]):
                    for y in ys:
                        c = (x, a, y)
                        following.append((history + (c,), reach * px[x] * pi * q[c],
                                          tuple(value + direction[c] for value, direction in zip(scores, one_round))))
        frontier = following
    weights = DiscreteLaw(("trajectory_index",), tuple((Fraction(i),) for i in range(len(frontier))),
                          tuple(row[1] for row in frontier), "full shared-kernel experiment")
    score_vectors = [[row[2][i] for row in frontier] for i in range(dimension)]
    if any(mean(weights, vector) for vector in score_vectors):
        raise FiniteExperimentError("internal full experiment score is not centered")
    gram = [[inner(weights, left, right) for right in score_vectors] for left in score_vectors]
    rank = _rank(gram)
    if rank != dimension:
        # Full support/exploration should rule this out. Never let the Gram
        # solver's free-coordinate convention silently choose an inverse.
        raise FiniteExperimentError("rank-deficient shared-kernel score map: redundancy/identification requires a separate contract")
    derivatives = [b.target_action for b in basis]
    beta = _solve_exact(gram, derivatives)
    candidate = [sum((b * score[i] for b, score in zip(beta, score_vectors)), Fraction(0))
                 for i in range(len(frontier))]
    residuals = tuple(inner(weights, candidate, score) - d for score, d in zip(score_vectors, derivatives))
    candidate_mean = mean(weights, candidate)
    variance = inner(weights, candidate, candidate)
    quadratic = sum((beta[i] * gram[i][j] * beta[j] for i in range(dimension) for j in range(dimension)), Fraction(0))
    passed = not candidate_mean and not any(residuals) and variance == quadratic
    kernels = {"context_order": list(map(str, xs)),
               "cell_order": [list(map(str, c)) for c in cells],
               "p": [str(px[x]) for x in xs], "q": [str(q[c]) for c in cells],
               "sharing": "one p and one conditional q reused at every round/history"}
    return FiniteExperimentEvaluation(
        "PASS" if passed else "FAIL", target, tuple(basis),
        tuple(ExperimentTrajectory(h, p, scores, value) for (h, p, scores), value in zip(frontier, candidate)),
        tuple(tuple(row) for row in gram), tuple(beta), rank, candidate_mean, variance, residuals,
        _canonical(spec_record(spec, typed_stages=True)), _canonical(contract.to_dict()), law_json, _canonical(kernels), budget)


def replay_finite_experiment(
        report: dict, *, budget: FiniteExperimentBudget,
) -> FiniteExperimentEvaluation:
    """Recompute all source/model/path/score/action/information/candidate records.

    Budget is caller supplied, never trusted from a report. Hashes are internal
    consistency checks, not authenticated evidence. Saved derived fields are
    compared as canonical JSON, preserving integer/boolean distinctions.
    Different adequate replay caps are allowed; the returned fresh evidence
    records the caller's caps, so its execution_budget may differ from input.
    """
    if not isinstance(budget, FiniteExperimentBudget):
        raise FiniteExperimentError("an explicit FiniteExperimentBudget is required")
    budget.validate()
    _replay_json(report)
    if type(report) is not dict:
        raise FiniteExperimentError("finite-experiment report must be a plain JSON object")
    recorded = _replay_object(report.get("execution_budget"),
                              {"max_leaves", "max_basis", "max_gram_work"}, "execution_budget")
    recorded_budget = FiniteExperimentBudget(**recorded)
    recorded_budget.validate()
    for field in ("source_spec", "sampling_design", "law", "shared_kernels"):
        if field not in report or field + "_sha256" not in report:
            raise FiniteExperimentError(f"missing replay binding: {field}")
        if _digest(_canonical(report[field])) != report[field + "_sha256"]:
            raise FiniteExperimentError(f"{field}: identity hash mismatch")
    try:
        source = ProblemSpec.from_dict(report["source_spec"])
        source.validate()
    except (SpecError, TypeError, ValueError, KeyError, AttributeError) as exc:
        raise FiniteExperimentError(f"replay source specification is invalid: {exc}") from exc
    contract = compile_finite_history_contract(source, max_leaves=budget.max_leaves)
    if _canonical(spec_record(source, typed_stages=True)) != _canonical(report["source_spec"]):
        raise FiniteExperimentError("replay source specification is noncanonical")
    if _canonical(contract.to_dict()) != _canonical(report["sampling_design"]):
        raise FiniteExperimentError("replay design disagrees with source")
    row = _replay_object(report["law"], {"coords", "support", "probs", "label"}, "replay law")
    if (type(row["coords"]) is not list or type(row["support"]) is not list
            or type(row["probs"]) is not list or type(row["label"]) is not str):
        raise FiniteExperimentError("replay law requires plain coordinate/support/probability arrays and text label")
    cells = len(contract.levels.context) * len(contract.levels.action) * len(contract.levels.outcome)
    if len(row["support"]) > cells or len(row["probs"]) > cells:
        raise FiniteExperimentError("replay law exceeds declared finite cells")
    points = []
    for i, point in enumerate(row["support"]):
        if type(point) is not list or len(point) != 3:
            raise FiniteExperimentError("replay law atoms must be arity-three arrays")
        points.append(tuple(_replay_exact(v, f"law.support[{i}]") for v in point))
    probabilities = tuple(_replay_exact(v, "law.probs") for v in row["probs"])
    try:
        law = DiscreteLaw(tuple(row["coords"]), tuple(points), probabilities, row["label"])
    except (ValueError, TypeError) as exc:
        raise FiniteExperimentError(f"invalid replay population: {exc}") from exc
    fresh = evaluate_finite_experiment(source, law, budget=budget)
    dimension = len(fresh.basis)
    if (contract.horizon > recorded_budget.max_leaves
            or contract.terminal_leaves > recorded_budget.max_leaves
            or dimension > recorded_budget.max_basis
            or contract.terminal_leaves * max(1, dimension * dimension) > recorded_budget.max_gram_work):
        raise FiniteExperimentError("recorded execution_budget cannot cover the reported experiment work")
    comparable = fresh.to_dict()
    comparable["execution_budget"] = recorded
    if _canonical(comparable) != _canonical(report):
        raise FiniteExperimentError("saved finite-experiment report disagrees with complete fresh evaluation")
    return fresh
