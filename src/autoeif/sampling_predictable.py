"""Compositional finite-horizon predictable-design representation checks.

Unknown context/outcome kernels are shared across rounds; assignment mappings
are known, past-measurable, and held fixed as the kernels vary. This module
reuses the complete experiment and legal-score construction. Arithmetic
composition and its chain derivative use SymPy operations (AutoEIF's symbolic
step, not proved in Lean) on native target Nodes.
Exact finite checks are NUMERICALLY_VERIFIED_ONLY, never Lean certificates.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import sympy as sp

from .numeric import DiscreteLaw
from .sampling_experiment import (
    FiniteExperimentBudget,
    FiniteExperimentError,
    FiniteExperimentEvaluation,
    evaluate_finite_experiment,
    replay_finite_experiment,
)
from .sampling_finite import _canonical, _digest, _replay_json
from .sampling_finite_contract import FiniteHistoryResourceLimit, compile_finite_history_contract
from .spec import ProblemSpec
from .target import Node, TargetError, TargetProgram, parse_program
from .target_lower import _check_arithmetic_budget

if TYPE_CHECKING:
    from .formal.finite_score_codegen import FiniteScoreContract
    from .formal.routes import GeneratedArtifact


@dataclass(frozen=True)
class PredictableComponent:
    """Named original fixed-policy mean source; eta may differ by component."""

    name: str
    source: ProblemSpec


@dataclass(frozen=True)
class PredictableFunctional:
    """Arithmetic in source-policy values, with ref Nodes naming components.

    The expression supports const/ref/add/sub/mul/div/integer pow. It is not
    arbitrary executable text. Every source retains its own fixed target eta;
    all sources must describe the same actual experiment p, q, pi and horizon.
    """

    components: tuple[PredictableComponent, ...]
    expression: Node


@dataclass(frozen=True)
class PredictableRieszResult:
    """Algebraic score-space solve relative to independently supplied actions.

    This primitive alone does not authenticate a target derivative or establish
    that a score span is the tangent of a statistical model.
    """

    target_actions: tuple[Fraction, ...]
    coefficients: tuple[Fraction, ...]
    candidate: tuple[Fraction, ...]
    candidate_mean: Fraction
    pairing_residuals: tuple[Fraction, ...]
    variance: Fraction

    @property
    def ok(self) -> bool:
        return self.candidate_mean == 0 and not any(self.pairing_residuals)

    def to_dict(self) -> dict[str, Any]:
        return {"target_actions": list(map(str, self.target_actions)),
                "coefficients": list(map(str, self.coefficients)),
                "candidate": list(map(str, self.candidate)),
                "candidate_mean": str(self.candidate_mean),
                "pairing_residuals": list(map(str, self.pairing_residuals)),
                "variance": str(self.variance)}

    @property
    def candidate_sha256(self) -> str:
        """Identity of the candidate vector and its coefficients (not the values)."""
        return _digest(_canonical({"candidate": list(map(str, self.candidate)),
                                   "coefficients": list(map(str, self.coefficients))}))

    def to_withheld_dict(self, reason_codes: list[str]) -> dict[str, Any]:
        """The diagnostics of a representation that is NOT released as an answer.

        Output gate: the status, residuals, mean and variance stay as
        evidence; ``candidate`` and ``coefficients`` -- the answer-usable
        vectors -- are replaced by the withheld record with their hash.
        """
        record = self.to_dict()
        del record["candidate"], record["coefficients"]
        # with the published Gram and scores, the target actions determine the
        # candidate exactly (scores . Gram^-1 . actions); they are withheld too,
        # by hash. Residuals, mean and variance stay as the refutation evidence.
        actions = record.pop("target_actions")
        record["target_actions_withheld"] = {
            "status": "WITHHELD", "sha256": _digest(_canonical({"target_actions": actions}))}
        record["candidate_withheld"] = {
            "status": "WITHHELD", "reason_codes": list(reason_codes),
            "candidate_sha256": self.candidate_sha256,
            "reason": ("No candidate is released: a required check did not establish "
                       "the representation (see status and the preserved residuals)."),
        }
        return record


def solve_predictable_riesz(
        experiment: FiniteExperimentEvaluation, target_actions: tuple[Fraction, ...],
) -> PredictableRieszResult:
    """Solve in the actual trajectory inner product; no candidate is an input.

    Recompute the Gram and centered scores rather than trusting saved status or
    information entries. Source-bound callers use evaluate_predictable_functional.
    A user-provided action vector is only an algebraic input to this primitive.
    """
    from .projection import _solve_exact
    from .sampling_experiment import _rank

    if not isinstance(experiment, FiniteExperimentEvaluation):
        raise FiniteExperimentError("a typed finite experiment is required")
    n = len(experiment.basis)
    if (type(target_actions) is not tuple or len(target_actions) != n
            or any(type(value) not in (int, Fraction) for value in target_actions)):
        raise FiniteExperimentError("target_actions must be an exact immutable vector in score order")
    actions = tuple(map(Fraction, target_actions))
    rows = experiment.trajectories
    if (not rows or any(row.probability <= 0 or len(row.scores) != n for row in rows)
            or sum((row.probability for row in rows), Fraction(0)) != 1):
        raise FiniteExperimentError("complete positive normalized experiment trajectories required")
    if any(sum((row.probability * row.scores[i] for row in rows), Fraction(0)) for i in range(n)):
        raise FiniteExperimentError("experiment scores must be centered")
    gram = [[sum((row.probability * row.scores[i] * row.scores[j] for row in rows), Fraction(0))
             for j in range(n)] for i in range(n)]
    if tuple(map(tuple, gram)) != experiment.gram or _rank(gram) != n:
        raise FiniteExperimentError("experiment Gram differs from scores or is rank deficient")
    beta = tuple(_solve_exact(gram, list(actions)))
    values = tuple(sum((b * score for b, score in zip(beta, row.scores)), Fraction(0)) for row in rows)
    residuals = tuple(sum((row.probability * value * row.scores[i]
                          for row, value in zip(rows, values)), Fraction(0)) - actions[i] for i in range(n))
    return PredictableRieszResult(
        actions, beta, values,
        sum((row.probability * value for row, value in zip(rows, values)), Fraction(0)),
        residuals, sum((row.probability * value**2 for row, value in zip(rows, values)), Fraction(0)))


def _withhold_component_vectors(experiment: dict[str, Any]) -> None:
    """Drop a component experiment's answer vectors in place (output gate)."""
    candidate_vector = [row.pop("candidate") for row in experiment.get("trajectories", ())]
    coefficients = experiment.pop("coefficients", None)
    # each basis direction's target action, combined with the published
    # chain partials, Gram and scores, would rebuild the composed candidate.
    actions = [basis.pop("target_action") for basis in experiment.get("basis", ())
               if isinstance(basis, dict) and "target_action" in basis]
    if actions:
        experiment["basis_target_actions_withheld"] = {
            "status": "WITHHELD", "sha256": _digest(_canonical({"target_actions": actions}))}
    experiment["candidate_withheld"] = {
        "status": "WITHHELD", "reason_codes": ["NUMERICAL_FAIL"],
        "candidate_sha256": _digest(_canonical({"candidate": candidate_vector,
                                                "coefficients": coefficients})),
        "reason": "withheld with the failed composed representation",
    }


@dataclass(frozen=True)
class PredictableEvaluation:
    """Detached source-bound finite representation and explicit scope limits."""

    functional: PredictableFunctional
    components: tuple[FiniteExperimentEvaluation, ...]
    target: Fraction
    partials: tuple[Fraction, ...]
    denominator_values: tuple[Fraction, ...]
    representation: PredictableRieszResult
    retained_derivative: tuple[Fraction, ...]
    retained_derivative_mean: Fraction
    retained_derivative_pairing_residuals: tuple[Fraction, ...]

    @property
    def ok(self) -> bool:
        return (self.representation.ok and all(component.ok for component in self.components)
                and self.retained_derivative_mean == 0 and not any(self.retained_derivative_pairing_residuals))

    def to_dict(self) -> dict[str, Any]:
        sources: list[dict[str, Any]] = [{"name": component.name, "experiment": result.to_dict()}
                   for component, result in zip(self.functional.components, self.components)]
        if not self.ok:
            # Output gate: the composed candidate is sum_i partial_i * (component
            # candidate_i), and `partials` stay published, so the component vectors
            # are withheld together with the composed one.
            for row in sources:
                _withhold_component_vectors(row["experiment"])
        expression = self.functional.expression.to_dict()
        binding = {"components": sources, "expression": expression}
        return {
            "schema": "predictable_policy_composition_v1",
            "status": "PASS" if self.ok else "FAIL",
            "verification_status": "NUMERICALLY_VERIFIED_ONLY" if self.ok else "NUMERICAL_CHECK_FAILED",
            **binding, "binding_sha256": _digest(_canonical(binding)),
            "target": str(self.target), "partials": list(map(str, self.partials)),
            "nonzero_denominator_values": list(map(str, self.denominator_values)),
            # Output gate: vectors are answer-usable only when the check passed.
            "representation": (self.representation.to_dict() if self.ok
                               else self.representation.to_withheld_dict(["NUMERICAL_FAIL"])),
            # Output gate: on FAIL the derivative vector is withheld too (hash kept;
            # the mean and pairing residuals below stay as check evidence).
            **({"retained_derivative": list(map(str, self.retained_derivative))} if self.ok else
               {"retained_derivative_withheld": {
                   "status": "WITHHELD",
                   "sha256": _digest(_canonical({"retained_derivative": list(map(str, self.retained_derivative))}))}}),
            "retained_derivative_mean": str(self.retained_derivative_mean),
            "retained_derivative_pairing_residuals": list(map(str, self.retained_derivative_pairing_residuals)),
            "retained_derivative_construction": "inverse-probability-weighted history average with zero nuisance, composed through the chain-rule partials (AutoEIF's symbolic step; not proved in Lean); computed independently of the Gram solve",
            "symbolic_steps": "AutoEIF's symbolic steps (not proved in Lean): exact arithmetic and SymPy chain-rule differentiation",
            "experiment": "shared p(X), q(Y|X,A); product_t p*pi_t(past,X)*q; fixed known pi, eta and horizon",
            "scope": "exact finite-experiment score-span representation relative to the composed target actions",
            "finite_experiment_representation_established": self.ok,
            "design_validity_established": False, "formally_verified": False,
            "sequential_efficiency_established": False, "iid_eif_established": False,
            "clt_established": False, "ci_validity_established": False, "anytime_valid": False,
            "formal_verification": {"status": "FORMAL_VERIFICATION_UNSUPPORTED",
                                    "reason": "Lean does not prove that the declared score span is the full tangent of the predictable experiment; a conditional certificate relative to the declared score span can be generated but is not run here",
                                    "conditional_score_span_artifact": "not generated (autoeif.sampling_predictable.predictable_score_artifact)",
                                    "conditional_score_span_status": "NOT_RUN"},
        }


def _validate_composition(functional: PredictableFunctional) -> tuple[str, ...]:
    names = tuple(component.name for component in functional.components)
    stack = [functional.expression]
    while stack:
        node = stack.pop()
        if node.op not in {"const", "ref", "add", "sub", "mul", "div", "pow"}:
            raise FiniteExperimentError(f"unsupported composition operator {node.op!r}; scalar arithmetic of named policy values required")
        stack.extend(node.args)
    try:
        # Reuse native name/reference/syntax and expansion/resource checks.
        program = TargetProgram(1, tuple((name, Node("const")) for name in names), functional.expression)
        _check_arithmetic_budget(program)
    except (TargetError, TypeError, AttributeError) as exc:
        raise FiniteExperimentError(f"invalid arithmetic composition: {exc}") from exc
    return names


def _composition(
        functional: PredictableFunctional, values: tuple[Fraction, ...],
) -> tuple[Fraction, tuple[Fraction, ...], tuple[Fraction, ...]]:
    names = _validate_composition(functional)
    symbols = {name: sp.Symbol(name, real=True) for name in names}
    substitutions = {symbols[name]: sp.Rational(value.numerator, value.denominator)
                     for name, value in zip(names, values)}
    denominators: list[Fraction] = []

    def visit(node: Node) -> sp.Expr:
        if node.op == "const":
            return sp.Rational(node.value.numerator, node.value.denominator)
        if node.op == "ref":
            return symbols[node.name]
        if node.op not in {"add", "sub", "mul", "div", "pow"}:
            raise FiniteExperimentError(f"unsupported composition operator {node.op!r}; scalar arithmetic of named policy values required")
        args = tuple(visit(arg) for arg in node.args)
        if node.op == "div" or (node.op == "pow" and node.power < 0):
            denominator = args[1] if node.op == "div" else args[0]
            value = Fraction(denominator.subs(substitutions))
            if not value:
                raise FiniteExperimentError("composition denominator is zero at the supplied law")
            denominators.append(value)
        if node.op == "add":
            return sp.Add(*args)
        if node.op == "sub":
            return args[0] - args[1]
        if node.op == "mul":
            return sp.Mul(*args)
        if node.op == "div":
            return args[0] / args[1]
        return args[0] ** node.power

    expression = visit(functional.expression)
    return (Fraction(expression.subs(substitutions)),
            tuple(Fraction(sp.diff(expression, symbols[name]).subs(substitutions)) for name in names),
            tuple(denominators))


def evaluate_predictable_functional(
        functional: PredictableFunctional, law: DiscreteLaw, *, budget: FiniteExperimentBudget,
) -> PredictableEvaluation:
    """Construct a finite-horizon representer of an arithmetic policy functional.

    Every primitive is computed from its original typed source. All components
    share one actual design; only their fixed target policies and estimator
    nuisances may differ. Estimated/unknown assignment probabilities, arbitrary
    stopping, kernel drift and nonpositive exploration remain explicit refusals.
    Full-support finite shared kernels are required. No asymptotic or inference
    conclusion follows, and an iid population EIF is never copied into this path.
    """
    if (not isinstance(functional, PredictableFunctional)
            or type(functional.components) is not tuple or not functional.components
            or len(functional.components) > 16
            or any(not isinstance(c, PredictableComponent) for c in functional.components)
            or not isinstance(functional.expression, Node)):
        raise FiniteExperimentError("a typed PredictableFunctional with 1..16 immutable named components is required")
    if not isinstance(budget, FiniteExperimentBudget):
        raise FiniteExperimentError("an explicit FiniteExperimentBudget is required")
    budget.validate()
    # Validate expression before enumeration, including names and work budgets.
    _validate_composition(functional)
    contracts = tuple(compile_finite_history_contract(c.source, max_leaves=budget.max_leaves)
                      for c in functional.components)
    def experiment_key(contract):
        return (contract.roles, contract.levels, contract.horizon,
                tuple(sorted(contract.behavior, key=lambda row: (row.round, row.history, row.x))),
                contract.exploration_lower_bound)
    if any(experiment_key(contract) != experiment_key(contracts[0]) for contract in contracts[1:]):
        raise FiniteExperimentError("components must share the same actual predictable experiment, including behavior and horizon")
    if sum(c.terminal_leaves for c in contracts) > budget.max_leaves:
        raise FiniteHistoryResourceLimit("aggregate predictable-composition leaves exceed max_leaves")
    levels = contracts[0].levels
    dimension = len(levels.context) - 1 + len(levels.context) * len(levels.action) * (len(levels.outcome) - 1)
    if sum(c.terminal_leaves for c in contracts) * max(1, dimension**2) > budget.max_gram_work:
        raise FiniteHistoryResourceLimit("aggregate predictable-composition Gram work exceeds max_gram_work")
    components = tuple(evaluate_finite_experiment(c.source, law, budget=budget) for c in functional.components)
    base = components[0]
    geometry = tuple((row.history, row.probability, row.scores) for row in base.trajectories)
    if any(tuple((r.history, r.probability, r.scores) for r in result.trajectories) != geometry
           or result.gram != base.gram for result in components[1:]):
        raise FiniteExperimentError("component score geometries disagree")
    target, partials, denominators = _composition(functional, tuple(c.target for c in components))
    actions = tuple(sum((partial * result.basis[i].target_action
                         for partial, result in zip(partials, components)), Fraction(0))
                    for i in range(len(base.basis)))
    # Retain a source-derived representer independently of the Gram solution.
    # Each zero-nuisance IPW increment is conditionally centered given the past.
    # Different-round score pairings vanish by predictable martingale centering;
    # the same-round pairing is the original target action. Averaging therefore
    # represents the shared-kernel derivative, and need not be score-efficient.
    behavior = {(row.round, row.history, row.x): row.probabilities for row in contracts[0].behavior}
    etas = tuple(contract.target_table() for contract in contracts)
    retained = []
    for trajectory in base.trajectories:
        value = Fraction(0)
        for partial, component, eta in zip(partials, components, etas):
            primitive = Fraction(0)
            for t, (x, a, y) in enumerate(trajectory.history, 1):
                pi = behavior[t, trajectory.history[:t - 1], x][contracts[0].levels.action.index(a)]
                primitive += eta[a, x] / pi * y - component.target
            value += partial * primitive / contracts[0].horizon
        retained.append(value)
    retained_mean = sum((row.probability * value for row, value in zip(base.trajectories, retained)), Fraction(0))
    retained_residuals = tuple(sum((row.probability * value * row.scores[i]
                                   for row, value in zip(base.trajectories, retained)), Fraction(0)) - action
                               for i, action in enumerate(actions))
    return PredictableEvaluation(functional, components, target, partials, denominators,
                                 solve_predictable_riesz(base, actions), tuple(retained), retained_mean, retained_residuals)


def predictable_score_contract(result: PredictableEvaluation) -> FiniteScoreContract:
    """Bind actual candidate and independent derivative to centered one-hot IR.

    The generic Lean theorem is conditional on these coordinates having the
    declared covariance and tangent span. This adapter never upgrades finite
    enumeration into a kernel proof of the statistical model's score span.
    """
    from .formal.finite_score_codegen import FiniteScoreContract
    from .ir import Add, Const, Mul, Obs

    if not isinstance(result, PredictableEvaluation) or not result.components or not result.ok:
        raise FiniteExperimentError("a passing source-bound PredictableEvaluation is required")
    base = result.components[0]
    rows = base.trajectories
    n, d = len(rows), len(base.basis)
    if not (1 <= n <= 64 and 1 <= d <= 32 and n * n * d <= 200_000):
        raise FiniteHistoryResourceLimit("predictable declared-score-span certificate exceeds finite-score engineering limits")
    # Dataclass flags and caller-supplied hashes cannot bind the statistical
    # source. Recompute the original source/law/design and compare every field
    # before rendering either retained IR into a conditional certificate.
    result = replay_predictable_functional(result.to_dict(), budget=base.execution_budget)
    base = result.components[0]
    rows = base.trajectories
    names = tuple(f"Trajectory{i}" for i in range(n))
    weights = tuple(row.probability for row in rows)
    covariance = tuple(tuple((weight if i == j else Fraction(0)) - weight * weights[j]
                             for j in range(n)) for i, weight in enumerate(weights))
    scores = tuple(tuple(row.scores[i] for row in rows) for i in range(d))
    def affine(values):
        return Add(tuple(Mul((Const(value), Add((Obs(name), Const(-center)))))
                         for name, center, value in zip(names, weights, values)))
    # These IR terms retain different source constructions. The derivative is
    # never reconstructed from the candidate or chosen to satisfy its equations.
    candidate = affine(result.representation.candidate)
    derivative = affine(result.retained_derivative)
    source = {"components": [{"name": component.name, "source_spec": json.loads(evaluation.source_spec_json)}
                             for component, evaluation in zip(result.functional.components, result.components)],
              "expression": result.functional.expression.to_dict()}
    model = {"sampling_design": json.loads(base.sampling_design_json),
             "model": "full-support shared p(X),q(Y|X,A), fixed known predictable assignment and deterministic horizon",
             "one_hot_trajectory_order": [[[str(v) for v in cell] for cell in row.history] for row in rows],
             "score_order": [{"kind": b.kind, "cell": list(map(str, b.cell)),
                               "reference": str(b.reference)} for b in base.basis]}
    point = {"population": json.loads(base.law_json), "kernels": json.loads(base.kernels_json),
             "trajectory_probabilities": list(map(str, weights))}
    return FiniteScoreContract(names, weights, covariance, scores, (result.representation.coefficients,),
                               (candidate,), (derivative,), _digest(_canonical(source)), _digest(_canonical(model)),
                               _digest(_canonical(point)))


def predictable_score_artifact(result: PredictableEvaluation) -> GeneratedArtifact:
    """Generate the pinned conditional finite-span artifact; never run/promote it."""
    from .formal.finite_score_codegen import finite_score_artifact

    return finite_score_artifact(predictable_score_contract(result))


def replay_predictable_functional(
        report: dict, *, budget: FiniteExperimentBudget,
) -> PredictableEvaluation:
    """Recompute all component sources, law, design, derivative and solve fields.

    Hashes check consistency, not authenticity. Caller caps bound aggregate work;
    saved PASS fields and candidate vectors cannot determine the fresh output.
    """
    _replay_json(report)
    if type(report) is not dict or report.get("schema") != "predictable_policy_composition_v1":
        raise FiniteExperimentError("unsupported predictable-composition report")
    sources = report.get("components")
    if type(sources) is not list or not 1 <= len(sources) <= 16:
        raise FiniteExperimentError("report requires 1..16 component records")
    if not isinstance(budget, FiniteExperimentBudget):
        raise FiniteExperimentError("an explicit FiniteExperimentBudget is required")
    budget.validate()
    try:
        if sum(len(row["experiment"]["trajectories"]) for row in sources) > budget.max_leaves:
            raise FiniteHistoryResourceLimit("aggregate predictable-composition leaves exceed max_leaves")
        # Parse native arithmetic refs with inert placeholder constants.
        program = parse_program({"version": 1, "definitions": {
            row["name"]: {"op": "const", "value": "0"} for row in sources}, "body": report["expression"]})
        parts = tuple(PredictableComponent(row["name"], ProblemSpec.from_dict(row["experiment"]["source_spec"]))
                      for row in sources)
        # The strict experiment replay validates all population fields and shared kernels.
        primitive = tuple(replay_finite_experiment(row["experiment"], budget=budget) for row in sources)
        if any(result.law_json != primitive[0].law_json for result in primitive[1:]):
            raise FiniteExperimentError("component population laws disagree")
        row = json.loads(primitive[0].law_json)
        law = DiscreteLaw(tuple(row["coords"]), tuple(tuple(map(Fraction, point)) for point in row["support"]),
                          tuple(map(Fraction, row["probs"])), row["label"])
        fresh = evaluate_predictable_functional(PredictableFunctional(parts, program.body), law, budget=budget)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        if isinstance(exc, (FiniteExperimentError, FiniteHistoryResourceLimit)):
            raise
        raise FiniteExperimentError(f"invalid predictable-composition replay: {exc}") from exc
    comparable = fresh.to_dict()
    # Adequate caller budgets may differ, as in the primitive experiment replay.
    for left, right in zip(comparable["components"], sources):
        left["experiment"]["execution_budget"] = right["experiment"]["execution_budget"]
    comparable["binding_sha256"] = _digest(_canonical({"components": comparable["components"], "expression": comparable["expression"]}))
    if _canonical(comparable) != _canonical(report):
        raise FiniteExperimentError("saved predictable-composition report disagrees with complete fresh evaluation")
    return fresh
