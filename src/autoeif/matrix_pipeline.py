"""Bounded matrix output assembled from the scalar pipeline.

This Python API also backs ``derive-report`` for matrix targets and
:func:`autoeif.bundle.write_matrix_bundle`. It accepts explicit
finite laws, a nonparametric model and original matrix target enclosures.
Scalar components use the scalar raw compiler/IR/replay. Joint falsification
uses the ORIGINAL matrix AST on every perturbed law, never component ASTs as
its target oracle. A numerical pass proves no derivative, efficiency, CLT, CI,
or sampling-design validity. Hashes identify records; they authenticate nobody.

Resource limits are engineering limits: at most 16 laws, 128 stored cells per
law, 64 positive cells, and 1,000,000 joint work units (stored cells times
components times score directions times the eight signed difference steps).
The target evaluator's own syntax/expansion/evaluation limits still apply.
Selected scalar roots retain rigorous rational interval enclosures. The separate bounded
Gaussian backend uses the exact-moment 2-by-2 rank-one implementation
with known SPD noise and an explicit evaluation point, never a finite test law.
Other restricted models remain explicitly unsupported.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

from . import pipeline
from .bundle import spec_record
from .gaussian_fixed_rank import (
    GaussianFixedRankModel,
    GaussianFixedRankResult,
    GaussianMeanPoint,
    _mean_components,
    derive_gaussian_fixed_rank,
    replay_gaussian_fixed_rank_report,
)
from .ir import IRNode, candidate_hash
from .numeric import (
    DiscreteLaw,
    DiscreteLayerInapplicable,
    NumericalResult,
    _candidate_interval,
    _converges,
    _directional_derivative,
    _has_target_roots,
    _interval_radius,
    _root_directional_derivative,
    _root_error_bounds,
    eval_ir,
)
from .sampling_design import assess_design, parse_inference_request, parse_sampling_design
from .spec import EstimandSpec, ProblemSpec, SpecError
from .target import TargetError, TargetProgram, component_programs, target_shape
from .target_eval import (
    MatrixTargetEvaluation,
    TargetBudgetExceeded,
    TargetEvaluation,
    TargetPrecisionInsufficient,
    _add,
    _multiply,
    _scalar,
    _subtract,
    _Value,
    evaluate_matrix_target_result,
)

__all__ = ["MatrixPipelineResult", "run_matrix", "replay_matrix_report"]

_TOL = Fraction(1, 10**6)
_STEPS = tuple(Fraction(1, denominator) for denominator in (1000, 2000, 4000, 8000))
_ROOT_WIDTH = Fraction(1, 2**128)
_TARGET_WORK = 1_000_000
_FORMAL = {"status": "UNSUPPORTED", "reason": "No joint matrix Lean theorem is supplied."}
_ASSURANCES = {"matrix_efficiency_established": False, "clt_established": False,
               "confidence_interval_validity_established": False}


class _Unsupported(ValueError):
    pass


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _exact(value: Any) -> Fraction:
    if type(value) is Fraction:
        return value
    if type(value) is int:
        return Fraction(value)
    if (type(value) is str and len(value) <= 259
            and re.fullmatch(r"[+-]?[0-9]+(?:/[+-]?[0-9]+)?", value)):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError("invalid exact rational") from exc
    raise ValueError("expected an exact integer, Fraction or rational string")


def _contrast(value: Any, size: int) -> tuple[Fraction, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != size:
        raise ValueError("fixed_contrast must have exactly one row-major coefficient per component")
    return tuple(_exact(coefficient) for coefficient in value)


def _indices(shape: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    return tuple((i, j) for i in range(shape[0]) for j in range(shape[1])) if shape else ()


def _child_specs(spec: ProblemSpec) -> tuple[ProblemSpec, ...]:
    return tuple(replace(spec, estimand=EstimandSpec("expression", {"program": component}))
                 for component in component_programs(spec.estimand.params["program"],
                                                     reserved_names=spec.model.observation))


def _scope(spec: ProblemSpec) -> dict[str, Any]:
    scope = assess_design(spec.sampling_design or parse_sampling_design(None),
                          spec.inference_request or parse_inference_request(None)).to_dict()
    scope["declarations"] = spec.sampling_record()
    scope["source_spec_sha256"] = _digest(spec_record(spec))
    return scope


def _empty_joint(status: str = "ERROR", reason: str = "") -> dict[str, Any]:
    return {"status": status, "method": "original_ast_finite_difference_falsification",
            "tolerance": str(_TOL), "n_directions": 0, "n_component_comparisons": 0,
            "laws": [], "failures": [], "reason": reason}


def _gaussian_joint(record: dict[str, Any] | None = None, *, status: str = "ERROR",
                    reason: str = "") -> dict[str, Any]:
    dimension = record["chart"]["dimension"] if record is not None else 0
    return {"status": record["status"] if record is not None else status,
            "method": "exact_gaussian_score_span_moments", "n_directions": dimension,
            "n_component_comparisons": dimension * len(record["candidates"]) if record else 0,
            "exact_arithmetic": True,
            "checks": record["checks"] if record is not None else {},
            "failures": [], "reason": reason}


@dataclass
class MatrixPipelineResult:
    """One ordered matrix envelope; each scalar candidate hash keeps its scalar meaning."""

    spec: ProblemSpec
    status: str = "ERROR"
    shape: tuple[int, ...] = ()
    components: tuple[pipeline.PipelineResult, ...] = ()
    joint_numerical_verification: dict[str, Any] = field(default_factory=_empty_joint)
    fixed_contrast: tuple[Fraction, ...] | None = None
    error: str = ""
    gaussian_result: GaussianFixedRankResult | None = None

    @property
    def numerical(self) -> NumericalResult:
        joint = self.joint_numerical_verification
        # INCOMPLETE (a withheld child) is not a numerical status of its own:
        # the matrix check could not be completed, so it reads UNSUPPORTED with
        # an explicit `incomplete_check`, never as a pass.
        incomplete = self.status == "INCOMPLETE"
        return NumericalResult(status="UNSUPPORTED" if incomplete else self.status,
                               n_directions=joint["n_directions"],
                               failures=list(joint["failures"]), reason=self.error or joint["reason"],
                               exact_arithmetic=joint.get("exact_arithmetic", True),
                               incomplete_check="CHILD_CANDIDATE_WITHHELD" if incomplete else "")

    @property
    def verdict(self) -> str:
        return {"PASS": pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY,
                "FAIL": pipeline.Verdict.NUMERICAL_VERIFICATION_FAILED,
                "UNSUPPORTED": pipeline.Verdict.FORMAL_VERIFICATION_UNSUPPORTED,
                # Output gate: a child's candidate was withheld (its required
                # checks did not complete), so the matrix answer is not released.
                "INCOMPLETE": pipeline.Verdict.REQUIRED_CHECKS_INCOMPLETE,
                "ERROR": pipeline.Verdict.DERIVATION_FAILED}[self.status]

    @property
    def ordered_indices(self) -> tuple[tuple[int, int], ...]:
        return _indices(self.shape)

    def to_dict(self) -> dict[str, Any]:
        if self.spec.model.kind == "gaussian_fixed_rank":
            return _gaussian_report(self)
        source = spec_record(self.spec)
        entries = []
        for index, child in zip(self.ordered_indices, self.components):
            child_source = spec_record(child.spec)
            entries.append({"index": list(index), "source_spec": child_source,
                            "source_spec_sha256": _digest(child_source),
                            "candidate_sha256": child.candidate_sha,
                            "report": child.to_dict()})
        payload = {"version": 1, "kind": "matrix_pipeline", "status": self.status,
                   "verdict": self.verdict, "source_spec": source,
                   "source_spec_sha256": _digest(source), "shape": list(self.shape),
                   "ordered_indices": [list(index) for index in self.ordered_indices],
                   "components": entries,
                   "joint_numerical_verification": self.joint_numerical_verification,
                   "fixed_contrast": ([str(c) for c in self.fixed_contrast]
                                      if self.fixed_contrast is not None else None),
                   "sampling_design_scope": _scope(self.spec),
                   "formal_verification": dict(_FORMAL), **_ASSURANCES,
                   "error": self.error,
                   **({"withheld_components": [
                       {"index": list(index),
                        "reason_codes": list(child.candidate_withheld.get("reason_codes", ())),
                        "candidate_sha256": child.candidate_sha}
                       for index, child in zip(self.ordered_indices, self.components)
                       if child.candidate_withheld]}
                      if any(child.candidate_withheld for child in self.components) else {})}
        domains = pipeline._source_domain_requirements(self.spec)
        if domains:
            payload["source_domain_requirements"] = domains
        # Detach nested diagnostics/child report data from the live result.
        payload = json.loads(_json(payload))
        payload["matrix_record_sha256"] = _digest(payload)
        return payload

    def to_markdown(self) -> str:
        if self.spec.model.kind == "gaussian_fixed_rank":
            return _gaussian_markdown(self)
        lines = [f"# Matrix population result: {self.status}", "",
                 f"Shape: `{self.shape}`; component order: row-major.", "",
                 "Numerical finite-difference falsification only. No joint Lean proof, "
                 "matrix efficiency, CLT or valid confidence interval is established.", "",
                 "| Index | Scalar candidate SHA256 | Numerical status |", "|---|---|---|"]
        for index, child in zip(self.ordered_indices, self.components):
            status = child.numerical.status if child.numerical else "NOT_RUN"
            lines.append(f"| {index} | `{child.candidate_sha}` | {status} |")
        lines.extend(["", "Sampling and inference declarations are separate from population evidence."])
        if "root_policy" in self.joint_numerical_verification:
            lines.extend(["", "Selected-root results retain rational interval enclosures; printed "
                          "midpoint fractions are not exact algebraic values. Unique simple roots, "
                          "local branch persistence and the original target domains remain open "
                          "obligations, not consequences of these finite tests."])
        lines.extend(f"- {warning}" for warning in _scope(self.spec)["warnings"])
        for requirement in pipeline._source_domain_requirements(self.spec):
            lines.extend(["", f"Open domain at {requirement['source_path']}: A/b entries "
                          "must be defined, det(A) != 0 in every recorded scope, and applicable "
                          "moments/integrability must hold. These are not proved by finite tests.",
                          f"Scope: `{requirement['scopes']}`."])
        for row in self.joint_numerical_verification["laws"]:
            lines.extend(["", f"Law `{row['law']['label']}`: target {row['target_values']}; "
                          f"candidate means {row['candidate_means']}.",
                          f"Finite-law candidate covariance: `{row['covariance']}`."])
            if "contrast" in row:
                lines.append(f"Fixed row-major contrast: `{row['contrast']}`.")
        if self.error:
            lines.extend(["", self.error])
        return "\n".join(lines) + "\n"


def _gaussian_report(result: MatrixPipelineResult) -> dict[str, Any]:
    """Keep actual Gaussian source/IR records separate from finite-law children."""
    source = spec_record(result.spec)
    record = result.gaussian_result.to_dict() if result.gaussian_result is not None else None
    entries = []
    if record is not None:
        for index, program, node, sha in zip(
                result.ordered_indices, record["component_programs"],
                record["candidates"], record["candidate_sha256"]):
            entries.append({"index": list(index), "source_program": program,
                            "source_program_sha256": _digest(program),
                            "candidate_ir": node, "candidate_sha256": sha})
    payload = {"version": 1, "kind": "matrix_pipeline", "backend": "gaussian_fixed_rank",
               "status": result.status, "verdict": result.verdict,
               "source_spec": source, "source_spec_sha256": _digest(source),
               "shape": list(result.shape),
               "ordered_indices": [list(index) for index in result.ordered_indices],
               "components": entries, "gaussian_record": record,
               "joint_numerical_verification": result.joint_numerical_verification,
               "fixed_contrast": ([str(c) for c in result.fixed_contrast]
                                  if result.fixed_contrast is not None else None),
               "sampling_design_scope": _scope(result.spec),
               "formal_verification": dict(_FORMAL), **_ASSURANCES,
               "error": result.error}
    domains = pipeline._source_domain_requirements(result.spec)
    if domains:
        payload["source_domain_requirements"] = domains
    payload = json.loads(_json(payload))
    payload["matrix_record_sha256"] = _digest(payload)
    return payload


def _gaussian_markdown(result: MatrixPipelineResult) -> str:
    lines = [f"# Matrix Gaussian population result: {result.status}", "",
             f"Shape: `{result.shape}`; component order: row-major.", "",
             "Exact Gaussian moments and score-span checks at the supplied evaluation point. "
             "The fully observed 2-by-2 mean has exact rank one and known fixed SPD noise; "
             "its statistical parameter domain is real, while this backend evaluates exact "
             "rational inputs. No Lean proof, QMD theorem, general matrix efficiency, CLT "
             "or valid confidence interval is established.", ""]
    if result.gaussian_result is not None:
        record = result.gaussian_result.to_dict()
        lines.extend([f"Evaluation point: `{record['point']}`.", "",
                      f"Declared entry layout: `{record['model']['entry_layout']}`.", "",
                      f"Known covariance: `{record['model']['known_covariance']}`.", "",
                      f"Chart: `{record['chart']}`.", "",
                      "| Index | Actual candidate SHA256 | Exact-moment status |", "|---|---|---|"])
        for index, sha in zip(result.ordered_indices, record["candidate_sha256"]):
            lines.append(f"| {index} | `{sha}` | {record['status']} |")
        lines.extend(["", f"Gaussian candidate covariance: `{record['candidate_covariance']}`."])
        if record["fixed_contrast"] is not None:
            lines.append(f"Fixed row-major contrast: `{record['fixed_contrast']}`.")
    lines.extend(["", "Sampling and inference declarations are separate from population evidence. "
                  "Record hashes identify data; they do not authenticate the experiment."])
    lines.extend(f"- {warning}" for warning in _scope(result.spec)["warnings"])
    if result.error:
        lines.extend(["", result.error])
    return "\n".join(lines) + "\n"


def _source_plan(program: TargetProgram, laws: tuple[DiscreteLaw, ...], size: int):
    """Validate work and every original-domain point before scalar derivation."""
    if not laws or len(laws) > 16:
        raise _Unsupported("RESOURCE/UNSUPPORTED: supply 1..16 explicit finite laws")
    work = 0
    for law in laws:
        if not isinstance(law, DiscreteLaw):
            raise ValueError("laws must contain DiscreteLaw records")
        positive_count = sum(probability > 0 for probability in law.probs)
        if len(law.support) > 128 or positive_count > 64:
            raise _Unsupported("RESOURCE/UNSUPPORTED: finite-law cell limit exceeded")
        work += len(law.support) * size * max(0, positive_count - 1) * 2 * len(_STEPS)
    if work > 1_000_000:
        raise _Unsupported(f"RESOURCE/UNSUPPORTED: joint work bound exceeded ({work} > 1000000)")
    cache: dict[DiscreteLaw, MatrixTargetEvaluation] = {}

    def original(law: DiscreteLaw) -> MatrixTargetEvaluation:
        if law not in cache:
            result = evaluate_matrix_target_result(
                program, law, max_steps=_TARGET_WORK, root_width=_ROOT_WIDTH)
            for value, interval in zip(result.values, result.intervals):
                _precision(_Value(value, interval, result.exact_arithmetic), "original target")
            cache[law] = result
        return cache[law]

    plans = []
    for law in laws:
        base = original(law)  # Also performs the strict finite-law validation.
        positive = [i for i, probability in enumerate(law.probs) if probability > 0]
        if len(positive) < 2:
            raise _Unsupported("no nonzero positive-support score direction; zero work cannot pass")
        anchor = positive[0]
        steps = tuple(min(_exact(law.probs[i]) for i in positive) * step for step in _STEPS)
        directions = []
        for index in positive[1:]:
            scores = tuple(Fraction(1) / _exact(law.probs[index]) if i == index
                           else -Fraction(1) / _exact(law.probs[anchor]) if i == anchor else Fraction(0)
                           for i in range(len(law.support)))
            for step in steps:
                for signed in (step, -step):
                    perturbed = law.tilted(scores, signed)
                    if perturbed is None:
                        raise ValueError("required score step leaves the probability simplex")
                    original(perturbed)  # Eagerly check ALL operands, not just selected components.
            directions.append((f"positive_cell_{index}_minus_anchor_{anchor}", scores, steps))
        plans.append((law, base, directions))
    return original, plans


def _precision(value: _Value, context: str) -> _Value:
    if _interval_radius(value.value, value.interval) > _TOL / 8:
        raise TargetPrecisionInsufficient(
            f"{context} interval uncertainty exceeds the precision budget {_TOL / 8}")
    return value


def _value_record(value: _Value) -> dict[str, Any]:
    return {"value": str(value.value), "interval": [str(v) for v in value.interval],
            "radius": str(_interval_radius(value.value, value.interval))}


def _target_record(result: MatrixTargetEvaluation) -> dict[str, Any]:
    return {"values": [str(v) for v in result.values],
            "intervals": [[str(v) for v in bounds] for bounds in result.intervals],
            "exact_arithmetic": result.exact_arithmetic,
            "roots": [{"name": root.name, "value": str(root.value),
                       "interval": [str(v) for v in root.interval],
                       "exact_arithmetic": root.exact_arithmetic} for root in result.roots]}


def _weighted_sum(values, weights):
    total = _scalar(Fraction(0))
    for value, weight in zip(values, weights):
        total = _add(total, _multiply(_scalar(weight), value))
    return total


class _MatrixEntryEvaluator:
    """Adapt the original matrix oracle to the scalar difference-error policy."""

    def __init__(self, original, index):
        self.original, self.index = original, index
        self.max_difference_uncertainty = Fraction(0)

    def evaluate_result(self, law):
        result = self.original(law)
        return TargetEvaluation(result.values[self.index], result.intervals[self.index],
                                result.roots, result.exact_arithmetic)


def _joint_root_check(specs, nodes, contrast, original, plans, joint):
    """Generic matrix-of-scalar-expressions support, without spectral dispatch.

    All candidate parameters stay at P. Only the original target oracle moves
    along a score path. Interval dependencies may overestimate uncertainty;
    exceeding the scalar precision policy refuses evidence, never drops it.
    """
    joint["root_policy"] = {"root_width": str(_ROOT_WIDTH), "target_max_steps": _TARGET_WORK,
                            "precision_budget": str(_TOL / 8),
                            "difference_policy": "scalar_root_error_bounds",
                            "joint_work_limit": 1_000_000}
    joint["joint_work_units"] = sum(len(law.support) * len(nodes) * len(directions)
                                    * 2 * len(_STEPS) for law, _, directions in plans)
    joint["exact_arithmetic"] = all(
        base.exact_arithmetic and all(original(law.tilted(scores, signed * h)).exact_arithmetic
                                      for _, scores, steps in directions for h in steps
                                      for signed in (1, -1))
        for law, base, directions in plans)
    for law, base, directions in plans:
        values, parameters, parameter_bounds = [], [], []
        for index, (spec, node) in enumerate(zip(specs, nodes)):
            params = dict(base.law_scalars)
            params[spec.estimand.parameter_name] = base.values[index]
            bounds = {root.name: root.interval for root in base.roots
                      if root.interval[0] != root.interval[1]}
            if base.intervals[index][0] != base.intervals[index][1]:
                bounds[spec.estimand.parameter_name] = base.intervals[index]
            memo: dict = {}
            component = []
            for point, probability in zip(law.support, law.probs):
                obs = dict(zip(law.coords, point))
                value = (_exact(eval_ir(node, obs, law, params, cache=memo))
                         if probability > 0 else Fraction(0))
                interval = (_candidate_interval(node, obs, law, params, bounds)
                            if probability > 0 and bounds else (value, value))
                component.append(_precision(_Value(value, interval, interval[0] == interval[1]),
                                            "candidate"))
            values.append(component)
            parameters.append({name: str(value) for name, value in params.items()})
            parameter_bounds.append({name: [str(v) for v in interval]
                                     for name, interval in bounds.items()})
        means = [_precision(_weighted_sum(component, law.probs), "candidate mean")
                 for component in values]
        covariance = [[_precision(_subtract(_weighted_sum(
            [_multiply(a, b) for a, b in zip(left, right)], law.probs),
            _multiply(means[i], means[j])), "candidate covariance")
            for j, right in enumerate(values)] for i, left in enumerate(values)]
        for index, mean in enumerate(means):
            radius = _interval_radius(mean.value, mean.interval)
            if abs(mean.value) - radius > _TOL:
                joint["failures"].append(f"[{law.label}] component {index} mean is {mean.value}")
            elif abs(mean.value) + radius > _TOL:
                raise TargetPrecisionInsufficient("candidate uncertainty prevents a definite mean-zero comparison")
        row = {"law": {"coordinates": list(law.coords),
                       "support": [[str(v) for v in point] for point in law.support],
                       "probabilities": [str(p) for p in law.probs], "label": law.label},
               "target_values": [str(v) for v in base.values], "target_evaluation": _target_record(base),
               "candidate_parameters": parameters, "candidate_parameter_intervals": parameter_bounds,
               "candidate_values": [[_value_record(v) for v in component] for component in values],
               "candidate_means": [str(v.value) for v in means],
               "candidate_mean_enclosures": [_value_record(v) for v in means],
               "covariance": [[str(v.value) for v in line] for line in covariance],
               "covariance_enclosures": [[_value_record(v) for v in line] for line in covariance],
               "directions": []}
        for label, scores, steps in directions:
            weights = [p * score for p, score in zip(law.probs, scores)]
            pairings = [_precision(_weighted_sum(component, weights), "candidate score-action")
                        for component in values]
            estimates, errors, radii, convergences = [], [], [], []
            for index, pairing in enumerate(pairings):
                oracle = _MatrixEntryEvaluator(original, index)
                estimate, by_step, central, uncertainty = _root_directional_derivative(
                    oracle, lambda t: law.tilted(scores, t), oracle.evaluate_result(law), steps, _TOL)
                if estimate is None or not central or any(value is None for value in by_step):
                    raise ValueError("a required original-target score direction was not completed")
                # Use the conservative sum of the two target radii, divided by
                # the actual central step. Candidate pairing uncertainty is a
                # separate addend in the shared scalar error-bound helper.
                uncertainty = [sum(_interval_radius(result.values[index], result.intervals[index])
                                   for result in (original(law.tilted(scores, h)),
                                                  original(law.tilted(scores, -h)))) / (2 * h)
                               for h in steps]
                if any(radius > _TOL / 8 for radius in uncertainty):
                    raise TargetPrecisionInsufficient(
                        "finite-difference interval uncertainty exceeds the precision budget")
                upper_errors, converged = _root_error_bounds(
                    by_step, uncertainty, pairing.value,
                    _interval_radius(pairing.value, pairing.interval), _TOL)
                estimates.append([str(v) for v in by_step])
                radii.append([str(v) for v in uncertainty])
                errors.append([str(v) for v in upper_errors])
                convergences.append(converged)
                if min(upper_errors) > _TOL and not converged:
                    joint["failures"].append(
                        f"[{law.label}] {label} component {index} derivative error {min(upper_errors)}")
            row["directions"].append({"label": label, "scores": [str(s) for s in scores],
                "step_sizes": [str(h) for h in steps],
                "score_pairings": [str(v.value) for v in pairings],
                "score_pairing_enclosures": [_value_record(v) for v in pairings],
                "derivative_estimates": estimates, "finite_difference_radii": radii,
                "errors": errors, "converged": convergences,
                "target_evaluations": [{"plus": _target_record(original(law.tilted(scores, h))),
                                        "minus": _target_record(original(law.tilted(scores, -h)))}
                                       for h in steps]})
            joint["n_directions"] += 1
            joint["n_component_comparisons"] += len(nodes)
        if contrast is not None:
            target = _precision(_weighted_sum([
                _Value(v, bounds, base.exact_arithmetic) for v, bounds
                in zip(base.values, base.intervals)], contrast), "contrast target")
            mean = _precision(_weighted_sum(means, contrast), "contrast mean")
            variance = _precision(_weighted_sum(
                [covariance[i][j] for i in range(len(nodes)) for j in range(len(nodes))],
                [contrast[i] * contrast[j] for i in range(len(nodes)) for j in range(len(nodes))]),
                "contrast variance")
            row["contrast"] = {"target_value": str(target.value), "candidate_mean": str(mean.value),
                               "variance": str(variance.value),
                               "enclosures": {"target": _value_record(target), "mean": _value_record(mean),
                                              "variance": _value_record(variance)}}
        joint["laws"].append(row)
    if joint["failures"]:
        joint["status"] = "FAIL"
        joint["reason"] = "candidate contradicts original matrix target checks"
    return joint


def _joint_check(program, specs, nodes, laws, contrast, *, source_plan=None, result=None):
    original, plans = source_plan or _source_plan(program, laws, len(specs))
    joint = _empty_joint("PASS") if result is None else result
    if _has_target_roots(program):
        return _joint_root_check(specs, nodes, contrast, original, plans, joint)
    for law, base, directions in plans:
        values = []
        parameters = []
        for index, (spec, node) in enumerate(zip(specs, nodes)):
            # Each component owns its centering/root dictionary and cache. The
            # scalar target value comes from the ORIGINAL matrix oracle.
            params = dict(base.law_scalars)
            params[spec.estimand.parameter_name] = base.values[index]
            memo: dict = {}
            component_values = []
            for point, probability in zip(law.support, law.probs):
                component_values.append(
                    _exact(eval_ir(node, dict(zip(law.coords, point)), law, params, cache=memo))
                    if probability > 0 else Fraction(0))
            values.append(component_values)
            parameters.append({name: str(value) for name, value in params.items()})
        means = [sum((p * value for p, value in zip(law.probs, component)), Fraction(0))
                 for component in values]
        covariance = [[sum((p * a * b for p, a, b in zip(law.probs, left, right)), Fraction(0))
                       - means[i] * means[j] for j, right in enumerate(values)]
                      for i, left in enumerate(values)]
        for index, mean in enumerate(means):
            if abs(mean) > _TOL:
                joint["failures"].append(f"[{law.label}] component {index} mean is {mean}")
        row = {"law": {"coordinates": list(law.coords),
                       "support": [[str(v) for v in point] for point in law.support],
                       "probabilities": [str(p) for p in law.probs], "label": law.label},
               "target_values": [str(value) for value in base.values],
               "candidate_parameters": parameters, "candidate_means": [str(v) for v in means],
               "covariance": [[str(value) for value in line] for line in covariance],
               "directions": []}
        for label, scores, steps in directions:
            pairings = [sum((p * value * score for p, value, score
                             in zip(law.probs, component, scores)), Fraction(0))
                        for component in values]
            estimates, errors, convergences = [], [], []
            for index, pairing in enumerate(pairings):
                estimate, by_step, central = _directional_derivative(
                    lambda perturbed, k=index: original(perturbed).values[k],
                    lambda t: law.tilted(scores, t), base.values[index], steps)
                if estimate is None or not central or any(value is None for value in by_step):
                    raise ValueError("a required original-target score direction was not completed")
                residuals = [abs(value - pairing) for value in by_step]
                converged = _converges(residuals, _TOL)
                estimates.append([str(value) for value in by_step])
                errors.append([str(value) for value in residuals])
                convergences.append(converged)
                if min(residuals) > _TOL and not converged:
                    joint["failures"].append(
                        f"[{law.label}] {label} component {index} derivative error {min(residuals)}")
            row["directions"].append({"label": label, "scores": [str(s) for s in scores],
                                      "step_sizes": [str(h) for h in steps],
                                      "score_pairings": [str(v) for v in pairings],
                                      "derivative_estimates": estimates, "errors": errors,
                                      "converged": convergences})
            joint["n_directions"] += 1
            joint["n_component_comparisons"] += len(nodes)
        if contrast is not None:
            row["contrast"] = {
                "target_value": str(sum((c * v for c, v in zip(contrast, base.values)), Fraction(0))),
                "candidate_mean": str(sum((c * v for c, v in zip(contrast, means)), Fraction(0))),
                "variance": str(sum((contrast[i] * covariance[i][j] * contrast[j]
                                     for i in range(len(nodes)) for j in range(len(nodes))), Fraction(0)))}
        joint["laws"].append(row)
    if joint["failures"]:
        joint["status"] = "FAIL"
        joint["reason"] = "candidate contradicts original matrix target checks"
    return joint


#: Joint-check entries computed FROM the candidates (their values at every
#: support point, means, covariances, score pairings, per-direction errors that
#: with the published target estimates give the pairings back): on a run with a
#: WITHHELD child -- refuted or incomplete alike -- they would publish the
#: withheld function on the law, so they are not serialised. The joint check's
#: status, its failure messages (pass/fail and the discrepancy that failed),
#: target values and convergence flags stay.
_WITHHELD_JOINT_PREFIXES = ("candidate", "covariance", "score_pairing", "variance")
_WITHHELD_JOINT_KEYS = frozenset({"errors"})


def _redact_withheld_joint(joint) -> None:
    """Output gate: keep the joint check's verdict and evidence, not the values
    of withheld candidates (the check itself already ran on the private payload)."""
    def redact(record):
        for key in list(record):
            if key.startswith(_WITHHELD_JOINT_PREFIXES) or key in _WITHHELD_JOINT_KEYS:
                record[key] = "[withheld]"
    for row in joint.get("laws", ()):
        redact(row)
        for direction in row.get("directions", ()):
            redact(direction)
        if isinstance(row.get("contrast"), dict):
            redact(row["contrast"])
            row["contrast"].pop("enclosures", None)
    joint["candidate_values_withheld"] = True


def _redact_for_withheld_children(children, joint) -> None:
    """Redact the joint record if any child's candidate was withheld.

    Design rule: a REFUTED child is no exception -- its values are the values of a
    withheld candidate, so they are not published either; the refutation stays
    visible through the joint check's status and failure messages."""
    if any(child.candidate_withheld for child in children or ()):
        _redact_withheld_joint(joint)


def _aggregate(child_reports, joint):
    statuses = [report.get("numerical_verification", {}).get("status", "ERROR")
                if isinstance(report.get("numerical_verification"), dict) else "ERROR"
                for report in child_reports]
    verdicts = [report.get("verdict") for report in child_reports]
    if ("FAIL" in statuses or joint["status"] == "FAIL" or joint.get("failures")
            or any(verdict in (pipeline.Verdict.NUMERICAL_VERIFICATION_FAILED,
                               pipeline.Verdict.INCONSISTENT_VERIFICATION_RESULTS)
                   for verdict in verdicts)):
        return "FAIL"
    # Output gate: a withheld child never yields an accepted matrix;
    # the matrix carries the explicit incomplete status. Checked AFTER the FAIL
    # branch, so it never turns a refutation into anything else.
    if any(report.get("candidate_withheld") for report in child_reports):
        return "INCOMPLETE"
    if ("ERROR" in statuses or joint["status"] == "ERROR"
            or pipeline.Verdict.DERIVATION_FAILED in verdicts):
        return "ERROR"
    if (any(status != "PASS" for status in statuses) or joint["status"] != "PASS"
            or any(verdict != pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY for verdict in verdicts)):
        return "UNSUPPORTED"
    if any(report["numerical_verification"].get("law_skips") for report in child_reports):
        return "UNSUPPORTED"
    return "PASS"


def run_matrix(
    spec: ProblemSpec, *, laws: Sequence[DiscreteLaw] | None = None,
    gaussian_point: GaussianMeanPoint | None = None, artifact_dir: Path | str = "artifacts",
    fixed_contrast: Sequence[Fraction | int | str] | None = None,
    candidate_overrides: Sequence[IRNode | None] | None = None,
) -> MatrixPipelineResult:
    """Run explicit matrix population checks, without changing scalar ``run``.

    Every supplied law and every positive-cell spanning direction must finish.
    The derivative checks use the scalar pipeline's finite-difference/convergence policy;
    exact arithmetic in these evaluations is not an exact derivative proof.
    Overrides exist only for finite-law mutation tests and never replace source
    bindings. The Gaussian backend instead requires a separate typed point and
    known-noise model; finite laws and candidate overrides are not its inputs.
    """
    if not isinstance(spec, ProblemSpec):
        raise TypeError("run_matrix requires a typed ProblemSpec")
    out = MatrixPipelineResult(spec)
    try:
        if spec.model.kind == "gaussian_fixed_rank":
            out.joint_numerical_verification = _gaussian_joint()
            if laws is not None:
                raise _Unsupported("Gaussian fixed-rank checks do not accept finite laws")
            if candidate_overrides is not None:
                raise _Unsupported("Gaussian fixed-rank candidate overrides are unsupported")
            if not isinstance(gaussian_point, GaussianMeanPoint):
                raise ValueError("Gaussian fixed-rank checks require a separate typed gaussian_point")
            spec.validate()
            if spec.estimand.kind != "expression":
                raise _Unsupported("Gaussian fixed-rank checks require the original expression matrix mean")
            model = spec.model.gaussian_fixed_rank
            if not isinstance(model, GaussianFixedRankModel):
                raise ValueError("Gaussian fixed-rank checks require the typed known-noise model")
            if tuple(name for name, _ in model.entry_layout) != spec.model.observation:
                raise ValueError("Gaussian entry layout must match the declared observation order")
            out.shape = model.shape
            program = spec.estimand.params["program"]
            try:
                _mean_components(program, spec.model.observation)
            except ValueError as exc:
                # Only this typed source recognizer establishes scope;
                # malformed points/charts/noise remain errors, never refusals
                # manufactured by a blanket catch around the Gaussian backend.
                raise _Unsupported(f"Gaussian matrix-mean source unsupported: {exc}") from exc
            out.fixed_contrast = _contrast(fixed_contrast, 4)
            out.gaussian_result = derive_gaussian_fixed_rank(
                program, model, gaussian_point,
                fixed_contrast=out.fixed_contrast)
            out.status = out.gaussian_result.status
            out.joint_numerical_verification = _gaussian_joint(out.gaussian_result.to_dict())
            return out
        if gaussian_point is not None:
            raise ValueError("gaussian_point is only supported by the Gaussian fixed-rank model")
        # Decide this route's scope before scalar admission, which also
        # rejects valid-but-deferred model/target combinations via SpecError.
        if spec.model.kind != "nonparametric" or spec.estimand.kind != "expression":
            raise _Unsupported("matrix checks require expression targets and a nonparametric model")
        spec.validate()
        program = spec.estimand.params["program"]
        out.shape = target_shape(program)
        if not out.shape:
            raise _Unsupported("scalar output uses pipeline.run; run_matrix requires an explicit matrix")
        if isinstance(laws, (str, bytes)) or not isinstance(laws, Sequence):
            raise ValueError("laws must be a nonempty finite sequence of DiscreteLaw records")
        laws = tuple(laws)
        if any(not isinstance(law, DiscreteLaw) or tuple(law.coords) != spec.model.observation
               for law in laws):
            raise ValueError("finite-law coordinates must match the declared observation order")
        size = out.shape[0] * out.shape[1]
        out.fixed_contrast = _contrast(fixed_contrast, size)
        if candidate_overrides is not None:
            if (isinstance(candidate_overrides, (str, bytes))
                    or not isinstance(candidate_overrides, Sequence)
                    or len(candidate_overrides) != size
                    or any(node is not None and not isinstance(node, IRNode)
                           for node in candidate_overrides)):
                raise ValueError("candidate_overrides must be an ordered component-length sequence of IR nodes or None")
        source_plan = _source_plan(program, laws, size)
        specs = _child_specs(spec)
        children = []
        for index, child_spec in enumerate(specs):
            children.append(pipeline.run(
                child_spec, laws=laws, artifact_dir=Path(artifact_dir) / f"component_{index}",
                refold=False, skip_formal=True, skip_continuous=True,
                structural_fingerprints=True,
                candidate_override=(candidate_overrides[index] if candidate_overrides is not None else None)))
            out.components = tuple(children)
        # Withholding an answer must not erase evidence this second, independent
        # checker needs: it examines the ORIGINAL child candidates
        # through the private payload, which no report serialises; a withheld
        # child still blocks aggregate acceptance in `_aggregate`.
        check_payloads = [getattr(child, "_withheld_check_payload", None)
                          or (child.candidate_node, child.raw_candidate_replay)
                          for child in children]
        if any(node is None or not replay for node, replay in check_payloads):
            raise _Unsupported("a scalar component produced no supported raw candidate/replay; inspect child reports")
        out.joint_numerical_verification = _empty_joint("PASS")
        _joint_check(
            program, specs, tuple(node for node, _replay in check_payloads), laws,
            out.fixed_contrast, source_plan=source_plan, result=out.joint_numerical_verification)
        _redact_for_withheld_children(children, out.joint_numerical_verification)
        out.status = _aggregate([child.to_dict() for child in children], out.joint_numerical_verification)
        if out.status != "PASS":
            out.error = "all scalar child checks AND all original-target joint checks must pass"
    except (SpecError, TargetError, ValueError, TypeError, KeyError, ZeroDivisionError,
            DiscreteLayerInapplicable) as exc:
        # DiscreteLayerInapplicable is the numeric layer's STRUCTURAL refusal
        # (e.g. a marginal density at a point on a finitely supported law). The
        # scalar layer already maps it to UNSUPPORTED; the joint original-target
        # check re-evaluates the same candidate nodes and must report the same
        # outcome instead of escaping as an exception.
        unavailable = ("UNSUPPORTED" if isinstance(exc, (_Unsupported, TargetBudgetExceeded,
                                                        TargetPrecisionInsufficient,
                                                        DiscreteLayerInapplicable)) else "ERROR")
        out.error = f"matrix source/check {unavailable.lower()} ({type(exc).__name__}): {exc}"
        # Retain any contradiction already observed, while accurately marking
        # the remaining joint work unavailable. An unavailable check cannot
        # erase an earlier scalar or joint falsification.
        out.joint_numerical_verification["status"] = unavailable
        out.joint_numerical_verification["reason"] = out.error
        # The joint check fills its record law by law, so rows of a child
        # withheld as incomplete may already be in it when it raises.
        _redact_for_withheld_children(out.components, out.joint_numerical_verification)
        out.status = _aggregate([child.to_dict() for child in out.components],
                                out.joint_numerical_verification)
    return out


def _replay_gaussian_matrix_report(
    report: Mapping[str, Any], spec: ProblemSpec,
) -> tuple[ProblemSpec, tuple[IRNode, ...]]:
    """Bind the public source, then compare complete canonical fresh records."""
    if type(report.get("version")) is not int:
        raise ValueError("Gaussian matrix replay version must be an integer")
    if spec.model.kind != "gaussian_fixed_rank" or spec.estimand.kind != "expression":
        raise ValueError("Gaussian backend disagrees with the declared source model/target")
    model = spec.model.gaussian_fixed_rank
    if not isinstance(model, GaussianFixedRankModel):
        raise ValueError("Gaussian replay requires the typed known-noise model")
    saved = report.get("gaussian_record")
    if type(saved) is not dict:
        raise ValueError("Gaussian matrix replay requires a complete Gaussian record")
    if (_json(saved.get("source_program")) != _json(spec.estimand.params["program"].to_dict())
            or _json(saved.get("model")) != _json(model.to_dict())
            or tuple(name for name, _ in model.entry_layout) != spec.model.observation):
        raise ValueError("Gaussian source/model/layout binding disagrees with public specification")
    actual = replay_gaussian_fixed_rank_report(saved)
    # The internal API compares Python dictionaries, where bools
    # equal 0/1. The public JSON boundary additionally preserves exact JSON types.
    actual_record = actual.to_dict()
    if _json(actual_record) != _json(saved):
        raise ValueError("Gaussian record disagrees with canonical fresh replay")
    contrast = _contrast(actual_record["fixed_contrast"], 4)
    fresh = MatrixPipelineResult(
        spec=spec, status=actual.status, shape=model.shape,
        joint_numerical_verification=_gaussian_joint(actual_record),
        fixed_contrast=contrast, gaussian_result=actual)
    if _json(fresh.to_dict()) != _json(dict(report)):
        raise ValueError("Gaussian public source/point/component/contrast/scope record binding mismatch")
    return spec, actual.candidates


def replay_matrix_report(report: Mapping[str, Any]) -> tuple[ProblemSpec, tuple[IRNode, ...]]:
    """Rebuild mappings, replay raw candidates, and repeat joint numerical checks.

    This checks internal agreement and reruns numerical falsification on the
    recorded finite laws. It neither authenticates evidence nor proves any
    derivative, formal, efficiency, sampling-design or inference claim.
    """
    if not isinstance(report, Mapping):
        raise ValueError("matrix replay requires a report object")
    body = {key: value for key, value in report.items() if key != "matrix_record_sha256"}
    if report.get("matrix_record_sha256") != _digest(body):
        raise ValueError("matrix envelope record hash mismatch")
    if body.get("version") != 1 or body.get("kind") != "matrix_pipeline":
        raise ValueError("unsupported matrix report version/kind")
    spec = ProblemSpec.from_dict(body.get("source_spec"))
    spec.validate()
    source = spec_record(spec)
    if (_json(source) != _json(body.get("source_spec"))
            or body.get("source_spec_sha256") != _digest(source)):
        raise ValueError("matrix source specification is noncanonical or its hash disagrees")
    if "backend" in body:
        if body["backend"] != "gaussian_fixed_rank":
            raise ValueError("unsupported matrix replay backend")
        return _replay_gaussian_matrix_report(report, spec)
    if spec.model.kind != "nonparametric" or spec.estimand.kind != "expression":
        raise ValueError("matrix replay requires expression/nonparametric source")
    program = spec.estimand.params["program"]
    shape = target_shape(program)
    if _json(body.get("source_domain_requirements", [])) != _json(
            pipeline._source_domain_requirements(spec)):
        raise ValueError("matrix source domain requirements disagree with original source")
    if (not shape or _json(body.get("shape")) != _json(list(shape))
            or _json(body.get("ordered_indices")) != _json([list(i) for i in _indices(shape)])):
        raise ValueError("matrix shape or component order disagrees with original source")
    specs = _child_specs(spec)
    entries = body.get("components")
    if not isinstance(entries, list) or len(entries) != len(specs):
        raise ValueError("matrix replay requires every ordered scalar component")
    # Validate ALL mappings before replaying even the first child.
    for index, child_spec, entry in zip(_indices(shape), specs, entries):
        expected = spec_record(child_spec)
        if (not isinstance(entry, dict) or _json(entry.get("index")) != _json(list(index))
                or _json(entry.get("source_spec")) != _json(expected)
                or entry.get("source_spec_sha256") != _digest(expected)):
            raise ValueError("matrix child source/index mapping disagrees with original source")
        child = entry.get("report")
        if (not isinstance(child, dict) or _json(child.get("source_spec")) != _json(expected)
                or _json(child.get("sampling_design_scope")) != _json(_scope(child_spec))
                or not isinstance(child.get("candidate"), dict)
                or entry.get("candidate_sha256") != child["candidate"].get("sha256")):
            raise ValueError("matrix child candidate/source/design mapping mismatch")
    if (_json(body.get("sampling_design_scope")) != _json(_scope(spec))
            or body.get("formal_verification") != _FORMAL
            or any(body.get(key) is not value for key, value in _ASSURANCES.items())):
        raise ValueError("matrix scope claim disagrees with supported population-only contract")
    nodes = []
    for child_spec, entry in zip(specs, entries):
        replayed_spec, node = pipeline.replay_raw_report(entry["report"])
        if (spec_record(replayed_spec) != spec_record(child_spec)
                or candidate_hash(node) != entry["candidate_sha256"]):
            raise ValueError("matrix child raw replay mapping mismatch")
        nodes.append(node)
    saved_joint = body.get("joint_numerical_verification")
    if not isinstance(saved_joint, dict) or not isinstance(saved_joint.get("laws"), list):
        raise ValueError("matrix replay lacks joint finite-law evidence")
    laws = []
    try:
        for row in saved_joint["laws"]:
            law = row["law"]
            laws.append(DiscreteLaw(tuple(law["coordinates"]),
                                    tuple(tuple(_exact(v) for v in point) for point in law["support"]),
                                    tuple(_exact(p) for p in law["probabilities"]), law["label"]))
        if any(law.coords != spec.model.observation for law in laws):
            raise ValueError("replayed law coordinates disagree with original model")
        contrast = _contrast(body.get("fixed_contrast"), len(specs))
        fresh_joint = _joint_check(program, specs, tuple(nodes), tuple(laws), contrast)
    except (TargetError, ValueError, TypeError, KeyError, ZeroDivisionError) as exc:
        raise ValueError(f"matrix replay could not complete original-target checks: {exc}") from exc
    if _json(fresh_joint) != _json(saved_joint):
        raise ValueError("matrix joint numerical/covariance/contrast record disagrees with fresh replay")
    status = _aggregate([entry["report"] for entry in entries], fresh_joint)
    verdict = MatrixPipelineResult(spec, status=status).verdict
    if body.get("status") != status or body.get("verdict") != verdict:
        raise ValueError("matrix aggregate status disagrees with child and joint evidence")
    return spec, tuple(nodes)
