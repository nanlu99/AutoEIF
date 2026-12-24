"""Conservative fixed-horizon concentration for compiled finite-history tables.

The observed estimator averages the pseudo-outcomes U_t=D_t+Psi, without taking
a population law, true Psi, candidate EIF, or estimated variance as input.
Known experimental propensities cancel arbitrary past-only nuisance errors.
Coverage is conditional on the DECLARED stable finite experiment actually
generating the observations, including declared outcome levels that contain every possible outcome and a
fixed horizon/confidence level. Parsing tables or seeing a trajectory cannot
authenticate those assumptions. This is not CLT/Wald/anytime inference, a
sequential efficiency claim, or a Lean theorem.

Bounds traverse the compiled complete behavior/nuisance tables; no trajectory
tree is built. Every declared outcome and history contributes, even when
unobserved or assigned zero mass by some population. Logarithms use exact
range reduction and 64 atanh terms with a rational remainder bound. Integer
square roots round the final radius UP to a 1e-12 grid; no float log/sqrt occurs.
The finite-history contract's work limits apply, with a separate 12000-bit arithmetic
limit to keep exact arithmetic and decimal serialization bounded. Resource
refusal is not a mathematical failure. Hashes bind records, not their author.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt
from typing import Any

from .bundle import spec_record
from .sampling_finite import (
    FiniteHistoryEvaluationError,
    _canonical,
    _digest,
    _replay_exact,
    _replay_json,
    _replay_object,
)
from .sampling_finite_contract import (
    FiniteHistoryContract,
    FiniteHistoryResourceLimit,
    History,
    compile_finite_history_contract,
)
from .spec import ProblemSpec
from .target import TargetError, _fixed_rational

_TERMS = 64
_GRID_DENOMINATOR = 10**12
_ARITHMETIC_BITS = 12_000
_ZERO = Fraction(0)
_REPORT_KEYS = {
    "version", "status", "scope", "assumption_status", "assumptions", "source_spec",
    "source_spec_sha256", "sampling_design", "sampling_design_sha256", "trajectory",
    "trajectory_sha256", "alpha", "horizon", "round_values", "round_bounds", "estimate",
    "radius_upper", "interval_lower", "interval_upper", "coverage_lower_bound",
    "radius_formula", "precision", "anytime_valid", "clt_established",
    "sequential_efficiency_established", "design_validity_established", "formal_verification",
    "fixed_time_record_sha256",
}


def _bounded(value: Fraction) -> Fraction:
    if max(abs(value.numerator).bit_length(), value.denominator.bit_length()) > _ARITHMETIC_BITS:
        raise FiniteHistoryResourceLimit(
            "fixed-time exact arithmetic exceeds the 12000-bit resource/serialization limit")
    return value


def _text(value: Fraction) -> str:
    return str(_bounded(value))


def _exact(value: Any, path: str) -> Fraction:
    if type(value) not in (int, Fraction):
        raise FiniteHistoryEvaluationError(
            f"{path}: exact Fraction or integer required, not floats/bools")
    try:
        return _fixed_rational(value)
    except TargetError as exc:
        raise FiniteHistoryEvaluationError(f"{path}: invalid exact rational: {exc}") from exc


def _confidence(alpha: Any) -> Fraction:
    result = _exact(alpha, "alpha")
    if not 0 < result < 1:
        raise FiniteHistoryEvaluationError(
            "alpha confidence failure probability must satisfy 0<alpha<1")
    return result


def _trajectory(value: Any, contract: FiniteHistoryContract) -> History:
    if type(value) not in (tuple, list) or len(value) != contract.horizon:
        raise FiniteHistoryEvaluationError(
            "trajectory must contain exactly the declared horizon triples")
    levels = (contract.levels.context, contract.levels.action, contract.levels.outcome)
    result = []
    for t, row in enumerate(value, 1):
        if type(row) not in (tuple, list) or len(row) != 3:
            raise FiniteHistoryEvaluationError(
                f"trajectory round {t}: expected a role-order triple")
        triple = tuple(_exact(entry, f"trajectory round {t}") for entry in row)
        if any(entry not in allowed for entry, allowed in zip(triple, levels)):
            raise FiniteHistoryEvaluationError(f"trajectory round {t}: undeclared level")
        result.append((triple[0], triple[1], triple[2]))
    return tuple(result)


def _table_values(
    contract: FiniteHistoryContract, trajectory: History,
) -> tuple[tuple[Fraction, ...], tuple[tuple[Fraction, Fraction], ...]]:
    """One traversal of the declared rows; no population/reachability walk."""
    eta = contract.target_table()  # The table's (action, context) key order.
    fitted = {(row.round, row.history): {(v.x, v.a): v.value for v in row.values}
              for row in contract.nuisance}
    bounds: dict[int, tuple[Fraction, Fraction]] = {}
    observed: dict[int, Fraction] = {}
    for row in contract.behavior:
        estimates = fitted[row.round, row.history]
        augmentation = _bounded(sum((eta[a, row.x] * estimates[row.x, a]
                                     for a in contract.levels.action), _ZERO))
        current = trajectory[row.round - 1]
        matching_prefix = row.history == trajectory[:row.round - 1] and row.x == current[0]
        for a, probability in zip(contract.levels.action, row.probabilities):
            weight = eta[a, row.x] / probability  # Strictly positive pi checked by compiler.
            for y in contract.levels.outcome:
                value = _bounded(augmentation + weight * (y - estimates[row.x, a]))
                if row.round in bounds:
                    lower, upper = bounds[row.round]
                    bounds[row.round] = min(lower, value), max(upper, value)
                else:
                    bounds[row.round] = value, value
                if matching_prefix and a == current[1] and y == current[2]:
                    observed[row.round] = value
    # The compiler has already proved complete finite-table coverage. Fail
    # closed if a table/compiler interface violates that invariant.
    rounds = tuple(range(1, contract.horizon + 1))
    if set(bounds) != set(rounds) or set(observed) != set(rounds):
        raise FiniteHistoryEvaluationError("trajectory/table coverage mismatch")
    return tuple(observed[t] for t in rounds), tuple(bounds[t] for t in rounds)


def _unit_log_interval(u: Fraction) -> tuple[Fraction, Fraction]:
    """Log u for 1<=u<=2; positive atanh tail bounded by a geometric series."""
    if not 1 <= u <= 2:
        raise FiniteHistoryEvaluationError("log range-reduction invariant failed")
    z = (u - 1) / (u + 1)
    z_squared = z * z
    power, lower = z, _ZERO
    for j in range(_TERMS):
        lower = _bounded(lower + 2 * power / (2 * j + 1))
        power = _bounded(power * z_squared)
    # power=z^(2N+1); all omitted odd denominators are >=2N+1.
    remainder = _bounded(2 * power / ((2 * _TERMS + 1) * (1 - z_squared)))
    return lower, _bounded(lower + remainder)


def _log_interval(alpha: Fraction) -> tuple[Fraction, Fraction, dict[str, Any]]:
    argument = 2 / alpha
    # argument>2. Bit lengths locate a binary scale up to one correction.
    k = argument.numerator.bit_length() - argument.denominator.bit_length()
    reduced = argument / (1 << k)
    if reduced < 1:
        k -= 1
        reduced *= 2
    elif reduced >= 2:
        k += 1
        reduced /= 2
    if k < 1 or not 1 <= reduced < 2:
        raise FiniteHistoryEvaluationError("alpha log range-reduction invariant failed")
    two_lower, two_upper = _unit_log_interval(Fraction(2))
    unit_lower, unit_upper = _unit_log_interval(reduced)
    lower = _bounded(k * two_lower + unit_lower)
    upper = _bounded(k * two_upper + unit_upper)
    precision = {
        "method": "rational_atanh_log_integer_sqrt_upper", "log_terms": _TERMS,
        "radius_grid": str(Fraction(1, _GRID_DENOMINATOR)),
        "log_argument": _text(argument), "range_reduction_power": k,
        "reduced_argument": _text(reduced), "log_two_lower": _text(two_lower),
        "log_two_upper": _text(two_upper), "reduced_log_lower": _text(unit_lower),
        "reduced_log_upper": _text(unit_upper), "log_lower": _text(lower),
        "log_upper": _text(upper), "arithmetic_bit_limit": _ARITHMETIC_BITS,
    }
    return lower, upper, precision


def _radius_upper(square_upper: Fraction) -> Fraction:
    """Smallest grid multiple whose square bounds the rational upper input."""
    scaled = _bounded(square_upper * _GRID_DENOMINATOR**2)
    if scaled < 0:
        raise FiniteHistoryEvaluationError("negative radius square invariant failed")
    root = isqrt(scaled.numerator // scaled.denominator)
    if root**2 * scaled.denominator < scaled.numerator:
        root += 1
    return Fraction(root, _GRID_DENOMINATOR)


@dataclass(frozen=True)
class FixedTimeResult:
    """Detached exact calculation, qualified by the recorded experiment assumptions."""

    status: str
    round_values: tuple[Fraction, ...]
    round_bounds: tuple[tuple[Fraction, Fraction], ...]
    estimate: Fraction
    radius_upper: Fraction
    interval_lower: Fraction
    interval_upper: Fraction
    _record_json: str

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self._record_json)


def _evaluate(
    spec: ProblemSpec, contract: FiniteHistoryContract, trajectory: History, alpha: Fraction,
) -> FixedTimeResult:
    values, bounds = _table_values(contract, trajectory)
    total, width_sum = _ZERO, _ZERO
    for value, (lower, upper) in zip(values, bounds):
        total = _bounded(total + value)
        width_sum = _bounded(width_sum + (upper - lower)**2)
    estimate = total / contract.horizon
    _, log_upper, precision = _log_interval(alpha)
    square_upper = _bounded(log_upper * width_sum / (2 * contract.horizon**2))
    radius = _radius_upper(square_upper)
    lower, upper = estimate - radius, estimate + radius
    report: dict[str, Any] = {
        "version": 1, "status": "PASS",
        "scope": "fixed_horizon_under_declared_finite_experiment",
        "assumption_status": "DECLARED_NOT_AUTHENTICATED",
        "assumptions": [
            "fresh_iid_contexts", "stable_outcome_conditionals", "fixed_target_policy",
            "declared_behavior_is_the_known_recorded_generating_policy",
            "declared_context_and_action_levels_cover_the_experiment",
            "declared_outcome_levels_contain_all_possible_outcomes",
            "complete_past_only_nuisance_tables", "fixed_precommitted_horizon_and_alpha",
        ],
        "source_spec": spec_record(spec, typed_stages=True),
        "sampling_design": contract.to_dict(),
        "trajectory": [[_text(value) for value in row] for row in trajectory],
        "alpha": _text(alpha), "horizon": contract.horizon,
        "round_values": [_text(value) for value in values],
        "round_bounds": [[_text(lo), _text(hi)] for lo, hi in bounds],
        "estimate": _text(estimate), "radius_upper": _text(radius),
        "interval_lower": _text(lower), "interval_upper": _text(upper),
        "coverage_lower_bound": _text(1 - alpha),
        "radius_formula": {"kind": "two_sided_hoeffding_azuma", "alpha": _text(alpha),
                           "sum_width_squares": _text(width_sum), "horizon": contract.horizon},
        "precision": precision, "anytime_valid": False, "clt_established": False,
        "sequential_efficiency_established": False, "design_validity_established": False,
        "formal_verification": {"status": "UNSUPPORTED",
                                "reason": "No Lean concentration certificate is supplied."},
    }
    for field in ("source_spec", "sampling_design", "trajectory"):
        report[field + "_sha256"] = _digest(_canonical(report[field]))
    report["fixed_time_record_sha256"] = _digest(_canonical(report))
    return FixedTimeResult(
        "PASS", values, bounds, estimate, radius, lower, upper, _canonical(report))


def fixed_time_interval(
    spec: ProblemSpec, trajectory: Sequence[Sequence[Fraction]], *, alpha: Fraction,
    max_leaves: int = 4096,
) -> FixedTimeResult:
    """Average observed U_t and return an outward-conservative fixed-time interval.

    Requires the known-propensity, stable finite-history contract.
    Bounds cover ALL declared branches. No nuisance consistency requirement is
    imposed; arbitrary finite past-only values are valid. The routine cannot
    infer true population support or authenticate propensities from a sample.
    """
    confidence = _confidence(alpha)
    contract = compile_finite_history_contract(spec, max_leaves=max_leaves)
    if spec.inference_request is not None and spec.inference_request.mode == "anytime":
        raise FiniteHistoryEvaluationError("fixed-time interval cannot fulfill an anytime request")
    return _evaluate(spec, contract, _trajectory(trajectory, contract), confidence)


def replay_fixed_time_report(report: dict, *, max_leaves: int = 4096) -> FixedTimeResult:
    """Validate plain JSON and recompute every field, including precision and claims."""
    _replay_json(report)  # The bounded metadata checker shared with the other replays.
    saved = _replay_object(report, _REPORT_KEYS, "fixed-time replay record")
    try:
        for field in ("source_spec", "sampling_design", "trajectory"):
            if _digest(_canonical(saved[field])) != saved[field + "_sha256"]:
                raise FiniteHistoryEvaluationError(f"replay {field} identity binding mismatch")
        body = {key: value for key, value in saved.items() if key != "fixed_time_record_sha256"}
        if _digest(_canonical(body)) != saved["fixed_time_record_sha256"]:
            raise FiniteHistoryEvaluationError("replay fixed-time record identity mismatch")
        source = ProblemSpec.from_dict(saved["source_spec"])
        if _canonical(spec_record(source, typed_stages=True)) != _canonical(saved["source_spec"]):
            raise FiniteHistoryEvaluationError("replay source specification is noncanonical")
        # Preflight declared work once before decoding the observed trajectory.
        contract = compile_finite_history_contract(source, max_leaves=max_leaves)
        if _canonical(contract.to_dict()) != _canonical(saved["sampling_design"]):
            raise FiniteHistoryEvaluationError("replay sampling design disagrees with source")
        raw_path = saved["trajectory"]
        if type(raw_path) is not list or len(raw_path) != contract.horizon:
            raise FiniteHistoryEvaluationError("replay trajectory/horizon binding mismatch")
        path = []
        for t, row in enumerate(raw_path, 1):
            if type(row) is not list or len(row) != 3:
                raise FiniteHistoryEvaluationError(
                    "replay trajectory requires role-order JSON triples")
            path.append(tuple(_replay_exact(value, f"replay trajectory round {t}")
                              for value in row))
        alpha = _confidence(_replay_exact(saved["alpha"], "replay alpha"))
        if source.inference_request is not None and source.inference_request.mode == "anytime":
            raise FiniteHistoryEvaluationError("replay cannot promote fixed-time to anytime")
        fresh = _evaluate(source, contract, _trajectory(path, contract), alpha)
        # Canonical JSON distinguishes False from 0, rejects unknown nested
        # fields, and binds all derived values rather than trusting a rehash.
        if _canonical(fresh.to_dict()) != _canonical(saved):
            raise FiniteHistoryEvaluationError(
                "replay record disagrees with complete fresh evaluation")
        return fresh
    except FiniteHistoryResourceLimit:
        raise
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise FiniteHistoryEvaluationError(f"fixed-time replay binding failed: {exc}") from exc
