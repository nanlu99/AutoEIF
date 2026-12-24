"""Fixed-dimension Gaussian rank-stratum calculations with exact rational moments.

The mean is unknown; ``LowRankGaussianPoint`` supplies only its evaluation point.
The real statistical model is fully observed, has exact rank r, and has fixed
known SPD covariance in explicit row-major observation coordinates. Dimensions
are bounded by the target language (four per axis), not by geometry.
Symbolic target differentiation is not proved in Lean. Exact moment checks are numerical
evidence; this module alone supplies no Lean certificate or asymptotic theorem.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import sympy as sp

from .gaussian_fixed_rank import (
    Matrix,
    _affine_coefficients,
    _affine_ir,
    _digest,
    _identity,
    _inverse_spd,
    _json,
    _multiply,
    _sequence,
    _spd,
    _strings,
    _transpose,
)
from .ir import IRNode, candidate_hash, raw_to_json
from .projection import SingularSystemError, _solve_exact
from .target import MAX_MATRIX_AXIS, Node, TargetProgram, parse_program, target_shape
from .target_lower import _check_arithmetic_budget

__all__ = [
    "LowRankGaussianModel", "LowRankGaussianPoint", "LowRankGaussianResult",
    "derive_lowrank_gaussian", "replay_lowrank_gaussian_report",
]

_ZERO = Fraction(0)
_MAX_RATIONAL_BITS = 1024


def _exact(value: Any) -> Fraction:
    """Admit the same bounded rationals in memory and in canonical JSON strings.

    The textual cap is conservative: a numerator and denominator with at most
    1024 bits each always fit, including their signs and separator. The bit
    bound is checked after parsing; text length alone is not a value bound.
    """
    if type(value) is Fraction:
        result = value
    elif type(value) is int:
        result = Fraction(value)
    elif (type(value) is str and len(value) <= 2 * _MAX_RATIONAL_BITS + 3
          and re.fullmatch(r"[+-]?[0-9]+(?:/[+-]?[0-9]+)?", value)):
        try:
            result = Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError("invalid exact rational") from exc
    else:
        raise ValueError("expected exact rational inputs; float evaluation is unsupported")
    if max(abs(result.numerator).bit_length(), result.denominator.bit_length()) > _MAX_RATIONAL_BITS:
        raise ValueError("exact rational input exceeds the 1024-bit resource bound")
    return result


def _rectangular(value: Any, rows: int, cols: int, label: str) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(tuple(_exact(entry) for entry in _sequence(row, cols, label))
                 for row in _sequence(value, rows, label))


def _inverse(matrix: Matrix) -> Matrix:
    """Invert a nonsingular chart pivot, which need not be symmetric or positive."""
    identity = _identity(len(matrix))
    singular = "declared chart pivot is singular; choose an explicit valid rechart"
    try:
        inverse = _transpose([_solve_exact(matrix, column) for column in identity])
    except SingularSystemError:
        raise ValueError(singular) from None
    if _multiply(matrix, inverse) != identity:
        raise ValueError(singular)
    return inverse


@dataclass(frozen=True)
class LowRankGaussianModel:
    """A fully observed Gaussian experiment with an exact-rank unknown mean.

    The chart permutations select the leading r by r pivot after permutation.
    They do not change the observation layout or the covariance coordinates.
    ``observation_scheme`` is an admission guard, not an adaptive-design model.
    """

    shape: tuple[int, int]
    rank: int
    entry_layout: tuple[tuple[str, tuple[int, int]], ...]
    known_covariance: tuple[tuple[Fraction, ...], ...]
    row_permutation: tuple[int, ...] = ()
    column_permutation: tuple[int, ...] = ()
    observation_scheme: str = "fully_observed"

    def __post_init__(self) -> None:
        shape = _sequence(self.shape, 2, "shape")
        if any(type(axis) is not int or not 1 <= axis <= MAX_MATRIX_AXIS for axis in shape):
            raise ValueError("shape exceeds supported engineering limit: axes must be 1 through 4")
        m, n = shape
        if type(self.rank) is not int or not 1 <= self.rank <= min(m, n):
            raise ValueError("exact rank must lie between 1 and min(shape)")
        if self.observation_scheme != "fully_observed":
            raise ValueError("only fully_observed Gaussian observations are supported; "
                             "completion and adaptive entry sampling need an observation model")
        object.__setattr__(self, "shape", shape)
        layout = []
        for k, entry in enumerate(_sequence(self.entry_layout, m * n, "entry layout")):
            name, raw_index = _sequence(entry, 2, "entry layout pair")
            index = _sequence(raw_index, 2, "entry layout index")
            if (type(name) is not str or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name)
                    or any(type(i) is not int for i in index) or index != divmod(k, n)):
                raise ValueError("entry layout requires unique names at explicit row-major indices")
            layout.append((name, index))
        if len({name for name, _ in layout}) != m * n:
            raise ValueError("entry layout coordinate names must be unique")
        object.__setattr__(self, "entry_layout", tuple(layout))
        covariance = _rectangular(self.known_covariance, m * n, m * n, "covariance shape")
        _spd([list(row) for row in covariance], "known covariance")
        object.__setattr__(self, "known_covariance", covariance)
        for key, size in (("row_permutation", m), ("column_permutation", n)):
            raw = getattr(self, key)
            permutation = _sequence(raw if raw else tuple(range(size)), size, "chart permutation")
            if any(type(i) is not int for i in permutation) or set(permutation) != set(range(size)):
                raise ValueError("chart permutations must permute the declared axes")
            object.__setattr__(self, key, permutation)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "lowrank_gaussian", "version": 1, "shape": list(self.shape),
                "rank": self.rank,
                "entry_layout": [[name, list(index)] for name, index in self.entry_layout],
                "known_covariance": _strings(self.known_covariance),
                "row_permutation": list(self.row_permutation),
                "column_permutation": list(self.column_permutation),
                "observation_scheme": self.observation_scheme}


@dataclass(frozen=True)
class LowRankGaussianPoint:
    """A rational evaluation point in the real rank stratum, separate from its model."""

    mean: tuple[tuple[Fraction, ...], ...]

    def __post_init__(self) -> None:
        if (not isinstance(self.mean, Sequence) or isinstance(self.mean, (str, bytes))
                or not 1 <= len(self.mean) <= MAX_MATRIX_AXIS):
            raise ValueError("mean point requires 1 through 4 rows")
        first = self.mean[0]
        if (not isinstance(first, Sequence) or isinstance(first, (str, bytes))
                or not 1 <= len(first) <= MAX_MATRIX_AXIS):
            raise ValueError("mean point requires 1 through 4 columns")
        object.__setattr__(self, "mean", _rectangular(self.mean, len(self.mean), len(first),
                                                    "mean point shape"))

    def to_dict(self) -> dict[str, Any]:
        return {"mean": _strings(self.mean)}


def _rank_chart(model: LowRankGaussianModel, point: LowRankGaussianPoint) -> tuple[Matrix, dict]:
    m, n = model.shape
    r = model.rank
    if len(point.mean) != m or len(point.mean[0]) != n:
        raise ValueError("mean point shape does not match the declared model")
    rows, cols = model.row_permutation, model.column_permutation
    reordered = [[point.mean[i][j] for j in cols] for i in rows]
    a = [row[:r] for row in reordered[:r]]
    inverse = _inverse(a)
    # The r by r invertible pivot gives rank >= r. The Schur identity gives rank <= r.
    right = [row[r:] for row in reordered[:r]]
    bottom = [row[:r] for row in reordered[r:]]
    left_factor = _multiply(bottom, inverse) if m > r else []
    right_factor = _multiply(inverse, right) if n > r else [[] for _ in range(r)]
    dependent = _multiply(left_factor, right) if m > r and n > r else []
    if m > r and n > r and dependent != [row[r:] for row in reordered[r:]]:
        raise ValueError("mean point does not have the declared exact rank")
    indices = [(i, j) for i in range(r) for j in range(r)]
    indices += [(i, j) for i in range(r) for j in range(r, n)]
    indices += [(i, j) for i in range(r, m) for j in range(r)]
    basis = [[_ZERO] * len(indices) for _ in range(m * n)]
    for k, (i, j) in enumerate(indices):
        basis[n * rows[i] + cols[j]][k] = Fraction(1)
        for u in range(r, m):
            for v in range(r, n):
                if i < r and j < r:
                    value = -left_factor[u - r][i] * right_factor[j][v - r]
                elif i < r:
                    value = left_factor[u - r][i] if v == j else _ZERO
                else:
                    value = right_factor[j][v - r] if u == i else _ZERO
                basis[n * rows[u] + cols[v]][k] = value
    chart = {"kind": "Schur_complement_rank_chart", "dimension": r * (m + n - r),
             "coordinate_order": "A_row_major_then_R_row_major_then_S_row_major",
             "free_physical_indices": [[rows[i], cols[j]] for i, j in indices],
             "point_coordinates": [str(reordered[i][j]) for i, j in indices],
             "pivot_inverse": _strings(inverse),
             "real_path": "[[A+t*dA,R+t*dR],[S+t*dS,(S+t*dS)*(A+t*dA)^(-1)*(R+t*dR)]]",
             "domain": "det(A+t*dA) != 0", "exact_rank": r}
    return basis, chart


def _fraction(value: Any) -> Fraction:
    value = sp.cancel(value)
    if value.is_Rational is not True:
        raise ValueError("target or derivative is undefined or not rational at the supplied point")
    return Fraction(int(value.p), int(value.q))


def _compile_target(
    program: TargetProgram, model: LowRankGaussianModel, point: LowRankGaussianPoint,
) -> tuple[list[Fraction], Matrix, dict[str, Any]]:
    """Compile the original AST to a smooth function of the mean, then differentiate.

    Every source node is visited, including entries later discarded by trace or
    multiplication by zero. Thus symbolic cancellation cannot erase a domain
    failure. Expectations accept affine observation integrands only.
    """
    if not isinstance(program, TargetProgram) or program.laws:
        raise ValueError("Gaussian targets require a current-law TargetProgram without fixed laws")
    _check_arithmetic_budget(program)
    shape = target_shape(program)
    names = tuple(name for name, _ in model.entry_layout)
    mean_symbols = tuple(sp.Dummy(f"mean_{i}", real=True) for i in range(len(names)))
    observations = tuple(sp.Dummy(f"observation_{i}", real=True) for i in range(len(names)))
    mean = [value for row in point.mean for value in row]
    substitution = dict(zip(mean_symbols, (sp.Rational(v.numerator, v.denominator) for v in mean)))
    definitions = dict(program.definitions)
    conditions: list[dict[str, Any]] = []

    def entries(value: Any) -> list[Any]:
        return list(value) if isinstance(value, sp.MatrixBase) else [value]

    observation_set = frozenset(observations)
    degrees: dict[Any, int] = {}

    def observation_degree(value: Any) -> int:
        """Bound at two without polynomial expansion; two means outside this slice.

        Constructor simplifications such as x**2 - x**2 are already retained.
        Expanding nonlinear expressions in search of cancellations is not an
        admission rule for this affine-expectation backend.
        """
        if value in degrees:
            return degrees[value]
        if len(degrees) >= 4096:
            raise ValueError("Gaussian affine-integrand work budget exceeded")
        if value in observation_set:
            result = 1
        elif value.free_symbols.isdisjoint(observation_set):
            result = 0
        elif value.is_Add:
            result = max(observation_degree(child) for child in value.args)
        elif value.is_Mul:
            result = min(2, sum(observation_degree(child) for child in value.args))
        elif value.is_Pow and value.exp.is_Integer and value.exp >= 0:
            result = min(2, observation_degree(value.base) * int(value.exp))
        else:
            result = 2
        degrees[value] = result
        return result

    def require_nonzero(value: Any, path: tuple[int | str, ...], kind: str) -> None:
        if value.free_symbols.intersection(observations):
            raise ValueError("observation-dependent denominators are outside affine Gaussian expectations")
        at_point = _fraction(value.subs(substitution))
        if at_point == 0:
            raise ValueError(f"{kind} is zero at the evaluation point")
        conditions.append({"source_path": list(path), "kind": kind,
                           "value_at_point": str(at_point), "condition": "nonzero locally"})

    def visit(node: Node, averaging: bool = False, path: tuple[int | str, ...] = ()) -> Any:
        if node.op == "ref":
            return visit(definitions[node.name], averaging, path + (node.name,))
        if node.op == "const":
            return sp.Rational(node.value.numerator, node.value.denominator)
        if node.op == "coord":
            if not averaging or node.name not in names:
                raise ValueError("target coordinates must be model coordinates inside full expectations")
            return observations[names.index(node.name)]
        if node.op == "expectation":
            if averaging or node.law != "P" or tuple(node.over) != names:
                raise ValueError("expectations require explicit full model coordinate order and current P; "
                                 "nested or partial expectations are unsupported")
            child = visit(node.args[0], True, path + (0,))
            output = []
            for item in entries(child):
                if observation_degree(item) > 1:
                    raise ValueError("only structurally affine observation integrands are supported")
                try:
                    polynomial = sp.Poly(item, *observations)
                except sp.PolynomialError as exc:
                    raise ValueError("only affine observation integrands are supported") from exc
                if polynomial.total_degree() > 1:
                    raise ValueError("only affine observation integrands are supported")
                output.append(item.xreplace(dict(zip(observations, mean_symbols))))
            return sp.Matrix(child.rows, child.cols, output) if isinstance(child, sp.MatrixBase) else output[0]
        if node.op in {"conditional_expectation", "root", "parameter"}:
            raise ValueError(f"Gaussian target operator {node.op} is unsupported")
        children = [visit(child, averaging, path + (i,)) for i, child in enumerate(node.args)]
        if node.op == "stack":
            return sp.Matrix(node.shape[0], node.shape[1], children)
        if node.op == "add":
            result = children[0]
            for child in children[1:]:
                result += child
            return result
        if node.op == "sub":
            return children[0] - children[1]
        if node.op == "mul":
            return sp.prod(children)
        if node.op == "div":
            require_nonzero(children[1], path, "denominator")
            return children[0] / children[1]
        if node.op == "pow":
            if node.power < 0:
                require_nonzero(children[0], path, "negative_power_base")
            return children[0] ** node.power
        if node.op == "transpose":
            return children[0].T
        if node.op == "outer":
            return children[0] * children[1].T
        if node.op == "matmul":
            return children[0] * children[1]
        if node.op == "trace":
            return sp.trace(children[0])
        if node.op == "linear_solve":
            require_nonzero(children[0].det(), path, "solve_determinant")
            return children[0].inv() * children[1]
        raise ValueError(f"Gaussian target operator {node.op} is unsupported")

    expressions = entries(visit(program.body))
    values = [_fraction(value.subs(substitution)) for value in expressions]
    jacobian = [[_fraction(sp.diff(value, symbol).subs(substitution)) for symbol in mean_symbols]
                for value in expressions]
    # Stable serializations use explicit ordered symbols rather than Dummy ids.
    labels = dict(zip(mean_symbols, (sp.Symbol(f"M_{i}") for i in range(len(names)))))
    compilation = {"status": "TRUSTED_SYMBOLIC", "rule": "affine_gaussian_expectation_then_sympy_diff",
                   "coordinate_order": list(names), "target_shape": list(shape),
                   "mean_expressions": [sp.sstr(value.xreplace(labels)) for value in expressions],
                   "conditions": conditions,
                   "differentiation_kernel_proved": False}
    return values, jacobian, compilation


@dataclass(frozen=True)
class LowRankGaussianResult:
    status: str
    candidates: tuple[IRNode, ...]
    retained_derivatives: tuple[IRNode, ...]
    _record_json: str

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self._record_json)


def derive_lowrank_gaussian(
    program: TargetProgram, model: LowRankGaussianModel, point: LowRankGaussianPoint,
) -> LowRankGaussianResult:
    """Derive a candidate for a smooth target on a regular fixed-rank Gaussian model.

    Exact moment calculations distinguish derivative representation from score-span
    membership. They are necessary checks, not a formal efficiency certificate.
    Malformed models and unsupported observation/target semantics raise ValueError.
    """
    if not isinstance(model, LowRankGaussianModel) or not isinstance(point, LowRankGaussianPoint):
        raise ValueError("expected a LowRankGaussianModel and separate LowRankGaussianPoint")
    basis, chart = _rank_chart(model, point)
    values, jacobian, compilation = _compile_target(program, model, point)
    names = tuple(name for name, _ in model.entry_layout)
    mean = [value for row in point.mean for value in row]
    sigma = [list(row) for row in model.known_covariance]
    precision = _inverse_spd(sigma, "known covariance")
    scores = _multiply(_transpose(basis), precision)
    information = _multiply(scores, basis)
    inverse_information = _inverse_spd(information, "rank chart information")
    derivative_action = _multiply(jacobian, basis)
    span_weights = _multiply(derivative_action, inverse_information)
    coefficients = _multiply(span_weights, scores)
    # Retained derivatives come directly from the original target compiler. They
    # are not reconstructed from the candidate or from its projected coefficients.
    retained = tuple(_affine_ir(row, names, mean) for row in jacobian)
    candidates = tuple(_affine_ir(row, names, mean) for row in coefficients)
    decoded = [_affine_coefficients(node, names) for node in candidates]
    decoded_derivative = [_affine_coefficients(node, names) for node in retained]
    actual = [row for row, _ in decoded]
    actual_derivative = [row for row, _ in decoded_derivative]
    covariance = _multiply(_multiply(actual, sigma), _transpose(actual))
    checks = {
        "actual_candidate_matches_coefficients": actual == coefficients,
        "retained_derivative_matches_independent_target_jacobian": actual_derivative == jacobian,
        "candidate_centered": all(sum((a * b for a, b in zip(row, mean)), offset) == 0
                                  for row, offset in decoded),
        "retained_derivative_centered": all(sum((a * b for a, b in zip(row, mean)), offset) == 0
                                            for row, offset in decoded_derivative),
        "score_adjoint_gaussian_moments": _multiply(scores, sigma) == _transpose(basis),
        "all_tangent_derivative_pairings": _multiply(_multiply(actual, sigma), _transpose(scores))
                                          == _multiply(actual_derivative, basis),
        "candidate_in_score_span": actual == _multiply(span_weights, scores),
        "finite_gaussian_second_moments": covariance == _multiply(span_weights, _transpose(derivative_action)),
    }
    if not all(checks.values()):
        raise ValueError("low-rank Gaussian candidate/retained derivative moment binding failed")
    contract = {"version": 1, "observation_order": list(names),
                "center": list(map(str, mean)), "noise_covariance": _strings(sigma),
                "tangent_basis": _strings(basis), "score_coefficients": _strings(scores),
                "information": _strings(information), "target_jacobian": _strings(jacobian),
                "retained_derivative_coefficients": _strings(actual_derivative),
                "derivative_on_chart": _strings(derivative_action),
                "span_weights": _strings(span_weights), "candidate_coefficients": _strings(actual),
                "candidate_covariance": _strings(covariance),
                "tangent_connection": "DECLARED_GAUSSIAN_EXACT_RANK_SCORE_SPAN",
                "gaussian_tangent_theorem_kernel_proved": False}
    report: dict[str, Any] = {
        "version": 1, "status": "NUMERICALLY_VERIFIED_ONLY",
        "method": "exact_gaussian_rank_chart_score_span_moments",
        "source_program": program.to_dict(), "model": model.to_dict(), "point": point.to_dict(),
        "target_value": list(map(str, values)), "target_shape": compilation["target_shape"],
        "chart": chart, "trusted_compilation": compilation, "coefficient_contract": contract,
        "candidates": [json.loads(raw_to_json(node)) for node in candidates],
        "candidate_sha256": [candidate_hash(node) for node in candidates],
        "retained_derivatives": [json.loads(raw_to_json(node)) for node in retained],
        "retained_derivative_sha256": [candidate_hash(node) for node in retained],
        "checks": checks, "statistical_parameter_domain": "real_exact_rank_open_Schur_chart",
        "evaluation_backend": "exact_rational_point_and_known_noise",
        "formal_verification": {"status": "UNSUPPORTED", "reason": "No Gaussian model Lean certificate in this API."},
        "qmd_proved": False, "ci_valid": False,
    }
    for key in ("source_program", "model", "point", "coefficient_contract", "trusted_compilation"):
        report[f"{key}_sha256"] = _digest(report[key])
    report["record_sha256"] = _digest(report)
    return LowRankGaussianResult(report["status"], candidates, retained, _json(report))


def replay_lowrank_gaussian_report(report: Mapping[str, Any]) -> LowRankGaussianResult:
    """Recompute the complete source, point, chart, target, derivative and candidate.

    Hashes record consistency, not authenticity. Recomputing a new self-consistent
    experiment creates a different report; this function never authenticates it.
    """
    try:
        if not isinstance(report, Mapping) or len(_json(dict(report))) > 2_000_000:
            raise ValueError("low-rank replay record must be a bounded mapping")
        model_record, point_record = report["model"], report["point"]
        expected = {"kind", "version", "shape", "rank", "entry_layout", "known_covariance",
                    "row_permutation", "column_permutation", "observation_scheme"}
        if (set(model_record) != expected or model_record["kind"] != "lowrank_gaussian"
                or type(model_record["version"]) is not int or model_record["version"] != 1
                or set(point_record) != {"mean"}):
            raise ValueError("low-rank replay model/point has unknown or missing fields")
        model = LowRankGaussianModel(**{key: model_record[key] for key in expected - {"kind", "version"}})
        result = derive_lowrank_gaussian(parse_program(report["source_program"]), model,
                                         LowRankGaussianPoint(point_record["mean"]))
        if _json(result.to_dict()) != _json(dict(report)):
            raise ValueError("low-rank source/model/point/derivative/candidate binding mismatch")
        return result
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"low-rank Gaussian replay failed: {exc}") from exc
