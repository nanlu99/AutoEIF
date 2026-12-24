"""Bounded exact-moment adapter for a fixed-rank Gaussian mean experiment.

The statistical model has REAL mean parameters and real, rank-preserving chart
paths. This evaluation backend requires rational mean/noise inputs;
it never converts floats to rational approximations. Noise is known, fixed SPD,
and the unknown mean point is separate from the model declaration. No finite
law, numerical quadrature, nuisance-complement projection, or reference EIF is
used. PASS records exact Gaussian moment/score-span computations at that point,
not a Lean proof, QMD theorem, confidence interval, or universal model claim.

This internal API supports only a 2-by-2 rank-one matrix mean and an optional
fixed linear contrast. The adapter is reached through the
``gaussian_fixed_rank`` model kind of the public pipeline.
Replay recomputes the record; hashes identify bytes, not an authenticated proof.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from .ir import Add, Const, IRNode, Mul, Obs, candidate_hash, raw_to_json
from .projection import _solve_exact
from .target import Node, TargetProgram, component_programs, parse_program, target_shape

Matrix = list[list[Fraction]]
_INDICES = ((0, 0), (0, 1), (1, 0), (1, 1))
_ZERO = Fraction(0)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _exact(value: Any) -> Fraction:
    if type(value) is Fraction:
        result = value
    elif type(value) is int:
        result = Fraction(value)
    elif (type(value) is str and len(value) <= 259
          and re.fullmatch(r"[+-]?[0-9]+(?:/[+-]?[0-9]+)?", value)):
        try:
            result = Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError("invalid exact rational") from exc
    else:
        raise ValueError("expected exact rational inputs; float evaluation is unsupported")
    if max(abs(result.numerator).bit_length(), result.denominator.bit_length()) > 1024:
        raise ValueError("exact rational input exceeds the 1024-bit resource bound")
    return result


def _sequence(value: Any, size: int, label: str) -> tuple[Any, ...]:
    if (isinstance(value, (str, bytes)) or not isinstance(value, Sequence)
            or len(value) != size):
        raise ValueError(f"{label} must have exactly {size} entries")
    return tuple(value)


def _matrix(value: Any, size: int, label: str) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(tuple(_exact(entry) for entry in _sequence(row, size, label))
                 for row in _sequence(value, size, label))


def _transpose(matrix: Matrix) -> Matrix:
    return [list(column) for column in zip(*matrix)]


def _multiply(left: Matrix, right: Matrix) -> Matrix:
    columns = _transpose(right)
    return [[sum((a * b for a, b in zip(row, column)), _ZERO)
             for column in columns] for row in left]


def _identity(size: int) -> Matrix:
    return [[Fraction(i == j) for j in range(size)] for i in range(size)]


def _spd(matrix: Matrix, label: str) -> None:
    """Exact symmetric LDL pivots: refuse singular/indefinite matrices first."""
    if matrix != _transpose(matrix):
        raise ValueError(f"{label} must be symmetric SPD")
    work = [row[:] for row in matrix]
    for k in range(len(work)):
        pivot = work[k][k]
        if pivot <= 0:
            raise ValueError(f"{label} must be positive definite (SPD)")
        for i in range(k + 1, len(work)):
            for j in range(k + 1, len(work)):
                work[i][j] -= work[i][k] * work[k][j] / pivot


def _inverse_spd(matrix: Matrix, label: str) -> Matrix:
    _spd(matrix, label)
    identity = _identity(len(matrix))
    # Use the exact Gram solver ONLY after checking nonsingularity.
    inverse = _transpose([_solve_exact(matrix, column) for column in identity])
    if _multiply(matrix, inverse) != identity:
        raise ValueError(f"{label} exact inverse check failed")
    return inverse


def _strings(matrix: Sequence[Sequence[Fraction]]) -> list[list[str]]:
    return [[str(value) for value in row] for row in matrix]


@dataclass(frozen=True)
class GaussianFixedRankModel:
    """Known Gaussian experiment, not a declaration that its mean is known.

    Covariance and candidate components use row-major physical entry order.
    entry_layout explicitly names each entry in that same order. Chart row and
    column permutations select a pivot; they do not reorder the noise law.
    """

    shape: tuple[int, int]
    rank: int
    entry_layout: tuple[tuple[str, tuple[int, int]], ...]
    known_covariance: tuple[tuple[Fraction, ...], ...]
    row_permutation: tuple[int, int] = (0, 1)
    column_permutation: tuple[int, int] = (0, 1)

    def __post_init__(self) -> None:
        shape = _sequence(self.shape, 2, "shape")
        if any(type(value) is not int for value in shape) or shape != (2, 2):
            raise ValueError("supported shape is exactly (2, 2)")
        if type(self.rank) is not int or self.rank != 1:
            raise ValueError("supported exact rank is one")
        object.__setattr__(self, "shape", shape)
        layout = []
        for value, expected in zip(_sequence(self.entry_layout, 4, "entry layout"), _INDICES):
            name, raw_index = _sequence(value, 2, "entry layout pair")
            index = _sequence(raw_index, 2, "entry layout index")
            if (type(name) is not str or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name)
                    or any(type(i) is not int for i in index) or index != expected):
                raise ValueError("entry layout requires names at explicit row-major indices")
            layout.append((name, index))
        if len({name for name, _ in layout}) != 4:
            raise ValueError("entry layout coordinate names must be unique")
        object.__setattr__(self, "entry_layout", tuple(layout))
        covariance = _matrix(self.known_covariance, 4, "covariance shape")
        _spd([list(row) for row in covariance], "known covariance")
        object.__setattr__(self, "known_covariance", covariance)
        for key in ("row_permutation", "column_permutation"):
            permutation = _sequence(getattr(self, key), 2, "chart permutation")
            if any(type(i) is not int for i in permutation) or set(permutation) != {0, 1}:
                raise ValueError("chart permutations must permute (0, 1)")
            object.__setattr__(self, key, permutation)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "gaussian_fixed_rank", "version": 1, "shape": list(self.shape),
                "rank": self.rank,
                "entry_layout": [[name, list(index)] for name, index in self.entry_layout],
                "known_covariance": _strings(self.known_covariance),
                "row_permutation": list(self.row_permutation),
                "column_permutation": list(self.column_permutation)}


@dataclass(frozen=True)
class GaussianMeanPoint:
    """A separately supplied evaluation point, not part of the known model."""

    mean: tuple[tuple[Fraction, ...], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean", _matrix(self.mean, 2, "mean point shape"))

    def to_dict(self) -> dict[str, Any]:
        return {"mean": _strings(self.mean)}


def _chart(model: GaussianFixedRankModel, point: GaussianMeanPoint) -> tuple[Matrix, dict]:
    mean = point.mean
    if mean[0][0] * mean[1][1] != mean[0][1] * mean[1][0]:
        raise ValueError("mean point does not have the declared exact rank one")
    i, j = model.row_permutation
    k, ell = model.column_permutation
    a, r, s = mean[i][k], mean[i][ell], mean[j][k]
    if not a:
        raise ValueError("declared chart pivot is zero; choose an explicit valid rechart")
    # Real local chart [[a,r],[s,s*r/a]] has three independent coordinates.
    # Its bottom entry is nonlinear along paths; M+tH is NOT the model path.
    basis = [[_ZERO for _ in range(3)] for _ in range(4)]
    for column, index in enumerate(((i, k), (i, ell), (j, k))):
        basis[2 * index[0] + index[1]][column] = Fraction(1)
    basis[2 * j + ell] = [-s * r / a**2, s / a, r / a]
    chart = {"kind": "Schur_complement_rank_chart", "coordinates": ["A", "R", "S"],
             "point_coordinates": list(map(str, (a, r, s))),
             "pivot_index": [i, k], "dependent_index": [j, ell],
             "real_path": "(A+t*dA,R+t*dR,S+t*dS,(S+t*dS)*(R+t*dR)/(A+t*dA))",
             "domain": "A+t*dA != 0", "dimension": 3}
    return basis, chart


def _mean_components(program: TargetProgram, names: tuple[str, ...]) -> tuple[TargetProgram, ...]:
    if not isinstance(program, TargetProgram) or target_shape(program) != (2, 2) or program.laws:
        raise ValueError("Gaussian target must be the original current-law matrix mean")
    components = component_programs(program, reserved_names=names)
    for component, name in zip(components, names):
        definitions = dict(component.definitions)

        def resolve(node: Node) -> Node:
            while node.op == "ref":
                node = definitions[node.name]
            return node

        node = resolve(component.body)
        if (node.op != "expectation" or node.law != "P"
                or set(node.over) != set(names) or len(node.over) != 4):
            raise ValueError("Gaussian source target requires full current-law matrix mean")
        value = resolve(node.args[0])
        if value.op != "coord" or value.name != name:
            raise ValueError("only the linear matrix mean source target is supported")
    if len(components) != 4:
        raise ValueError("Gaussian matrix mean target must have four scalar components")
    return components


def _affine_ir(row: Sequence[Fraction], names: tuple[str, ...], mean: list[Fraction]) -> IRNode:
    terms: list[IRNode] = [Mul((Const(value), Obs(name)))
                          for value, name in zip(row, names) if value]
    offset = -sum((value * center for value, center in zip(row, mean)), _ZERO)
    if offset:
        terms.append(Const(offset))
    return Add(tuple(terms)) if terms else Const(_ZERO)


def _affine_coefficients(node: IRNode, names: tuple[str, ...]) -> tuple[list[Fraction], Fraction]:
    """Check the actual emitted IR, rather than only its proposed matrix."""
    if isinstance(node, Const):
        return [_ZERO] * len(names), node.value
    if isinstance(node, Obs) and node.name in names:
        return [Fraction(name == node.name) for name in names], _ZERO
    if isinstance(node, Add):
        children = [_affine_coefficients(child, names) for child in node.args]
        return ([sum((row[j] for row, _ in children), _ZERO) for j in range(len(names))],
                sum((offset for _, offset in children), _ZERO))
    if isinstance(node, Mul) and len(node.args) == 2:
        scalar = next((child for child in node.args if isinstance(child, Const)), None)
        other = next((child for child in node.args if not isinstance(child, Const)), None)
        if scalar is not None and other is not None:
            row, offset = _affine_coefficients(other, names)
            return [scalar.value * value for value in row], scalar.value * offset
    raise ValueError("candidate IR is outside the affine Gaussian slice")


@dataclass(frozen=True)
class GaussianFixedRankResult:
    status: str
    candidates: tuple[IRNode, ...]
    contrast_candidate: IRNode | None
    _record_json: str

    def to_dict(self) -> dict[str, Any]:
        return json.loads(self._record_json)


def derive_gaussian_fixed_rank(
    program: TargetProgram, model: GaussianFixedRankModel, point: GaussianMeanPoint, *,
    fixed_contrast: Sequence[Fraction] | None = None,
) -> GaussianFixedRankResult:
    """Derive and check the information-metric representer, with explicit scope."""
    if not isinstance(model, GaussianFixedRankModel) or not isinstance(point, GaussianMeanPoint):
        raise ValueError("expected Gaussian model and separate Gaussian mean point")
    names = tuple(name for name, _ in model.entry_layout)
    components = _mean_components(program, names)
    basis, chart = _chart(model, point)
    sigma = [list(row) for row in model.known_covariance]
    precision = _inverse_spd(sigma, "known covariance")
    scores = _multiply(_transpose(basis), precision)
    information = _multiply(_multiply(scores, sigma), _transpose(scores))
    inverse_information = _inverse_spd(information, "chart information/full rank")
    span_weights = _multiply(basis, inverse_information)
    coefficients = _multiply(span_weights, scores)
    mean = [value for row in point.mean for value in row]
    candidates = tuple(_affine_ir(row, names, mean) for row in coefficients)
    decoded = [_affine_coefficients(node, names) for node in candidates]
    actual = [row for row, _ in decoded]
    centered = all(sum((a * b for a, b in zip(row, mean)), offset) == 0
                   for row, offset in decoded)
    checks = {"actual_ir_matches_coefficients": actual == coefficients,
              "actual_candidate_centered": centered,
              "score_adjoint_gaussian_moments": _multiply(scores, sigma) == _transpose(basis),
              "all_chart_derivative_pairings":
                  _multiply(_multiply(actual, sigma), _transpose(scores)) == basis,
              "candidate_in_score_span": actual == _multiply(span_weights, scores),
              "projection_idempotent": _multiply(actual, actual) == actual,
              "gaussian_covariance_self_adjoint":
                  _multiply(actual, sigma) == _multiply(sigma, _transpose(actual))}
    covariance = _multiply(_multiply(actual, sigma), _transpose(actual))
    checks["finite_gaussian_second_moments"] = covariance == _multiply(
        _multiply(basis, inverse_information), _transpose(basis))
    if not all(checks.values()):
        raise ValueError("Gaussian candidate exact moment/score-span check failed")
    contrast = (None if fixed_contrast is None else
                tuple(_exact(value) for value in _sequence(fixed_contrast, 4, "fixed contrast")))
    contrast_node = None
    if contrast is not None:
        contrast_row = _multiply([list(contrast)], actual)[0]
        contrast_node = _affine_ir(contrast_row, names, mean)
        decoded_row, offset = _affine_coefficients(contrast_node, names)
        if decoded_row != contrast_row or sum((a * b for a, b in zip(decoded_row, mean)), offset):
            raise ValueError("fixed contrast candidate binding failed")
    report: dict[str, Any] = {
        "version": 1, "status": "PASS", "method": "exact_gaussian_score_span_moments",
        "source_program": program.to_dict(), "model": model.to_dict(), "point": point.to_dict(),
        "ordered_indices": [list(index) for index in _INDICES],
        "component_programs": [component.to_dict() for component in components],
        "chart": chart, "chart_basis": _strings(basis), "score_coefficients": _strings(scores),
        "information": _strings(information), "candidate_covariance": _strings(covariance),
        "candidates": [json.loads(raw_to_json(node)) for node in candidates],
        "candidate_sha256": [candidate_hash(node) for node in candidates],
        "fixed_contrast": None if contrast is None else list(map(str, contrast)),
        "contrast_candidate": (None if contrast_node is None else
                               json.loads(raw_to_json(contrast_node))),
        "contrast_candidate_sha256": (None if contrast_node is None else
                                      candidate_hash(contrast_node)),
        "checks": checks, "evaluation_backend": "exact_rational_point_and_known_noise",
        "statistical_parameter_domain": "real_exact_rank_one_open_chart",
        "formal_verification": {"status": "UNSUPPORTED", "reason": "No Gaussian Lean theorem."},
        "qmd_proved": False, "ci_valid": False,
    }
    for key in ("source_program", "model", "point"):
        report[f"{key}_sha256"] = _digest(report[key])
    report["gaussian_record_sha256"] = _digest(report)
    return GaussianFixedRankResult("PASS", candidates, contrast_node, _json(report))


def replay_gaussian_fixed_rank_report(report: Mapping[str, Any]) -> GaussianFixedRankResult:
    """Recompute every source/point/geometry/candidate field; a rehash is insufficient."""
    try:
        if not isinstance(report, Mapping) or len(_json(dict(report))) > 100_000:
            raise ValueError("Gaussian replay record must be a bounded mapping")
        model_record, point_record = report["model"], report["point"]
        if (set(model_record) != {"kind", "version", "shape", "rank", "entry_layout",
                                 "known_covariance", "row_permutation", "column_permutation"}
                or model_record["kind"] != "gaussian_fixed_rank"
                or type(model_record["version"]) is not int or model_record["version"] != 1
                or set(point_record) != {"mean"}):
            raise ValueError("Gaussian replay model/point binding has unknown fields")
        model = GaussianFixedRankModel(
            shape=model_record["shape"], rank=model_record["rank"],
            entry_layout=model_record["entry_layout"],
            known_covariance=model_record["known_covariance"],
            row_permutation=model_record["row_permutation"],
            column_permutation=model_record["column_permutation"],
        )
        point = GaussianMeanPoint(point_record["mean"])
        result = derive_gaussian_fixed_rank(parse_program(report["source_program"]), model, point,
                                            fixed_contrast=report["fixed_contrast"])
        if result.to_dict() != dict(report):
            raise ValueError("Gaussian replay source/model/point/candidate record binding mismatch")
        return result
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"Gaussian replay binding failed: {exc}") from exc
