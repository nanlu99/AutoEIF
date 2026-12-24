"""Fixed-rank Gaussian chart scores: actual Gaussian scores, not a finite-law surrogate.

Only the production API is imported lazily, so the independent oracle control
runs without it. Exact rational evaluation points do not restrict the statistical
model or its lawful paths to rational parameter values.
"""
from __future__ import annotations

import copy
import importlib
import json
from fractions import Fraction as F
from hashlib import sha256

import pytest
import sympy as sp

from autoeif.ir import Add, Const, Mul, Obs, Pow, candidate_hash, raw_to_json
from autoeif.target import Node, TargetProgram

COORDS = ("Y00", "Y01", "Y10", "Y11")
INDICES = ((0, 0), (0, 1), (1, 0), (1, 1))
LAYOUT = tuple(zip(COORDS, INDICES))
MEAN = ((F(1), F(2)), (F(3), F(6)))
SIGMA = tuple(tuple(map(F, row)) for row in (
    (2, 1, 0, 0), (1, 2, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
CONTRAST = tuple(map(F, (1, -1, 2, 0)))


def _api():
    return importlib.import_module("autoeif.gaussian_fixed_rank")


def _program(coords=COORDS):
    return TargetProgram(2, (), Node("expectation", args=(Node(
        "stack", shape=(2, 2), args=tuple(Node("coord", name=name) for name in coords)),),
        over=tuple(coords)))


def _model(api, **changes):
    data = dict(shape=(2, 2), rank=1, entry_layout=LAYOUT, known_covariance=SIGMA,
                row_permutation=(0, 1), column_permutation=(0, 1))
    return api.GaussianFixedRankModel(**(data | changes))


def _rational(value):
    if isinstance(value, F):
        return sp.Rational(value.numerator, value.denominator)
    return sp.Rational(value)


def _matrix(rows):
    return sp.Matrix([[_rational(value) for value in row] for row in rows])


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _target_from_original(program, mean_vector, coords=COORDS):
    """Read the original matrix-mean AST; no production target/IF evaluator."""
    assert program.body.op == "expectation" and program.body.over == tuple(coords)
    body = program.body.args[0]
    assert body.op == "stack" and body.shape == (2, 2)
    values = dict(zip(coords, mean_vector))
    assert all(entry.op == "coord" for entry in body.args)
    return sp.Matrix([values[entry.name] for entry in body.args])


def _linear(expression, observations, mean):
    polynomial = sp.Poly(sp.expand(expression), *observations)
    assert polynomial.total_degree() <= 1, "Gaussian candidate must be affine"
    coefficients = sp.Matrix([[polynomial.coeff_monomial(value) for value in observations]])
    center = sp.simplify(expression.subs(dict(zip(observations, mean))))
    return coefficients, center


def _oracle():
    """Differentiate original chart and actual Gaussian log density independently."""
    y = sp.Matrix(sp.symbols(" ".join(COORDS), real=True))
    mean = sp.Matrix([_rational(value) for row in MEAN for value in row])
    sigma, t = _matrix(SIGMA), sp.Symbol("t", real=True)
    paths, derivatives, scores = [], [], []
    for da, dr, ds in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        a, r, s = mean[0] + t * da, mean[1] + t * dr, mean[2] + t * ds
        path = sp.Matrix([a, r, s, s * r / a])
        assert sp.factor(path[0] * path[3] - path[1] * path[2]) == 0
        for step in (sp.Rational(-1, 5), sp.Rational(1, 5)):
            assert a.subs(t, step) != 0
        # Known Sigma: the actual Gaussian normalizer/logdet is constant in t.
        log_density = -((y - path).T * sigma.inv() * (y - path))[0] / 2
        score = sp.diff(log_density, t).subs(t, 0)
        target = _target_from_original(_program(), path)
        derivatives.append(target.diff(t).subs(t, 0))
        scores.append(score)
        paths.append(path)
    basis = sp.Matrix.hstack(*derivatives)
    rows, centers = zip(*(_linear(score, y, mean) for score in scores))
    assert all(center == 0 for center in centers)
    score_rows = sp.Matrix.vstack(*rows)
    return y, mean, sigma, basis, score_rows


def _ir_expression(node, observations):
    """Small independent inspector of actual scalar IR, not a target oracle."""
    if isinstance(node, Const):
        return _rational(node.value)
    if isinstance(node, Obs):
        return observations[node.name]
    if isinstance(node, Add):
        return sum((_ir_expression(child, observations) for child in node.args), sp.Integer(0))
    if isinstance(node, Mul):
        return sp.prod(_ir_expression(child, observations) for child in node.args)
    if isinstance(node, Pow):
        return _ir_expression(node.base, observations) ** node.exp
    raise AssertionError(f"unsupported Gaussian candidate IR {type(node).__name__}")


def _candidate_rows(nodes, y, mean):
    expressions = [_ir_expression(node, dict(zip(COORDS, y))) for node in nodes]
    rows, centers = zip(*(_linear(expression, y, mean) for expression in expressions))
    assert all(center == 0 for center in centers), "actual Gaussian candidate is not centered"
    return sp.Matrix.vstack(*rows)


def test_independent_gaussian_scores_and_frobenius_derivative_only_negative():
    _, mean, sigma, basis, scores = _oracle()
    assert _target_from_original(_program(), mean) == mean
    assert basis.rank() == scores.rank() == 3
    step = sp.Rational(1, 5)
    unlawful = mean + step * basis[:, 0]
    assert unlawful[0] * unlawful[3] - unlawful[1] * unlawful[2] != 0
    information = scores * sigma * scores.T
    assert all(information[:k, :k].det() > 0 for k in (1, 2, 3))
    normal = basis.T.nullspace()[0]
    assert sp.Matrix.hstack(normal, sigma * normal).rank() == 2  # genuine metric mixing
    frobenius = basis * (basis.T * basis).inv() * basis.T  # Deliberately wrong statistical rule.
    assert frobenius * sigma * scores.T == basis  # Derivative checks alone would accept it.
    assert frobenius * sigma * normal != sp.zeros(4, 1)
    assert any(sp.Matrix.hstack(scores.T, frobenius[i, :].T).rank() > 3 for i in range(4))
    # Independent constrained variance oracle, not the production projector.
    contrast = sp.Matrix([_rational(value) for value in CONTRAST])
    kkt = sigma.row_join(basis).col_join(basis.T.row_join(sp.zeros(3, 3)))
    optimum = kkt.inv() * sp.zeros(4, 1).col_join(basis.T * contrast)
    wrong = (contrast.T * frobenius).T
    assert (wrong.T * sigma * wrong)[0] > (optimum[:4, :].T * sigma * optimum[:4, :])[0]


def test_original_matrix_mean_gaussian_candidate_efficiency_and_bound_report():
    api = _api()
    model, point, program = _model(api), api.GaussianMeanPoint(MEAN), _program()
    result = api.derive_gaussian_fixed_rank(program, model, point, fixed_contrast=CONTRAST)
    y, mean, sigma, basis, scores = _oracle()
    assert result.status == "PASS" and len(result.candidates) == 4
    actual = _candidate_rows(result.candidates, y, mean)
    assert actual * sigma * scores.T == basis  # All three source/logdensity directions.
    assert all(sp.Matrix.hstack(scores.T, actual[i, :].T).rank() == 3 for i in range(4))
    normal = basis.T.nullspace()[0]
    assert actual * sigma * normal == sp.zeros(4, 1)
    contrast = sp.Matrix([_rational(value) for value in CONTRAST])
    contrast_row = _candidate_rows((result.contrast_candidate,), y, mean)
    assert contrast_row == contrast.T * actual
    variance = (contrast_row * sigma * contrast_row.T)[0]
    competitor = contrast_row + normal.T
    assert competitor * sigma * scores.T == contrast.T * basis
    assert (competitor * sigma * competitor.T)[0] - variance == (normal.T * sigma * normal)[0] > 0
    report = result.to_dict()
    assert report["source_program"] == program.to_dict()
    assert report["model"] == model.to_dict() and report["point"] == point.to_dict()
    assert report["model"]["known_covariance"] == [[str(value) for value in row] for row in SIGMA]
    assert report["model"]["entry_layout"] == [[name, list(index)] for name, index in LAYOUT]
    assert report["point"]["mean"] == [[str(value) for value in row] for row in MEAN]
    assert report["ordered_indices"] == [list(index) for index in INDICES]
    assert _matrix(report["chart_basis"]) == basis
    assert _matrix(report["score_coefficients"]) == scores
    assert _matrix(report["information"]) == scores * sigma * scores.T
    assert _matrix(report["candidate_covariance"]) == actual * sigma * actual.T
    for key in ("source_program", "model", "point"):
        assert report[f"{key}_sha256"] == _digest(report[key])
    assert report["candidate_sha256"] == [candidate_hash(node) for node in result.candidates]
    assert report["candidates"] == [json.loads(raw_to_json(node)) for node in result.candidates]
    assert report["contrast_candidate"] == json.loads(raw_to_json(result.contrast_candidate))
    assert report["fixed_contrast"] == list(map(str, CONTRAST))
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    assert not report.get("qmd_proved", False) and not report.get("ci_valid", False)
    body = {key: value for key, value in report.items() if key != "gaussian_record_sha256"}
    assert report["gaussian_record_sha256"] == _digest(body)
    assert api.replay_gaussian_fixed_rank_report(report).to_dict() == report


@pytest.mark.parametrize("where", ["covariance", "point"])
def test_float_evaluation_inputs_refuse_instead_of_becoming_fractions(where):
    api = _api()
    covariance = tuple(tuple(float(value) if (i, j) == (0, 0) and where == "covariance" else value
                             for j, value in enumerate(row)) for i, row in enumerate(SIGMA))
    mean = tuple(tuple(float(value) if (i, j) == (0, 0) and where == "point" else value
                       for j, value in enumerate(row)) for i, row in enumerate(MEAN))
    with pytest.raises((TypeError, ValueError), match="float|rational|exact"):
        api.derive_gaussian_fixed_rank(_program(), _model(api, known_covariance=covariance),
                                      api.GaussianMeanPoint(mean))


def test_shape_rank_and_noise_domain_refusals():
    api = _api()
    invalid = [dict(shape=(2, 3)), dict(rank=0), dict(rank=2),
               dict(known_covariance=tuple(tuple(F(int(i == j and i != 0)) for j in range(4))
                                           for i in range(4))),
               dict(known_covariance=((F(2), F(2), F(0), F(0)), *SIGMA[1:]))]
    for changes in invalid:
        with pytest.raises((TypeError, ValueError),
                           match="shape|rank|covariance|symmetric|SPD|positive"):
            api.derive_gaussian_fixed_rank(_program(), _model(api, **changes),
                                          api.GaussianMeanPoint(MEAN))


def test_exact_rank_and_declared_chart_pivot_are_checked_at_the_separate_point():
    api = _api()
    for mean in (((F(1), F(0)), (F(0), F(1))), ((F(0), F(1)), (F(0), F(0)))):
        with pytest.raises(ValueError, match="rank|pivot|chart"):
            api.derive_gaussian_fixed_rank(_program(), _model(api), api.GaussianMeanPoint(mean))


def test_nonlinear_gaussian_target_is_rejected_as_not_affine():
    api = _api()
    entries = (Node("pow", args=(Node("coord", name=COORDS[0]),), power=2),
               *(Node("coord", name=name) for name in COORDS[1:]))
    program = TargetProgram(2, (), Node("expectation", args=(Node(
        "stack", shape=(2, 2), args=entries),), over=COORDS))
    with pytest.raises(ValueError, match="target|mean|linear|source"):
        api.derive_gaussian_fixed_rank(program, _model(api), api.GaussianMeanPoint(MEAN))


def test_rechart_and_coordinated_entry_covariance_permutation_preserve_the_candidate():
    api = _api()
    original = api.derive_gaussian_fixed_rank(_program(), _model(api), api.GaussianMeanPoint(MEAN))
    y, mean, sigma, _, _ = _oracle()
    rows = _candidate_rows(original.candidates, y, mean)
    rechart = api.derive_gaussian_fixed_rank(_program(), _model(api, row_permutation=(1, 0)),
                                           api.GaussianMeanPoint(MEAN))
    assert _candidate_rows(rechart.candidates, y, mean) == rows
    permutation = (0, 2, 1, 3)  # Transpose both the entry layout and the experiment covariance.
    transform = sp.Matrix([[int(j == permutation[i]) for j in range(4)] for i in range(4)])
    covariance = transform * sigma * transform.T
    layout = tuple((COORDS[k], INDICES[i]) for i, k in enumerate(permutation))
    noise = tuple(tuple(F(str(value)) for value in row) for row in covariance.tolist())
    model = _model(api, entry_layout=layout, known_covariance=noise)
    result = api.derive_gaussian_fixed_rank(_program(tuple(COORDS[k] for k in permutation)), model,
                                           api.GaussianMeanPoint(((F(1), F(3)), (F(2), F(6)))))
    assert _candidate_rows(result.candidates, y, mean) == transform * rows


def test_replay_recomputes_point_noise_layout_candidate_and_contrast_bindings():
    api = _api()
    result = api.derive_gaussian_fixed_rank(_program(), _model(api), api.GaussianMeanPoint(MEAN),
                                           fixed_contrast=CONTRAST)
    for mutation in ("point", "noise", "layout", "candidate", "contrast"):
        report = copy.deepcopy(result.to_dict())
        if mutation == "point":
            report["point"]["mean"][0][0], report["point"]["mean"][1][1] = "2", "3"
            report["point_sha256"] = _digest(report["point"])
        elif mutation == "noise":
            report["model"]["known_covariance"][0][0] = "3"
            report["model_sha256"] = _digest(report["model"])
        elif mutation == "layout":
            layout = report["model"]["entry_layout"]
            layout[0][0], layout[1][0] = layout[1][0], layout[0][0]
            report["model_sha256"] = _digest(report["model"])
        elif mutation == "candidate":
            wrong = Const(F(0))
            report["candidates"][0] = json.loads(raw_to_json(wrong))
            report["candidate_sha256"][0] = candidate_hash(wrong)
        else:
            report["fixed_contrast"][0] = "2"
        body = {key: value for key, value in report.items() if key != "gaussian_record_sha256"}
        report["gaussian_record_sha256"] = _digest(body)  # A self-hash is not authentication.
        with pytest.raises(ValueError,
                           match="binding|replay|source|candidate|record|layout|contrast"):
            api.replay_gaussian_fixed_rank_report(report)
