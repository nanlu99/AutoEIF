"""Twelve public Gaussian matrix controls (six supported, six boundary); exact independent oracles.

No production chart/projection/derivative helper defines an expected answer.
Seed 0; no random draws.
"""
from __future__ import annotations

import copy
import hashlib
import json
from fractions import Fraction

import pytest
import sympy as sp

from autoeif.gaussian_fixed_rank import GaussianMeanPoint
from autoeif.ir import Add, Const, Mul, Obs, Pow, candidate_hash
from autoeif.matrix_pipeline import replay_matrix_report, run_matrix
from autoeif.spec import ProblemSpec, SpecError


def _fixture(case):
    names = ("Y00", "Y01", "Y10", "Y11")
    mean = ((2, -1), (6, -3))
    noise = ((2, 1, 0, 0), (1, 3, 0, 0), (0, 0, 4, 1), (0, 0, 1, 2))
    contrast, rows, columns = (1, -1, 2, 3), (0, 1), (0, 1)
    if case in ("P02", "P04"):
        mean = ((3, 6), (-2, -4))
        noise = ((3, 1, 1, 0), (1, 2, 0, 0), (1, 0, 3, 1), (0, 0, 1, 2))
    if case == "P03":
        rows = columns = (1, 0)
    elif case == "P04":
        names = ("alpha", "beta", "gamma", "delta")
    elif case == "P05":
        permutation = (0, 2, 1, 3)
        mean = ((2, 6), (-1, -3))
        noise = tuple(tuple(noise[i][j] for j in permutation) for i in permutation)
        names = tuple(names[i] for i in permutation)
        contrast = tuple(contrast[i] for i in permutation)
    elif case == "P06":
        units = (1, 3, 2, 6)
        mean = ((2, -3), (12, -18))
        noise = tuple(tuple(units[i] * noise[i][j] * units[j] for j in range(4))
                      for i in range(4))
        contrast = tuple(Fraction(value, unit) for value, unit in zip(contrast, units))
    return dict(names=names, mean=mean, noise=noise, contrast=contrast,
                rows=rows, columns=columns)


def _source(fixture):
    names = list(fixture["names"])
    return {
        "estimand": {"kind": "expression", "program": {
            "version": 2, "definitions": {}, "body": {
                "op": "expectation", "law": "P", "over": names,
                "body": {"op": "stack", "shape": [2, 2],
                         "args": [{"op": "coord", "name": name} for name in names]}}}},
        "model": {"kind": "gaussian_fixed_rank", "version": 1,
                  "shape": [2, 2], "rank": 1, "observation": names, "assumptions": [],
                  "entry_layout": [[name, list(divmod(i, 2))] for i, name in enumerate(names)],
                  "known_covariance": [[str(v) for v in row] for row in fixture["noise"]],
                  "row_permutation": list(fixture["rows"]),
                  "column_permutation": list(fixture["columns"])}}


def _run(fixture, source=None, **kwargs):
    source = _source(fixture) if source is None else source
    spec = ProblemSpec.from_dict(source)
    spec.validate()
    result = run_matrix(spec, gaussian_point=GaussianMeanPoint(fixture["mean"]),
                        fixed_contrast=fixture["contrast"], **kwargs)
    return source, result


def _q(value):
    return sp.Rational(str(value))


def _original_target(source, path, names):
    program = source["estimand"]["program"]
    assert not program["definitions"]
    outer = program["body"]
    assert outer["op"] == "expectation" and outer["law"] == "P"
    assert outer["over"] == list(names)
    body = outer["body"]
    assert body["op"] == "stack" and body["shape"] == [2, 2]
    values = dict(zip(names, path))
    assert all(entry["op"] == "coord" for entry in body["args"])
    return sp.Matrix([values[entry["name"]] for entry in body["args"]])


def _affine(expression, observations, mean):
    polynomial = sp.Poly(sp.expand(expression), *observations)
    assert polynomial.total_degree() <= 1
    center = sp.simplify(expression.subs(dict(zip(observations, mean))))
    coefficients = sp.Matrix([[polynomial.coeff_monomial(y) for y in observations]])
    return coefficients, center


def _oracle(source, fixture):
    """Actual Gaussian log density and lawful real paths, read from source."""
    names = fixture["names"]
    y = sp.Matrix(sp.symbols(" ".join(names), real=True))
    mean = sp.Matrix([_q(v) for row in fixture["mean"] for v in row])
    sigma = sp.Matrix([[_q(v) for v in row] for row in fixture["noise"]])
    assert sigma == sigma.T and all(sigma[:k, :k].det() > 0 for k in range(1, 5))
    precision = sigma.inv()
    t = sp.Symbol("path_step", real=True)
    r0, r1 = fixture["rows"]
    c0, c1 = fixture["columns"]
    derivatives, score_rows = [], []
    for da, db, dc in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        a = mean[2 * r0 + c0] + t * da
        b = mean[2 * r0 + c1] + t * db
        c = mean[2 * r1 + c0] + t * dc
        path = sp.zeros(4, 1)
        path[2 * r0 + c0], path[2 * r0 + c1] = a, b
        path[2 * r1 + c0], path[2 * r1 + c1] = c, c * b / a
        assert sp.factor(path[0] * path[3] - path[1] * path[2]) == 0
        assert path.subs(t, 0) == mean
        for step in (sp.Rational(-1, 100), sp.Rational(1, 100),
                     sp.Rational(-1, 200), sp.Rational(1, 200)):
            assert a.subs(t, step) != 0
        log_density = -((y - path).T * precision * (y - path))[0] / 2
        score = sp.diff(log_density, t).subs(t, 0)
        row, center = _affine(score, y, mean)
        assert center == 0
        score_rows.append(row)
        derivatives.append(_original_target(source, path, names).diff(t).subs(t, 0))
    basis, scores = sp.Matrix.hstack(*derivatives), sp.Matrix.vstack(*score_rows)
    assert basis.rank() == scores.rank() == 3
    return y, mean, sigma, basis, scores


def _ir(node, names):
    if isinstance(node, Const):
        return _q(node.value)
    if isinstance(node, Obs):
        return names[node.name]
    if isinstance(node, Add):
        return sum((_ir(child, names) for child in node.args), sp.Integer(0))
    if isinstance(node, Mul):
        return sp.prod(_ir(child, names) for child in node.args)
    if isinstance(node, Pow):
        return _ir(node.base, names) ** node.exp
    raise AssertionError(f"unexpected IR node: {type(node).__name__}")


def _rows(nodes, fixture, y, mean):
    expressions = [_ir(node, dict(zip(fixture["names"], y))) for node in nodes]
    rows, centers = zip(*(_affine(expression, y, mean) for expression in expressions))
    assert all(center == 0 for center in centers), "candidate centering failed"
    return sp.Matrix.vstack(*rows)


def _check_positive(fixture, source, result, *, frobenius=False):
    assert result.status == "PASS", result.to_dict()
    report = result.to_dict()
    assert report["verdict"] == "NUMERICALLY_VERIFIED_ONLY"
    assert report["source_spec"] == source
    record = report["gaussian_record"]
    assert record["point"] == {"mean": [[str(v) for v in row] for row in fixture["mean"]]}
    assert record["fixed_contrast"] == [str(v) for v in fixture["contrast"]]
    assert record["model"]["known_covariance"] == source["model"]["known_covariance"]
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    for flag in ("matrix_efficiency_established", "clt_established",
                 "confidence_interval_validity_established"):
        assert report[flag] is False
    assert record["qmd_proved"] is False and record["ci_valid"] is False
    replayed_spec, candidates = replay_matrix_report(report)
    assert replayed_spec == result.spec
    actual_nodes = result.gaussian_result.candidates
    assert tuple(map(candidate_hash, candidates)) == tuple(map(candidate_hash, actual_nodes))
    y, mean, sigma, basis, scores = _oracle(source, fixture)
    actual = _rows(actual_nodes, fixture, y, mean)
    assert actual * sigma * scores.T == basis
    assert all(sp.Matrix.hstack(scores.T, actual[i, :].T).rank() == 3 for i in range(4))
    kkt = sigma.row_join(basis).col_join(basis.T.row_join(sp.zeros(3, 3)))
    optimum = (kkt.inv() * sp.zeros(4, 4).col_join(basis.T))[:4, :].T
    assert actual == optimum
    contrast = sp.Matrix([_q(v) for v in fixture["contrast"]])
    contrast_row = _rows((result.gaussian_result.contrast_candidate,), fixture, y, mean)
    contrast_optimum = (kkt.inv() * sp.zeros(4, 1).col_join(basis.T * contrast))[:4, :].T
    assert contrast_row == contrast.T * actual == contrast_optimum
    covariance = sp.Matrix([[_q(v) for v in row] for row in record["candidate_covariance"]])
    assert covariance == actual * sigma * actual.T
    # These bad candidates stay centered: derivative checks must still detect them.
    assert -actual * sigma * scores.T != basis
    transposed = actual.extract((0, 2, 1, 3), range(4))
    assert transposed * sigma * scores.T != basis
    if frobenius:
        wrong = basis * (basis.T * basis).inv() * basis.T
        assert wrong * sigma * scores.T == basis
        assert any(sp.Matrix.hstack(scores.T, wrong[i, :].T).rank() > 3 for i in range(4))
        differences = wrong * sigma * wrong.T - actual * sigma * actual.T
        assert all(differences[i, i] >= 0 for i in range(4))
        assert any(differences[i, i] > 0 for i in range(4))


@pytest.mark.parametrize("case", ("P01", "P02", "P03", "P04", "P05", "P06"))
def test_supported_gaussian_experiment_against_independent_oracle(case):
    fixture = _fixture(case)
    source, result = _run(fixture)
    _check_positive(fixture, source, result, frobenius=case == "P01")


@pytest.mark.parametrize("case", ("B01", "B02", "B03", "B04", "B05", "B06"))
def test_gaussian_boundaries_and_binding(case):
    fixture = _fixture("P01")
    if case == "B01":
        fixture["mean"] = ((1, 0), (0, 1))
        _, result = _run(fixture)
        assert result.status == "ERROR" and "rank" in result.error
    elif case == "B02":
        fixture["mean"] = ((0, 1), (0, 2))
        _, result = _run(fixture)
        assert result.status == "ERROR" and any(word in result.error for word in ("pivot", "chart"))
        fixture["columns"] = (1, 0)
        source, repaired = _run(fixture)
        _check_positive(fixture, source, repaired)
    elif case == "B03":
        fixture["noise"] = tuple(tuple(int(i == j and i < 3) for j in range(4)) for i in range(4))
        with pytest.raises(SpecError, match="covariance|SPD|positive"):
            _run(fixture)
        return
    elif case == "B04":
        source = _source(fixture)
        entries = source["estimand"]["program"]["body"]["body"]["args"]
        entries[0] = {"op": "pow", "base": entries[0], "power": 2}
        _, result = _run(fixture, source)
        assert result.status == "UNSUPPORTED" and "linear matrix mean" in result.error
        assert result.to_dict()["source_spec"] == source
    elif case == "B05":
        _, result = _run(fixture, laws=())
        assert result.status == "UNSUPPORTED" and "finite laws" in result.error
    else:
        _, original = _run(fixture)
        _, different = _run(_fixture("P02"))
        assert original.status == different.status == "PASS"
        replay_matrix_report(original.to_dict())
        replay_matrix_report(different.to_dict())
        report = copy.deepcopy(original.to_dict())
        report["gaussian_record"] = different.to_dict()["gaussian_record"]
        body = {key: value for key, value in report.items() if key != "matrix_record_sha256"}
        report["matrix_record_sha256"] = hashlib.sha256(json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            allow_nan=False).encode()).hexdigest()
        with pytest.raises(ValueError, match="binding|source|model"):
            replay_matrix_report(report)
        return
    report = result.to_dict()
    assert report["gaussian_record"] is None and report["components"] == []
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    with pytest.raises(ValueError):
        replay_matrix_report(report)
