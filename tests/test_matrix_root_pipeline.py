"""Root-aware matrix population evidence, independently controlled off-diagonal.

The oracle sums the original finite experiment and takes a high-precision
square root; it never consumes compiler derivatives or component targets.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction as F

import pytest

from autoeif import matrix_pipeline
from autoeif.ir import Add, Const, Expectation, Mul, Obs, Pow, ScalarParam
from autoeif.matrix_pipeline import replay_matrix_report, run_matrix
from autoeif.numeric import DiscreteLaw
from autoeif.spec import ModelSpec, ProblemSpec
from autoeif.target import Node, TargetProgram
from autoeif.target_eval import evaluate_matrix_target_result


def _constant(value):
    return Node("const", value=F(value))


def _op(op, *args):
    return Node(op, args=args)


def _power(value, exponent):
    return Node("pow", args=(value,), power=exponent)


def _spec(*, names=("X", "Y"), rotated=False, bracket=(0, 20)):
    x, y = (Node("expectation", args=(Node("coord", name=name),), over=names)
            for name in names)
    a, b, d = x, y, _constant(0)
    if rotated:
        # Q M Q^T for Q=((3,-4),(4,3))/5, a lawful rational orthogonal basis.
        a = _op("sub", _op("mul", _constant(F(9, 25)), x),
                _op("mul", _constant(F(24, 25)), y))
        b = _op("sub", _op("mul", _constant(F(12, 25)), x),
                _op("mul", _constant(F(7, 25)), y))
        d = _op("add", _op("mul", _constant(F(16, 25)), x),
                _op("mul", _constant(F(24, 25)), y))
    def ref(name):
        return Node("ref", name=name)
    delta = _op("sub", ref("a"), ref("d"))
    gap = Node("root", name="gap", bracket=tuple(map(F, bracket)), args=(
        _op("sub", _power(Node("parameter", name="gap"), 2),
            _op("add", _power(delta, 2), _op("mul", _constant(4), _power(ref("b"), 2)))),))
    ratio = _op("div", delta, _op("mul", _constant(2), ref("g")))
    off = _op("div", ref("b"), ref("g"))
    body = Node("stack", shape=(2, 2), args=(
        _op("add", _constant(F(1, 2)), ratio), off, off,
        _op("sub", _constant(F(1, 2)), ratio)))
    program = TargetProgram(2, (("a", a), ("b", b), ("d", d), ("g", gap)), body)
    return ProblemSpec.from_dict({
        "estimand": {"kind": "expression", "program": program.to_dict()},
        "model": {"kind": "nonparametric", "observation": list(names),
                  "structured_assumptions": [{"kind": "discrete", "of": name} for name in names]}})


def _laws(names=("X", "Y")):
    support = tuple(tuple(map(F, row)) for row in ((1, 1), (3, -1), (2, 2)))
    return tuple(DiscreteLaw(names, support, tuple(F(w, 6) for w in weights), label)
                 for weights, label in (((1, 2, 3), "forward"), ((3, 2, 1), "reverse")))


def _decimal(value):
    value = F(value)
    return Decimal(value.numerator) / Decimal(value.denominator)


def _oracle(probabilities, support, *, rotated=False):
    """Original observation matrix [[X,Y],[Y,0]], without compiler arithmetic."""
    x = sum((_decimal(p * point[0]) for p, point in zip(probabilities, support)), Decimal(0))
    y = sum((_decimal(p * point[1]) for p, point in zip(probabilities, support)), Decimal(0))
    a, b, d = x, y, Decimal(0)
    if rotated:
        a, b, d = (9 * x - 24 * y) / 25, (12 * x - 7 * y) / 25, (16 * x + 24 * y) / 25
    gap = ((a - d)**2 + 4 * b*b).sqrt()
    half = Decimal("0.5")
    return half + (a - d) / (2 * gap), b / gap, b / gap, half - (a - d) / (2 * gap)


def _rehash(report):
    body = {key: value for key, value in report.items() if key != "matrix_record_sha256"}
    report["matrix_record_sha256"] = hashlib.sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


@pytest.fixture(scope="module")
def checked(tmp_path_factory):
    result = run_matrix(_spec(), laws=_laws(), artifact_dir=tmp_path_factory.mktemp("matrix-root"),
                        fixed_contrast=(1, 2, -1, -1))
    assert result.status == "PASS", result.to_dict()
    return result


def test_public_selected_gap_projector_report_and_strict_replay(checked):
    report = checked.to_dict()
    assert checked.verdict == "NUMERICALLY_VERIFIED_ONLY"
    spec, nodes = replay_matrix_report(json.loads(json.dumps(report)))
    assert spec == checked.spec and len(nodes) == 4
    joint = report["joint_numerical_verification"]
    assert checked.numerical.exact_arithmetic is False
    assert checked.numerical.to_dict()["exact_arithmetic"] is False
    assert joint["exact_arithmetic"] is False
    assert "midpoint fractions are not exact" in checked.to_markdown()
    assert joint["n_directions"] == 4 and joint["n_component_comparisons"] == 16
    assert joint["root_policy"]["precision_budget"] == str(F(1, 8_000_000))
    assert not report["matrix_efficiency_established"]
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    for child in checked.components:
        assert child.numerical.status == "PASS" and not child.numerical.exact_arithmetic
        assert child.dependency_contract["root_stages"][0]["name"] == "gap"
        assert any(c["origin"] == "target_root_selection" and not c["discharged"]
                   for c in child.dependency_contract["conditions"])
    with localcontext() as context:
        context.prec = 80
        for law, row in zip(_laws(), joint["laws"]):
            expected = _oracle(law.probs, law.support)
            assert not row["target_evaluation"]["exact_arithmetic"]
            for actual, reference in zip(row["target_values"], expected):
                assert abs(_decimal(actual) - reference) < Decimal("1e-30")
            g = row["target_evaluation"]["roots"][0]
            assert F(g["interval"][0]) > 0 and F(g["interval"][0]) < F(g["interval"][1])
            assert all(params["gap"] == g["value"] for params in row["candidate_parameters"])
            for direction in row["directions"]:
                scores = tuple(map(F, direction["scores"]))
                h = F(1, 10**8)
                plus = _oracle(tuple(p * (1 + h*s) for p, s in zip(law.probs, scores)), law.support)
                minus = _oracle(tuple(p * (1 - h*s) for p, s in zip(law.probs, scores)), law.support)
                for i, (upper, lower) in enumerate(zip(plus, minus)):
                    derivative = (upper - lower) / _decimal(2*h)
                    assert abs(derivative - _decimal(direction["score_pairings"][i])) < Decimal("1e-12")
                # Root values move under these paths; candidates keep the baseline root.
                assert any(step["plus"]["roots"][0]["value"] != g["value"]
                           for step in direction["target_evaluations"])
                for step_index, step in enumerate(map(F, direction["step_sizes"])):
                    evaluations = direction["target_evaluations"][step_index]
                    for i in range(4):
                        radii = []
                        for sign in ("plus", "minus"):
                            evaluation = evaluations[sign]
                            midpoint = F(evaluation["values"][i])
                            lo, hi = map(F, evaluation["intervals"][i])
                            radii.append(max(midpoint-lo, hi-midpoint))
                        assert F(direction["finite_difference_radii"][i][step_index]) == sum(radii)/(2*step)


def test_independent_derivative_centering_and_singular_covariance(checked):
    with localcontext() as context:
        context.prec = 80
        for law, row in zip(_laws(), checked.to_dict()["joint_numerical_verification"]["laws"]):
            x = sum((p * point[0] for p, point in zip(law.probs, law.support)), F(0))
            y = sum((p * point[1] for p, point in zip(law.probs, law.support)), F(0))
            gap = (_decimal(x*x + 4*y*y)).sqrt()
            candidates = []
            for point in law.support:
                hx, hy = map(_decimal, (point[0]-x, point[1]-y))
                chain = _decimal(x)*hx + 4*_decimal(y)*hy
                diagonal = hx/(2*gap) - _decimal(x)*chain/(2*gap**3)
                off = hy/gap - _decimal(y)*chain/gap**3
                candidates.append((diagonal, off, off, -diagonal))
            for i in range(4):
                actual = [F(v["value"]) for v in row["candidate_values"][i]]
                for value, expected in zip(actual, candidates):
                    assert abs(_decimal(value)-expected[i]) < Decimal("1e-30")
                assert abs(_decimal(row["candidate_means"][i])) < Decimal("1e-30")
                for j in range(4):
                    expected_cov = sum((_decimal(p)*v[i]*v[j] for p, v in zip(law.probs, candidates)), Decimal(0))
                    assert abs(_decimal(row["covariance"][i][j])-expected_cov) < Decimal("1e-30")
            # Duplicate off-diagonal coordinates give exact singularity; no PD requirement.
            assert row["covariance"][1] == row["covariance"][2]
            covariance = [[F(v) for v in line] for line in row["covariance"]]
            coefficients = (1, 2, -1, -1)
            assert F(row["contrast"]["variance"]) == sum(
                coefficients[i]*covariance[i][j]*coefficients[j] for i in range(4) for j in range(4))


@pytest.mark.parametrize("rotated,names", [(False, ("U", "V")), (True, ("X", "Y"))])
def test_lawful_coordinate_and_orthogonal_basis_changes(rotated, names, tmp_path):
    laws = _laws(names)
    result = run_matrix(_spec(names=names, rotated=rotated), laws=laws, artifact_dir=tmp_path)
    assert result.status == "PASS", result.to_dict()
    replay_matrix_report(result.to_dict())
    with localcontext() as context:
        context.prec = 80
        for law, row in zip(laws, result.to_dict()["joint_numerical_verification"]["laws"]):
            expected = _oracle(law.probs, law.support, rotated=rotated)
            assert all(abs(_decimal(v)-e) < Decimal("1e-30") for v, e in zip(row["target_values"], expected))


@pytest.mark.parametrize("mutation", ["sign", "centering", "frozen_root", "wrong_chain"])
def test_public_bad_root_candidates_are_refuted(checked, mutation, tmp_path, monkeypatch):
    good = checked.components[0].candidate_node
    x = Obs("X")
    centered_x = Add((x, Mul((Const(-1), Expectation(x)))))
    direct = Mul((Const(F(1, 2)), Pow(ScalarParam("gap"), -1), centered_x))
    bad = {"sign": Mul((Const(-1), good)), "centering": Add((good, Const(1))),
           "frozen_root": direct, "wrong_chain": Add((Mul((Const(2), direct)), Mul((Const(-1), good))))}[mutation]
    # The refuted child is withheld, so the PUBLISHED joint rows carry no values
    # (output gate); the joint check's own record is observed just before that
    # redaction (test-only), to keep checking what the check computed.
    from autoeif import matrix_pipeline

    computed = {}
    redact = matrix_pipeline._redact_withheld_joint

    def observe(joint):
        computed["joint"] = copy.deepcopy(joint)
        redact(joint)
    monkeypatch.setattr(matrix_pipeline, "_redact_withheld_joint", observe)
    result = run_matrix(_spec(), laws=(_laws()[0],), artifact_dir=tmp_path,
                        candidate_overrides=(bad, None, None, None))
    assert result.status == "FAIL", result.to_dict()
    assert result.joint_numerical_verification["status"] == "FAIL"
    assert result.joint_numerical_verification["laws"][0]["covariance"] == "[withheld]"
    if mutation == "centering":
        assert computed["joint"]["laws"][0]["covariance"] == (
            checked.joint_numerical_verification["laws"][0]["covariance"])


@pytest.mark.parametrize("mutation", ["root", "interval", "covariance", "uncertainty", "precision", "source"])
def test_rehash_alone_cannot_validate_altered_root_records(checked, mutation):
    report = copy.deepcopy(checked.to_dict())
    joint = report["joint_numerical_verification"]
    row = joint["laws"][0]
    if mutation == "root":
        row["directions"][0]["target_evaluations"][0]["plus"]["roots"][0]["value"] = "999"
    elif mutation == "interval":
        row["target_evaluation"]["roots"][0]["interval"] = ["1", "1"]
    elif mutation == "covariance":
        row["covariance"][0][0] = "999"
    elif mutation == "uncertainty":
        row["directions"][0]["finite_difference_radii"][0][0] = "0"
    elif mutation == "precision":
        joint["root_policy"]["root_width"] = "1/100"
    else:
        report["source_spec"]["estimand"]["program"]["definitions"]["g"]["bracket"] = [-20, 0]
    _rehash(report)
    with pytest.raises(ValueError):
        replay_matrix_report(report)


@pytest.mark.parametrize("bracket,reason", [((0, 1), "interior root"), ((-20, 20), "2 interior roots")])
def test_invalid_gap_branch_precedes_any_child(bracket, reason, monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("child derivation precedes original root-domain validation")
    monkeypatch.setattr(matrix_pipeline.pipeline, "run", forbidden)
    result = run_matrix(_spec(bracket=bracket), laws=(_laws()[0],), artifact_dir=tmp_path)
    assert result.status == "ERROR" and reason in result.error, result.to_dict()


def test_factorized_root_is_outside_matrix_route_scope(tmp_path):
    spec = _spec()
    model = ModelSpec.from_dict({
        "kind": "factorized", "observation": ["X", "Y"],
        "factors": [{"of": "X", "given": [], "status": "known"},
                    {"of": "Y", "given": ["X"], "status": "unrestricted"}],
        "structured_assumptions": [{"kind": "discrete", "of": name} for name in ("X", "Y")]})
    result = run_matrix(replace(spec, model=model), laws=(_laws()[0],), artifact_dir=tmp_path)
    assert result.status == "UNSUPPORTED", result.to_dict()
    assert result.error == (
        "matrix source/check unsupported (_Unsupported): "
        "matrix checks require expression targets and a nonparametric model")
    assert not result.components
    assert result.joint_numerical_verification["status"] == "UNSUPPORTED"
    assert result.joint_numerical_verification["n_directions"] == 0


def test_malformed_nonparametric_root_remains_error(tmp_path):
    spec = _spec()
    program = spec.estimand.params["program"]
    undeclared = Node("expectation", args=(Node("coord", name="Z"),), over=("X", "Y"))
    malformed = replace(program, body=Node(
        "stack", shape=(2, 2), args=(*program.body.args[:3], undeclared)))
    spec = replace(spec, estimand=replace(spec.estimand, params={"program": malformed}))
    result = run_matrix(spec, laws=(_laws()[0],), artifact_dir=tmp_path)
    assert result.status == "ERROR", result.to_dict()
    assert result.error.startswith("matrix source/check error (SpecError): estimand.program:")
    assert "undeclared observation coordinate 'Z'" in result.error
    assert not result.components
    assert result.joint_numerical_verification["status"] == "ERROR"


def test_gap_closure_is_distinct_from_precision_and_work_failure(monkeypatch, tmp_path):
    closed = DiscreteLaw(("X", "Y"), ((F(-1), F(0)), (F(1), F(0))), (F(1, 2), F(1, 2)))
    result = run_matrix(_spec(), laws=(closed,), artifact_dir=tmp_path / "closed")
    assert result.status == "ERROR" and "interior root" in result.error, result.to_dict()
    monkeypatch.setattr(matrix_pipeline, "_TARGET_WORK", 1)
    work = run_matrix(_spec(), laws=(_laws()[0],), artifact_dir=tmp_path / "work")
    assert work.status == "UNSUPPORTED" and "work limit" in work.error, work.to_dict()


def test_insufficient_root_precision_cannot_be_passed_or_dropped(monkeypatch, tmp_path):
    monkeypatch.setattr(matrix_pipeline, "_ROOT_WIDTH", F(1, 100))
    result = run_matrix(_spec(), laws=(_laws()[0],), artifact_dir=tmp_path)
    assert result.status == "UNSUPPORTED" and "uncertainty" in result.error, result.to_dict()


def test_difference_uncertainty_is_divided_by_the_actual_step(monkeypatch, tmp_path):
    monkeypatch.setattr(matrix_pipeline, "_STEPS", tuple(F(1, d*10**40) for d in (1, 2, 4, 8)))
    result = run_matrix(_spec(), laws=(_laws()[0],), artifact_dir=tmp_path)
    assert result.status == "UNSUPPORTED" and "finite-difference interval uncertainty" in result.error, result.to_dict()


def test_original_source_domain_error_is_not_hidden_by_zero_coefficient(monkeypatch, tmp_path):
    spec = _spec()
    program = spec.estimand.params["program"]
    bad = _op("mul", _constant(0), _op("div", _constant(1), _constant(0)))
    body = Node("stack", shape=(2, 2), args=(*program.body.args[:3], bad))
    spec = replace(spec, estimand=replace(spec.estimand, params={"program": replace(program, body=body)}))
    def forbidden(*args, **kwargs):
        raise AssertionError("child ran before original source domains")
    monkeypatch.setattr(matrix_pipeline.pipeline, "run", forbidden)
    result = run_matrix(spec, laws=(_laws()[0],), artifact_dir=tmp_path)
    assert result.status == "ERROR" and "zero denominator" in result.error, result.to_dict()


def test_independent_matrix_interpreter_recomputes_selected_root():
    spec, law = _spec(), _laws()[0]
    program = spec.estimand.params["program"]
    base = evaluate_matrix_target_result(program, law)
    changed = evaluate_matrix_target_result(program, _laws()[1])
    assert base.roots[0].interval != changed.roots[0].interval
    assert base.values[1] == base.values[2]
    assert base.values[0] + base.values[3] == 1


def test_negative_selected_branch_is_lower_projector(tmp_path):
    law = _laws()[0]
    result = run_matrix(_spec(bracket=(-20, 0)), laws=(law,), artifact_dir=tmp_path)
    assert result.status == "PASS", result.to_dict()
    replay_matrix_report(result.to_dict())
    row = result.joint_numerical_verification["laws"][0]
    assert F(row["target_evaluation"]["roots"][0]["interval"][1]) < 0
    with localcontext() as context:
        context.prec = 80
        upper = _oracle(law.probs, law.support)
        lower = (1-upper[0], -upper[1], -upper[2], 1-upper[3])
        assert all(abs(_decimal(v)-e) < Decimal("1e-30") for v, e in zip(row["target_values"], lower))
