"""Public Gaussian matrix wiring and replay."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from fractions import Fraction as F

import pytest
from test_gaussian_fixed_rank import CONTRAST, COORDS, INDICES, LAYOUT, MEAN, SIGMA, _program
from test_matrix_pipeline import _laws as _ordinary_laws
from test_matrix_pipeline import _spec as _ordinary_spec

from autoeif import matrix_pipeline, pipeline
from autoeif.bundle import spec_record
from autoeif.gaussian_fixed_rank import (
    GaussianFixedRankModel,
    GaussianMeanPoint,
    derive_gaussian_fixed_rank,
)
from autoeif.ir import Const, candidate_hash, raw_to_json
from autoeif.matrix_pipeline import replay_matrix_report, run_matrix
from autoeif.spec import EstimandSpec, ModelSpec, ProblemSpec
from autoeif.target import Node


def _model(**changes):
    data = dict(shape=(2, 2), rank=1, entry_layout=LAYOUT, known_covariance=SIGMA,
                row_permutation=(0, 1), column_permutation=(0, 1))
    return GaussianFixedRankModel(**(data | changes))


def _spec(model=None, program=None):
    model = _model() if model is None else model
    names = tuple(name for name, _ in model.entry_layout)
    return ProblemSpec(
        EstimandSpec("expression", {"program": _program(names) if program is None else program}),
        ModelSpec(kind="gaussian_fixed_rank", observation=names, gaussian_fixed_rank=model))


def _result(*, model=None, point=None, contrast=CONTRAST):
    return run_matrix(_spec(model), gaussian_point=GaussianMeanPoint(MEAN) if point is None else point,
                      fixed_contrast=contrast)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _rehash(report, *, backend=False):
    if backend:
        record = report["gaussian_record"]
        record["gaussian_record_sha256"] = _digest({
            key: value for key, value in record.items() if key != "gaussian_record_sha256"})
    report["matrix_record_sha256"] = _digest({
        key: value for key, value in report.items() if key != "matrix_record_sha256"})


def test_public_gaussian_result_binds_original_source_model_point_and_actual_components():
    spec, point = _spec(), GaussianMeanPoint(MEAN)
    result = run_matrix(spec, gaussian_point=point, fixed_contrast=CONTRAST)
    internal = derive_gaussian_fixed_rank(_program(), _model(), point, fixed_contrast=CONTRAST)
    assert result.status == result.numerical.status == "PASS", result.to_dict()
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
    assert result.shape == (2, 2) and result.components == ()
    assert result.gaussian_result.to_dict() == internal.to_dict()
    report, record = result.to_dict(), internal.to_dict()
    assert report["source_spec"] == spec_record(spec)
    assert report["source_spec_sha256"] == _digest(spec_record(spec))
    assert report["backend"] == "gaussian_fixed_rank" and report["gaussian_record"] == record
    assert record["point"] == point.to_dict() and record["model"] == _model().to_dict()
    assert report["ordered_indices"] == [list(index) for index in INDICES]
    for index, entry, program, node in zip(INDICES, report["components"],
                                          record["component_programs"], internal.candidates):
        assert entry["index"] == list(index) and entry["source_program"] == program
        assert entry["source_program_sha256"] == _digest(program)
        assert entry["candidate_ir"] == json.loads(raw_to_json(node))
        assert entry["candidate_sha256"] == candidate_hash(node)
        assert "report" not in entry and "raw_replay" not in entry
    joint = report["joint_numerical_verification"]
    assert joint["method"] == "exact_gaussian_score_span_moments"
    assert joint["n_directions"] == 3 and joint["n_component_comparisons"] == 12
    assert joint["checks"] == record["checks"] and "laws" not in joint
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    assert all(report[key] is False for key in (
        "matrix_efficiency_established", "clt_established", "confidence_interval_validity_established"))
    assert not record["qmd_proved"] and not record["ci_valid"]
    assert not report["sampling_design_scope"]["design_validity_established"]
    markdown = result.to_markdown()
    assert "Exact Gaussian moments" in markdown and "supplied evaluation point" in markdown
    assert "finite-difference" not in markdown and "Finite-law" not in markdown
    replayed_spec, nodes = replay_matrix_report(json.loads(json.dumps(report)))
    assert replayed_spec == spec
    assert tuple(map(candidate_hash, nodes)) == tuple(map(candidate_hash, internal.candidates))


def test_gaussian_dispatch_never_calls_finite_law_or_scalar_tangent_paths(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Gaussian public route used a finite-law/scalar tangent path")

    monkeypatch.setattr(matrix_pipeline, "_source_plan", forbidden)
    monkeypatch.setattr(pipeline, "run", forbidden)
    monkeypatch.setattr(ModelSpec, "tangent", property(forbidden))
    result = _result()
    assert result.status == "PASS", result.to_dict()
    assert replay_matrix_report(result.to_dict())[0] == result.spec


def test_separate_mean_point_changes_candidates_without_becoming_known_model_data():
    original = _result()
    scaled = _result(point=GaussianMeanPoint(((F(2), F(4)), (F(6), F(12)))))
    before, after = original.to_dict(), scaled.to_dict()
    assert original.status == scaled.status == "PASS"
    assert before["source_spec"] == after["source_spec"]
    assert before["source_spec_sha256"] == after["source_spec_sha256"]
    assert before["gaussian_record"]["model_sha256"] == after["gaussian_record"]["model_sha256"]
    assert before["gaussian_record"]["point_sha256"] != after["gaussian_record"]["point_sha256"]
    assert before["gaussian_record"]["candidate_sha256"] != after["gaussian_record"]["candidate_sha256"]
    assert "mean" not in before["source_spec"]["model"]
    assert replay_matrix_report(after)[0] == original.spec


def test_rechart_and_noise_scale_reuse_the_existing_information_geometry():
    original = _result()
    rechart = _result(model=_model(row_permutation=(1, 0)))
    doubled_noise = _result(model=_model(
        known_covariance=tuple(tuple(2 * value for value in row) for row in SIGMA)))
    assert rechart.status == doubled_noise.status == "PASS"
    baseline = original.to_dict()["gaussian_record"]
    changed_chart = rechart.to_dict()["gaussian_record"]
    changed_noise = doubled_noise.to_dict()["gaussian_record"]
    assert changed_chart["candidate_sha256"] == changed_noise["candidate_sha256"] == baseline["candidate_sha256"]
    assert changed_chart["chart"] != baseline["chart"]
    assert [[F(value) for value in row] for row in changed_noise["candidate_covariance"]] == [
        [2 * F(value) for value in row] for row in baseline["candidate_covariance"]]
    assert replay_matrix_report(rechart.to_dict())[0] == rechart.spec
    assert replay_matrix_report(doubled_noise.to_dict())[0] == doubled_noise.spec


def test_coordinated_coordinate_layout_noise_and_point_transpose_preserves_components():
    permutation = (0, 2, 1, 3)
    model = _model(
        entry_layout=tuple((COORDS[k], INDICES[i]) for i, k in enumerate(permutation)),
        known_covariance=tuple(tuple(SIGMA[i][j] for j in permutation) for i in permutation))
    transposed = _result(model=model, point=GaussianMeanPoint(((F(1), F(3)), (F(2), F(6)))),
                         contrast=tuple(CONTRAST[k] for k in permutation))
    original = _result()
    assert transposed.status == "PASS", transposed.to_dict()
    baseline = original.to_dict()["gaussian_record"]["candidate_sha256"]
    assert transposed.to_dict()["gaussian_record"]["candidate_sha256"] == [baseline[k] for k in permutation]
    assert candidate_hash(transposed.gaussian_result.contrast_candidate) == candidate_hash(
        original.gaussian_result.contrast_candidate)
    assert replay_matrix_report(transposed.to_dict())[0] == transposed.spec


@pytest.mark.parametrize("mutation", [
    "source", "source_model", "nested_noise", "point", "layout", "candidate",
    "contrast", "component", "component_source", "component_candidate",
    "finite_law", "support", "backend", "sampling"])
def test_public_replay_refuses_rehashed_original_bindings_or_backend_changes(mutation):
    report = copy.deepcopy(_result().to_dict())
    record = report["gaussian_record"]
    if mutation == "source":
        entries = report["source_spec"]["estimand"]["program"]["body"]["body"]["args"]
        entries[0], entries[1] = entries[1], entries[0]
    elif mutation == "source_model":
        changed = _spec(_model(known_covariance=tuple(tuple(2 * v for v in row) for row in SIGMA)))
        report["source_spec"] = spec_record(changed)
    elif mutation == "nested_noise":
        record["model"]["known_covariance"][0][0] = "3"
        record["model_sha256"] = _digest(record["model"])
    elif mutation == "point":
        record["point"]["mean"] = [["2", "2"], ["3", "3"]]
        record["point_sha256"] = _digest(record["point"])
    elif mutation == "layout":
        entries = record["model"]["entry_layout"]
        entries[0][0], entries[1][0] = entries[1][0], entries[0][0]
        record["model_sha256"] = _digest(record["model"])
    elif mutation == "candidate":
        record["candidates"][0] = json.loads(raw_to_json(Const(F(0))))
        record["candidate_sha256"][0] = candidate_hash(Const(F(0)))
    elif mutation == "contrast":
        report["fixed_contrast"][0] = "2"
    elif mutation == "component":
        report["components"][0]["index"] = [0, 1]
    elif mutation == "component_source":
        entry = report["components"][0]
        entry["source_program"] = copy.deepcopy(report["components"][1]["source_program"])
        entry["source_program_sha256"] = _digest(entry["source_program"])
    elif mutation == "component_candidate":
        entry = report["components"][0]
        entry["candidate_ir"] = json.loads(raw_to_json(Const(F(0))))
        entry["candidate_sha256"] = candidate_hash(Const(F(0)))
    elif mutation == "finite_law":
        report["joint_numerical_verification"]["laws"] = []
    elif mutation == "support":
        record["statistical_parameter_domain"] = "finite_law_only"
    elif mutation == "backend":
        report["backend"] = "other_backend"
    else:
        report["sampling_design_scope"]["design_validity_established"] = True
    report["source_spec_sha256"] = _digest(report["source_spec"])
    _rehash(report, backend=True)
    with pytest.raises(ValueError):
        replay_matrix_report(report)


@pytest.mark.parametrize("mutation", [
    "inner_version", "outer_version", "check", "false_flag", "outer_false_flag"])
def test_public_replay_preserves_json_boolean_integer_distinctions(mutation):
    report = copy.deepcopy(_result().to_dict())
    record = report["gaussian_record"]
    if mutation == "inner_version":
        record["version"] = True
    elif mutation == "outer_version":
        report["version"] = True
    elif mutation == "check":
        record["checks"]["candidate_in_score_span"] = 1
    elif mutation == "false_flag":
        record["qmd_proved"] = 0
    else:
        report["clt_established"] = 0
    # Deliberately retain the stale inner hash, exposing dict equality's True==1
    # and False==0 instead of testing only a changed inner hash receipt.
    _rehash(report)
    with pytest.raises(ValueError):
        replay_matrix_report(report)


@pytest.mark.parametrize("arguments,status,reason", [
    ({}, "ERROR", "gaussian_point"),
    ({"gaussian_point": MEAN}, "ERROR", "gaussian_point"),
    ({"gaussian_point": GaussianMeanPoint(MEAN), "laws": ()}, "UNSUPPORTED", "finite laws"),
    ({"gaussian_point": GaussianMeanPoint(MEAN), "candidate_overrides": (None,) * 4},
     "UNSUPPORTED", "overrides"),
    ({"gaussian_point": GaussianMeanPoint(((F(1), F(0)), (F(0), F(1))))}, "ERROR", "rank"),
])
def test_gaussian_refusals_are_diagnostic_reports_not_finite_law_passes(arguments, status, reason):
    result = run_matrix(_spec(), **arguments)
    assert result.status == status and reason in result.error
    report = result.to_dict()
    assert report["backend"] == "gaussian_fixed_rank" and report["gaussian_record"] is None
    assert report["components"] == [] and "laws" not in report["joint_numerical_verification"]
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    with pytest.raises(ValueError):
        replay_matrix_report(report)


def test_nonlinear_source_is_refused_without_replacing_it_by_the_mean():
    program = _program()
    stack = program.body.args[0]
    entries = (Node("pow", args=(stack.args[0],), power=2), *stack.args[1:])
    nonlinear = replace(program, body=replace(program.body, args=(replace(stack, args=entries),)))
    result = run_matrix(_spec(program=nonlinear), gaussian_point=GaussianMeanPoint(MEAN))
    assert result.status == "UNSUPPORTED" and "linear matrix mean" in result.error
    assert result.gaussian_result is None
    assert result.to_dict()["source_spec"]["estimand"]["program"] == nonlinear.to_dict()


def test_ordinary_matrix_path_report_has_no_gaussian_fields_and_replays(tmp_path):
    result = run_matrix(_ordinary_spec(), laws=_ordinary_laws(), artifact_dir=tmp_path)
    assert result.status == "PASS", result.to_dict()
    report = result.to_dict()
    assert result.gaussian_result is None
    assert "backend" not in report and "gaussian_record" not in report
    assert report["joint_numerical_verification"]["method"] == "original_ast_finite_difference_falsification"
    assert len(report["components"]) == 4 and all("report" in entry for entry in report["components"])
    assert replace(result, gaussian_result=None).to_dict() == report
    assert "finite-difference" in result.to_markdown()
    assert replay_matrix_report(report)[0] == result.spec


def test_gaussian_point_is_refused_for_an_ordinary_model_before_derivation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unsupported Gaussian point reached scalar derivation")

    monkeypatch.setattr(pipeline, "run", forbidden)
    result = run_matrix(_ordinary_spec(), laws=_ordinary_laws(), gaussian_point=GaussianMeanPoint(MEAN))
    assert result.status == "ERROR" and "only supported" in result.error
