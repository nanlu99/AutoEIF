"""Public Gaussian model/point transport, with no finite-law substitution."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys

import pytest

from autoeif import cli
from autoeif.bundle import spec_record
from autoeif.spec import ProblemSpec, SpecError


def gaussian_input():
    names = ["Y00", "Y01", "Y10", "Y11"]
    return {
        "estimand": {"kind": "expression", "program": {
            "version": 2, "definitions": {}, "body": {
                "op": "expectation", "law": "P", "over": names,
                "body": {"op": "stack", "shape": [2, 2],
                         "args": [{"op": "coord", "name": name} for name in names]}}}},
        "model": {"kind": "gaussian_fixed_rank", "version": 1,
                  "observation": names, "assumptions": [], "shape": [2, 2], "rank": 1,
                  "entry_layout": [[name, list(divmod(i, 2))] for i, name in enumerate(names)],
                  "known_covariance": [["2", "1", "0", "0"], ["1", "2", "0", "0"],
                                       ["0", "0", "1", "0"], ["0", "0", "0", "1"]],
                  "row_permutation": [0, 1], "column_permutation": [0, 1]}}


def test_gaussian_spec_roundtrip_keeps_noise_but_not_unknown_mean():
    data = gaussian_input()
    spec = ProblemSpec.from_dict(data)
    spec.validate()
    assert spec_record(spec) == data
    assert ProblemSpec.from_dict(spec_record(spec)) == spec
    assert "mean" not in spec_record(spec)["model"]
    assert "point-dependent" in spec.model.describe()
    assert spec.model.tangent_status == "TANGENT_POINT_REQUIRED"
    with pytest.raises(SpecError, match="separate mean point"):
        _ = spec.model.tangent


@pytest.mark.parametrize("change", [
    {"version": True}, {"version": 2}, {"rank": True}, {"rank": 2},
    {"shape": [2, 3]}, {"observation": ["Y01", "Y00", "Y10", "Y11"]},
    {"mean": [["1", "2"], ["3", "6"]]}, {"unknown_noise": True},
    {"known_covariance": [[1.0] * 4] * 4},
])
def test_gaussian_public_model_invalid_or_unknown_declarations_refused(change):
    data = gaussian_input()
    data["model"].update(change)
    with pytest.raises(SpecError):
        spec = ProblemSpec.from_dict(data)
        spec.validate()


def test_gaussian_noise_is_required_and_cannot_leak_to_other_model():
    data = gaussian_input()
    del data["model"]["known_covariance"]
    with pytest.raises(SpecError, match="known_covariance"):
        ProblemSpec.from_dict(data)
    data = gaussian_input()
    data["model"]["kind"] = "nonparametric"
    with pytest.raises(SpecError, match="unknown model fields"):
        ProblemSpec.from_dict(data)


def test_gaussian_model_rejects_discrete_observation_declaration():
    data = gaussian_input()
    data["model"]["structured_assumptions"] = [{"kind": "discrete", "of": "Y00"}]
    with pytest.raises(SpecError, match="counting measure"):
        spec = ProblemSpec.from_dict(data)
        spec.validate()


def _point_file(tmp_path, value=None):
    path = tmp_path / "point.json"
    path.write_text(json.dumps({"mean": [["1", "2"], ["3", "6"]]} if value is None else value))
    return path


def test_gaussian_public_cli_and_fresh_process_bundle(tmp_path, capsys, monkeypatch):
    # The four Gaussian entries must never enter a default discrete fixture.
    def no_finite_fixture(*args, **kwargs):
        raise AssertionError("Gaussian public path called default_laws")

    monkeypatch.setattr("autoeif.numeric.default_laws", no_finite_fixture)
    point = _point_file(tmp_path)
    out = tmp_path / "Gaussian bundle"
    code = cli.main(["derive-report", "--spec-json", json.dumps(gaussian_input()),
                     "--gaussian-point", str(point), "--out-dir", str(out),
                     "--format", "json", "--bundle"])
    captured = capsys.readouterr()
    assert code == 10, captured.err
    report = json.loads(captured.out)
    assert report["status"] == "PASS" and report["backend"] == "gaussian_fixed_rank"
    assert report["verdict"] == "NUMERICALLY_VERIFIED_ONLY"
    assert report["gaussian_record"]["point"] == json.loads(point.read_text())
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    assert not report["matrix_efficiency_established"]
    assert "exact Gaussian" in captured.err
    assert "finite-difference" not in (out / "report.md").read_text()
    assert "exact Gaussian" in (out / "REPRODUCE.md").read_text()
    # This is fresh-process replay, not clean-installed-wheel evidence.
    completed = subprocess.run(
        ["bash", str(out / "verify_matrix_bundle.sh")], cwd=tmp_path,
        env={**os.environ, "PYTHON": sys.executable}, text=True, capture_output=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "no formal proof" in completed.stdout


@pytest.mark.parametrize("point", [None, {"mean": [[1.0, 2], [3, 6]]},
                                   {"mean": [[1, 2], [3, 6]], "known": True}])
def test_gaussian_cli_requires_separate_exact_point(tmp_path, capsys, point):
    args = ["derive-report", "--spec-json", json.dumps(gaussian_input()),
            "--out-dir", str(tmp_path / "out")]
    if point is not None:
        args += ["--gaussian-point", str(_point_file(tmp_path, point))]
    assert cli.main(args) == 2
    captured = capsys.readouterr()
    assert not captured.out and "Gaussian" in captured.err


def test_gaussian_cli_cannot_satisfy_source_proof_request(tmp_path, capsys):
    point = _point_file(tmp_path)
    assert cli.main(["derive-report", "--spec-json", json.dumps(gaussian_input()),
                     "--gaussian-point", str(point), "--out-dir", str(tmp_path / "out"),
                     "--format", "json", "--require-end-to-end"]) == 23
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"


def test_gaussian_point_option_is_not_ignored_by_non_gaussian_route(tmp_path, capsys):
    source = {"estimand": {"kind": "mean", "of": "Y"},
              "model": {"kind": "nonparametric", "observation": ["Y"]}}
    assert cli.main(["derive-report", "--spec-json", json.dumps(source),
                     "--gaussian-point", str(_point_file(tmp_path)),
                     "--out-dir", str(tmp_path / "out")]) == 2
    assert "requires the explicit" in capsys.readouterr().err


def test_gaussian_replay_bundle_cannot_promote_flags_after_rehash(tmp_path, capsys):
    point = _point_file(tmp_path)
    out = tmp_path / "bundle"
    assert cli.main(["derive-report", "--spec-json", json.dumps(gaussian_input()),
                     "--gaussian-point", str(point), "--out-dir", str(out),
                     "--format", "json", "--bundle"]) == 10
    original = json.loads(capsys.readouterr().out)
    from autoeif.matrix_pipeline import replay_matrix_report

    for value in (True, 1):
        report = copy.deepcopy(original)
        report["matrix_efficiency_established"] = value
        import hashlib

        body = {k: v for k, v in report.items() if k != "matrix_record_sha256"}
        report["matrix_record_sha256"] = hashlib.sha256(json.dumps(
            body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            allow_nan=False).encode()).hexdigest()
        with pytest.raises(ValueError):
            replay_matrix_report(report)
