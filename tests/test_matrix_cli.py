"""Actual matrix CLI uses the shared compiler and numerical-only result path."""
from __future__ import annotations

import json

from autoeif import cli


def matrix_input():
    return {"estimand": {"kind": "expression", "program": {
        "version": 2, "definitions": {}, "body": {
            "op": "expectation", "law": "P", "over": ["X", "Y"], "body": {
                "op": "stack", "shape": [2, 2], "args": [
                    {"op": "coord", "name": "X"}, {"op": "coord", "name": "Y"},
                    {"op": "mul", "args": [{"op": "coord", "name": "X"},
                                              {"op": "coord", "name": "Y"}]},
                    {"op": "pow", "base": {"op": "coord", "name": "X"}, "power": 2}]}}}},
        "model": {"kind": "nonparametric", "observation": ["X", "Y"],
                  "structured_assumptions": [{"kind": "discrete", "of": "X"},
                                             {"kind": "discrete", "of": "Y"}]}}


def test_real_matrix_cli_writes_ordered_numerical_report_and_bundle(tmp_path, capsys):
    original = matrix_input()
    original["sampling_design"] = {"kind": "adaptive", "history": ["past_Y"]}
    original["inference_request"] = {"mode": "population_derivative"}
    code = cli.main(["derive-report", "--spec-json", json.dumps(original),
                     "--out-dir", str(tmp_path), "--format", "json", "--bundle"])
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert code == 10, "numerical evidence must not get a certificate exit code"
    assert report == json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == "PASS", report
    assert report["verdict"] == "NUMERICALLY_VERIFIED_ONLY"
    assert report["shape"] == [2, 2] and len(report["components"]) == 4
    assert report["joint_numerical_verification"]["status"] == "PASS"
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    assert report["sampling_design_scope"]["unsupported_design"]
    assert not report["sampling_design_scope"]["design_validity_established"]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["kind"] == "matrix_numerical_replay"
    assert manifest["formal_certificate"] is None
    assert (tmp_path / "verify_matrix_bundle.sh").is_file()
    assert not (tmp_path / "certificate.lean").exists()
    assert "no joint Lean certificate" in captured.err


def test_matrix_cli_stronger_proof_request_cannot_pass(tmp_path, capsys):
    code = cli.main(["derive-report", "--spec-json", json.dumps(matrix_input()),
                     "--out-dir", str(tmp_path), "--format", "json", "--require-end-to-end"])
    captured = capsys.readouterr()
    assert code == 23
    assert json.loads(captured.out)["status"] == "PASS"
    assert "cannot be satisfied" in captured.err


def test_matrix_cli_resource_limit_is_explicit_before_default_fixture_expansion(tmp_path, capsys):
    original = matrix_input()
    original["model"]["observation"] += ["W", "Z"]
    code = cli.main(["derive-report", "--spec-json", json.dumps(original),
                     "--out-dir", str(tmp_path), "--format", "json"])
    captured = capsys.readouterr()
    assert code == 2 and not captured.out
    assert "at most three observation coordinates" in captured.err
    assert "explicit bounded finite laws" in captured.err


def test_matrix_cli_does_not_invent_theorem_pdf(tmp_path, capsys):
    code = cli.main(["derive-report", "--spec-json", json.dumps(matrix_input()),
                     "--out-dir", str(tmp_path), "--theorem"])
    assert code == 2
    assert "not supported" in capsys.readouterr().err
    assert not (tmp_path / "theorem.pdf").exists()


def test_matrix_bundle_export_failure_preserves_actual_source_error(tmp_path, capsys):
    original = matrix_input()
    original["estimand"]["program"]["body"]["body"]["args"][0] = {
        "op": "div", "args": [{"op": "const", "value": 1}, {"op": "const", "value": 0}]}
    code = cli.main(["derive-report", "--spec-json", json.dumps(original),
                     "--out-dir", str(tmp_path), "--format", "json", "--bundle"])
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert code == 22, "bundle unavailability must not hide the underlying source error"
    assert report["status"] == "ERROR" and "denominator" in report["error"]
    assert "bundle unavailable" in captured.err
    assert (tmp_path / "report.json").is_file()
