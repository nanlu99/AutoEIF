"""Installed-package matrix replay data remain portable and numerical only."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from fractions import Fraction

import pytest

from autoeif.bundle import write_matrix_bundle
from autoeif.matrix_pipeline import run_matrix
from autoeif.numeric import DiscreteLaw
from autoeif.spec import ProblemSpec


@pytest.fixture(scope="module")
def matrix_result(tmp_path_factory):
    program = {"version": 2, "definitions": {}, "body": {
        "op": "expectation", "over": ["Y"], "law": "P", "body": {
            "op": "stack", "shape": [2, 1], "args": [
                {"op": "coord", "name": "Y"},
                {"op": "pow", "base": {"op": "coord", "name": "Y"}, "power": 2}]}}}
    spec = ProblemSpec.from_dict({"estimand": {"kind": "expression", "program": program},
                                 "model": {"kind": "nonparametric", "observation": ["Y"],
                                           "structured_assumptions": [{"kind": "discrete", "of": "Y"}]}})
    law = DiscreteLaw(("Y",), ((Fraction(0),), (Fraction(2),), (Fraction(3),)),
                      (Fraction(1, 5), Fraction(1, 5), Fraction(3, 5)))
    result = run_matrix(spec, laws=(law,), artifact_dir=tmp_path_factory.mktemp("matrix-bundle"))
    assert result.status == "PASS", result.to_dict()
    return result


def _replay(out):
    return subprocess.run(["bash", str(out / "verify_matrix_bundle.sh")],
                          cwd=out.parent, env={**os.environ, "PYTHON": sys.executable},
                          text=True, capture_output=True, timeout=120)


def test_bundle_fresh_process_replays_without_original_registry(matrix_result, tmp_path):
    out = tmp_path / "portable bundle"
    manifest = write_matrix_bundle(matrix_result, out)
    assert manifest["formal_certificate"] is None
    assert "installed" in (out / "REPRODUCE.md").read_text()
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    completed = _replay(out)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Numerical matrix replay agrees" in completed.stdout
    assert "no formal proof" in completed.stdout
    assert not (out / "certificate.lean").exists()


def test_bundle_detects_byte_tampering_before_numerical_replay(matrix_result, tmp_path):
    write_matrix_bundle(matrix_result, tmp_path)
    report_path = tmp_path / "report.json"
    report_path.write_text(report_path.read_text() + "\n")
    completed = _replay(tmp_path)
    assert completed.returncode != 0
    assert "FAILED" in completed.stdout + completed.stderr


def test_bundle_manifest_is_bound_to_the_actual_report(matrix_result, tmp_path):
    write_matrix_bundle(matrix_result, tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["matrix_record_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    # Update the plain byte receipt so this tests the semantic manifest binding,
    # not merely the preceding sha256sum gate. Hashes do not authenticate a bundle.
    files = [path for path in tmp_path.iterdir() if path.name != "SHA256SUMS"]
    (tmp_path / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
        for path in sorted(files)))
    completed = _replay(tmp_path)
    assert completed.returncode != 0
    assert "manifest/source/report binding mismatch" in completed.stderr


@pytest.mark.parametrize("mutation", ["boolean_shape", "boolean_version"])
def test_bundle_semantic_binding_does_not_identify_booleans_with_integers(
        matrix_result, tmp_path, mutation):
    write_matrix_bundle(matrix_result, tmp_path)
    name = "spec.json" if mutation == "boolean_shape" else "manifest.json"
    path = tmp_path / name
    record = json.loads(path.read_text())
    if mutation == "boolean_shape":
        record["estimand"]["program"]["body"]["body"]["shape"][1] = True
    else:
        record["version"] = True
    path.write_text(json.dumps(record))
    files = [entry for entry in tmp_path.iterdir() if entry.name != "SHA256SUMS"]
    (tmp_path / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(entry.read_bytes()).hexdigest()}  {entry.name}\n"
        for entry in sorted(files)))
    completed = _replay(tmp_path)
    assert completed.returncode != 0
    assert "manifest/source/report binding mismatch" in completed.stderr
