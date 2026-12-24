"""Worked examples: matrix (301/6, four coefficients) and adaptive sampling (4/27).

The two driver scripts under examples/matrix_and_adaptive/ are run as subprocesses
without Lean (numerical layer only).  The expected numbers are written out here
independently of the drivers.  A tampered request must make a driver exit
non-zero (negative control).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import autoeif

CASES = Path(__file__).resolve().parents[1] / "examples" / "matrix_and_adaptive"
FORBIDDEN = ("holy" + "labs", "net" + "scratch", "jun" + "weil")
SRC = str(Path(autoeif.__file__).resolve().parents[1])


def _run(script: str, out: Path, *extra: str):
    env = {**os.environ, "PYTHONPATH": SRC + os.pathsep + os.environ.get("PYTHONPATH", ""),
           "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, str(CASES / script), "--out-dir", str(out), *extra],
                          capture_output=True, text=True, env=env, timeout=900, check=False)


def test_request_files_are_the_pinned_inputs():
    pins = {"matrix_request.json": "38d822a838e764fa44eb7eeec97ae3d63b4f623d35470a02dd1834878082d836",
            "adaptive_request.json": "94d938568086cf3094e883df1e584bd4c071c49e954e9a466703abd34aba78c6"}
    for name, digest in pins.items():
        assert hashlib.sha256((CASES / name).read_bytes()).hexdigest() == digest


@pytest.fixture(scope="module")
def matrix_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("matrix")
    return _run("run_matrix_example.py", out), out


@pytest.fixture(scope="module")
def adaptive_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("adaptive")
    return _run("run_adaptive_example.py", out), out


def test_matrix_example_numbers(matrix_run):
    proc, out = matrix_run
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "RESULT: PASS" in proc.stdout
    summary = json.loads((out / "matrix_summary.json").read_text())
    assert summary["target_value"] == "301/6"
    assert summary["eif_coefficients_row_major_Y11_Y12_Y21_Y22"] == [
        "-355/108", "1471/216", "2551/324", "7151/648"]
    assert summary["jacobian"] == ["7/3", "4", "6", "431/36"]
    assert summary["status"] == "NUMERICALLY_VERIFIED_ONLY" and summary["formal_status"] == "SKIPPED"
    assert len(summary["eight_checks"]) == 8 and all(summary["eight_checks"].values())
    assert summary["scope"]["tangent_connection"] == "DECLARED"
    assert summary["scope"]["statistical_model_tangent_kernel_proved"] is False
    for name in ("matrix_summary.json", "matrix_public_report.json"):
        assert not any(word in (out / name).read_text() for word in FORBIDDEN)


def test_adaptive_example_numbers(adaptive_run):
    proc, out = adaptive_run
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "RESULT: PASS" in proc.stdout
    summary = json.loads((out / "adaptive_summary.json").read_text())
    assert summary["target_value"] == "4/27"
    assert summary["component_values"] == ["1/3", "3/4"]
    assert summary["chain_partials"] == ["8/9", "-16/81"]
    assert len(summary["candidate_16_histories"]) == 16
    assert summary["candidate_16_histories"][0] == "-88/81"
    assert summary["status"] == "NUMERICALLY_VERIFIED_ONLY" and summary["formal_status"] == "SKIPPED"
    assert all(row["passed"] for row in summary["verification"]["checks"])
    assert summary["scope"]["finite_horizon_experiment"] is True


def test_tampered_matrix_request_exits_nonzero(tmp_path):
    request = json.loads((CASES / "matrix_request.json").read_text())
    # another rank-one evaluation point: the values differ from the expected ones
    request["point"]["mean"] = [["1", "1"], ["2", "2"]]
    scratch = tmp_path / "cases"
    scratch.mkdir()
    for name in ("_common.py", "run_matrix_example.py"):
        (scratch / name).write_text((CASES / name).read_text())
    (scratch / "matrix_request.json").write_text(json.dumps(request))
    env = {**os.environ, "PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run([sys.executable, str(scratch / "run_matrix_example.py"), "--out-dir",
                           str(tmp_path / "out")], capture_output=True, text=True, env=env, timeout=900, check=False)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "[FAIL]" in proc.stdout and "RESULT: FAIL" in proc.stdout


def test_tampered_adaptive_request_exits_nonzero(tmp_path):
    request = json.loads((CASES / "adaptive_request.json").read_text())
    request["law"]["probs"] = ["1/4", "1/4", "1/4", "1/4"]     # a different outcome law: target != 4/27
    scratch = tmp_path / "cases"
    scratch.mkdir()
    for name in ("_common.py", "run_adaptive_example.py"):
        (scratch / name).write_text((CASES / name).read_text())
    (scratch / "adaptive_request.json").write_text(json.dumps(request))
    env = {**os.environ, "PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run([sys.executable, str(scratch / "run_adaptive_example.py"), "--out-dir",
                           str(tmp_path / "out")], capture_output=True, text=True, env=env, timeout=900, check=False)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "RESULT: FAIL" in proc.stdout


def test_the_leaf_listing_skips_the_runners_build_scratch(tmp_path):
    """The drivers print and copy the leaf without the runner's `_audit/<random>/` build directory."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("matrix_adaptive_common", CASES / "_common.py")
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    leaf = tmp_path / "leaf"
    (leaf / "_audit" / "ref-x1y2z3").mkdir(parents=True)
    (leaf / "_audit" / "ref-x1y2z3" / "AutoEIFCert.olean").write_bytes(b"\0olean")
    (leaf / "report.json").write_text("{}")
    (leaf / "conditional_score.lean").write_text("-- source\n")
    names = common.copy_leaf(leaf, tmp_path / "copy")
    assert names == ["conditional_score.lean", "report.json"]
    assert not (tmp_path / "copy" / "_audit").exists()
