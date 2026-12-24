"""Public fixed-time commands serialize declared-scope records, never EIF verdicts."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

import pytest
from test_sampling_fixed_time import ALPHA, PATH, _data

import autoeif
from autoeif import cli
from autoeif.sampling_fixed_time import fixed_time_interval
from autoeif.spec import ProblemSpec


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return str(path)


def _files(tmp_path, *, data=None, trajectory=None):
    source = _data() if data is None else data
    path = [[str(value) for value in row] for row in PATH] if trajectory is None else trajectory
    return (_write(tmp_path / "spec.json", source),
            _write(tmp_path / "trajectory.json", path))


def _args(spec, trajectory, *extra):
    return ["fixed-time-interval", "--spec", spec, "--trajectory", trajectory,
            "--alpha", "1/5", *extra]


def _expected(data=None):
    return fixed_time_interval(ProblemSpec.from_dict(_data() if data is None else data),
                               PATH, alpha=ALPHA).to_dict()


def _rehash(report):
    body = {key: value for key, value in report.items() if key != "fixed_time_record_sha256"}
    report["fixed_time_record_sha256"] = hashlib.sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()


def _scope(report):
    assert report["status"] == "PASS"
    assert report["assumption_status"] == "DECLARED_NOT_AUTHENTICATED"
    assert report["scope"] == "fixed_horizon_under_declared_finite_experiment"
    assert report["formal_verification"]["status"] == "UNSUPPORTED"
    assert all(report[key] is False for key in (
        "anytime_valid", "clt_established", "sequential_efficiency_established",
        "design_validity_established"))
    assert "verdict" not in report and "population" not in report and "candidate" not in report


def test_actual_fixed_time_command_and_replay_preserve_the_existing_complete_record(tmp_path, capsys):
    spec, trajectory = _files(tmp_path, trajectory=[[0, "1", 1], [1, 0, "0"]])
    assert cli.main(_args(spec, trajectory, "--max-leaves", "64")) == 0
    captured = capsys.readouterr()
    assert not captured.err
    report = json.loads(captured.out)
    assert report == _expected()
    _scope(report)
    saved = _write(tmp_path / "record.json", report)
    assert cli.main(["replay-fixed-time-interval", "--report", saved, "--max-leaves", "64"]) == 0
    replayed = capsys.readouterr()
    assert not replayed.err and json.loads(replayed.out) == report


def test_declared_fractional_outcome_uses_exact_json_rational_input(tmp_path, capsys):
    data = _data(1)
    data["sampling_design"]["policy"]["definition"]["levels"]["outcome"] = ["0", "1/2", "1"]
    spec, trajectory = _files(tmp_path, data=data, trajectory=[[0, 1, "1/2"]])
    assert cli.main(_args(spec, trajectory)) == 0
    captured = capsys.readouterr()
    expected = fixed_time_interval(ProblemSpec.from_dict(data), ((F(0), F(1), F(1, 2)),),
                                   alpha=ALPHA).to_dict()
    assert not captured.err and json.loads(captured.out) == expected


def test_interval_command_needs_no_population_pipeline_or_default_law(monkeypatch, tmp_path, capsys):
    import autoeif.numeric

    def forbidden(*args, **kwargs):
        raise AssertionError("interval command requested a population derivation or test law")

    monkeypatch.setattr(cli, "run", forbidden)
    monkeypatch.setattr(autoeif.numeric, "default_laws", forbidden)
    spec, trajectory = _files(tmp_path)
    assert cli.main(_args(spec, trajectory)) == 0
    _scope(json.loads(capsys.readouterr().out))


def test_fresh_process_commands_work_outside_checkout_with_the_imported_package(tmp_path):
    spec, trajectory = _files(tmp_path)
    # Select the same imported package in editable or installed test environments;
    # the child uses no test helper, repository-relative fixture or live registry.
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(autoeif.__file__).resolve().parent.parent)

    def invoke(arguments):
        return subprocess.run([sys.executable, "-m", "autoeif.cli", *arguments],
                              cwd=tmp_path, env=environment, text=True,
                              capture_output=True, timeout=120)

    direct = invoke(_args(spec, trajectory))
    assert direct.returncode == 0, direct.stdout + direct.stderr
    report = json.loads(direct.stdout)
    assert report == _expected()
    _scope(report)
    saved = _write(tmp_path / "fresh record.json", report)
    replay = invoke(["replay-fixed-time-interval", "--report", saved])
    assert replay.returncode == 0, replay.stdout + replay.stderr
    assert json.loads(replay.stdout) == report


@pytest.mark.parametrize("trajectory", [[], [[0, 1]], [[0, 1, 1.0], [1, 0, 0]],
    [[False, 1, 1], [1, 0, 0]], [[0, "1.0", 1], [1, 0, 0]],
    [[0, 1, "1/0"], [1, 0, 0]], [[0, 1, 2], [1, 0, 0]], {"trajectory": [[0, 1, 1]]}])
def test_malformed_or_inexact_trajectory_is_an_honest_input_refusal(tmp_path, capsys, trajectory):
    spec, path = _files(tmp_path, trajectory=trajectory)
    assert cli.main(_args(spec, path)) == 2
    captured = capsys.readouterr()
    assert not captured.out and captured.err.startswith("error: ")
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("alpha", ["0", "1", "-1", "0.2", "nan", "1/0", "__import__('os')"])
def test_explicit_alpha_reuses_exact_rational_and_confidence_validation(tmp_path, capsys, alpha):
    spec, trajectory = _files(tmp_path)
    arguments = _args(spec, trajectory)
    arguments[arguments.index("--alpha") + 1] = alpha
    assert cli.main(arguments) == 2
    captured = capsys.readouterr()
    assert not captured.out and captured.err.startswith("error: ")


@pytest.mark.parametrize("replay", [False, True])
def test_existing_leaf_resource_budget_has_a_distinct_nonzero_exit(tmp_path, capsys, replay):
    if replay:
        saved = _write(tmp_path / "record.json", _expected())
        arguments = ["replay-fixed-time-interval", "--report", saved, "--max-leaves", "63"]
    else:
        spec, trajectory = _files(tmp_path)
        arguments = _args(spec, trajectory, "--max-leaves", "63")
    assert cli.main(arguments) == 14
    captured = capsys.readouterr()
    assert not captured.out and "error: fixed-time resource limit:" in captured.err
    assert "max_leaves" in captured.err


def test_anytime_request_and_unknown_spec_fields_are_not_promoted_to_fixed_time(tmp_path, capsys):
    for field in ("anytime", "unknown"):
        data = _data()
        if field == "anytime":
            data["inference_request"] = {"mode": "anytime"}
        else:
            data["population"] = {"unknown": True}
        spec, trajectory = _files(tmp_path, data=data)
        assert cli.main(_args(spec, trajectory)) == 2
        captured = capsys.readouterr()
        assert not captured.out and ("anytime" if field == "anytime" else "unknown") in captured.err


@pytest.mark.parametrize("mutation", ["estimate", "scope", "unknown", "float", "anytime"])
def test_replay_rejects_tampering_even_after_record_rehash(tmp_path, capsys, mutation):
    report = copy.deepcopy(_expected())
    if mutation == "estimate":
        report["estimate"] = str(F(report["estimate"]) + 1)
    elif mutation == "scope":
        report["anytime_valid"] = True
    elif mutation == "unknown":
        report["unknown"] = "extra field"
    elif mutation == "float":
        report["alpha"] = 0.2
    else:
        report["source_spec"]["inference_request"] = {"mode": "anytime"}
        report["source_spec_sha256"] = hashlib.sha256(json.dumps(
            report["source_spec"], sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    _rehash(report)
    saved = _write(tmp_path / "tampered.json", report)
    assert cli.main(["replay-fixed-time-interval", "--report", saved]) == 2
    captured = capsys.readouterr()
    assert not captured.out and captured.err.startswith("error: ")


@pytest.mark.parametrize("command", ["fixed-time-interval", "replay-fixed-time-interval"])
def test_help_documents_command_specific_success_and_no_formal_or_anytime_claim(command, capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main([command, "--help"])
    assert stopped.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "Exit 0" in help_text and "not formal verification" in help_text
    assert "DECLARED_NOT_AUTHENTICATED" in help_text and "anytime" in help_text
    assert "exit 14" in help_text and "Exit 2" in help_text


def test_missing_file_and_malformed_json_preserve_the_underlying_error(tmp_path, capsys):
    missing = str(tmp_path / "absent.json")
    assert cli.main(["replay-fixed-time-interval", "--report", missing]) == 2
    assert "absent.json" in capsys.readouterr().err
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    assert cli.main(["replay-fixed-time-interval", "--report", str(broken)]) == 2
    captured = capsys.readouterr()
    assert not captured.out and "invalid specification JSON" in captured.err


def test_stdout_write_failure_obeys_the_documented_io_exit(tmp_path, capsys, monkeypatch):
    spec, trajectory = _files(tmp_path)
    real_print = print

    def broken_stdout(*args, **kwargs):
        if kwargs.get("file") is sys.stderr:
            return real_print(*args, **kwargs)
        raise OSError("simulated stdout write failure")

    monkeypatch.setattr(cli, "print", broken_stdout, raising=False)
    assert cli.main(_args(spec, trajectory)) == 2
    captured = capsys.readouterr()
    assert not captured.out and "simulated stdout write failure" in captured.err
