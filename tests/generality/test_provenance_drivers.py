"""Derivation driver workers must not share nuisance-registry lifetimes."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from test_provenance_runtime import _run_control

from autoeif import RV, E, Nuisance
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec
from autoeif.symbols import reset_registry

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_literature_eif_formal as driver  # noqa: E402

SOURCES = (
    {"estimand": {"kind": "mean", "of": "temperature"},
     "model": {"kind": "nonparametric", "observation": ["temperature", "dose"]}},
    {"estimand": {"kind": "covariance", "of": "pressure", "other": "volume"},
     "model": {"kind": "nonparametric", "observation": ["pressure", "volume", "site"]}},
)


def _registry_probe(source):
    # The same nuisance label intentionally has a different definition in each
    # independent problem, as can happen in two unrelated user specifications.
    outcome = RV(source["estimand"]["of"], continuous=True)
    covariate = RV(source["model"]["observation"][-1], continuous=True)
    nuisance = Nuisance("shared_regression", E(outcome, given=(covariate,)))
    nuisance.atom()
    result = run(ProblemSpec.from_dict(source), skip_formal=True)
    # pipeline.run resets the registry at entry. Leave the sentinel after it
    # returns, so reuse of this process is detected before the next reset.
    Nuisance("shared_regression", E(outcome, given=(covariate,)))
    return {"pid": os.getpid(), "candidate": result.candidate_sha,
            "derivative": result.derivative_sha, "verdict": result.verdict}


def _failing_probe(source):
    raise ValueError("synthetic worker failure must reach the driver")


def _driver_isolation_control():
    baseline = []
    try:
        for source in SOURCES:
            reset_registry()
            baseline.append(_registry_probe(source))
        rows = driver._run_isolated(_registry_probe, list(SOURCES) * 2, jobs=2)
        assert len({row["pid"] for row in rows}) == 4
        assert all(row["pid"] != os.getpid() for row in rows)
        for row, expected in zip(rows, baseline * 2):
            assert {key: value for key, value in row.items() if key != "pid"} == {
                key: value for key, value in expected.items() if key != "pid"}
    finally:
        reset_registry()


def test_isolated_driver_matches_independent_examples_and_recycles_every_worker():
    _run_control("test_provenance_drivers", "_driver_isolation_control")


def test_same_process_negative_control_detects_registry_contamination():
    reset_registry()
    try:
        _registry_probe(SOURCES[0])
        with pytest.raises(ValueError, match="already registered with a different"):
            _registry_probe(SOURCES[1])
    finally:
        reset_registry()


def _driver_failure_control():
    with pytest.raises(ValueError, match="synthetic worker failure"):
        driver._run_isolated(_failing_probe, SOURCES, jobs=2)


def test_isolated_driver_propagates_worker_exceptions():
    _run_control("test_provenance_drivers", "_driver_failure_control")
