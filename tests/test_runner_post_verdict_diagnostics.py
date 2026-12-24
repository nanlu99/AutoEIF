"""Display-only diagnostics run after the verdict and never change it.

``runner.run_case`` computes ``normalized_output`` (``_normalised_text``) and the
per-pass ``profile`` (``instrument.profile_dsl_estimand``, which re-runs the six
compiler passes) only after every verdict field is final, so a slow profile
cannot spend a case's whole budget before its verdict exists. They run after an
optional ``verdict_ready`` hand-over that the generalisation-benchmark runner
(``scripts/run_generalisation_dev.py``) uses to keep a verdict whose diagnostics
overran the budget. Rows also record where the time went: ``phase_seconds``,
``derivation_seconds``, ``expression_size``, ``raw_output_chars`` and
``profile``.
"""
from __future__ import annotations

import importlib.util
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest
import sympy as sp

from benchmarks.literature_eif.harness import runner
from benchmarks.literature_eif.harness.runner import CaseResult, run_case
from benchmarks.literature_eif.harness.schema import Manifest
from benchmarks.literature_eif.harness.status import (
    ComparisonStatus,
    EquivalenceLevel,
    FormalStatus,
    NumericalStatus,
    Severity,
)

REPO = Path(__file__).resolve().parents[1]
CASE_ID = "B02_frangakis_mar_mean"           # a small DSL case: it has a profile
PHASES = {"derive", "contract", "compare", "numeric", "normalise", "profile"}
#: Everything a scorer or a generalisation-benchmark row reads. (``warnings`` is left out:
#: it records what the DERIVATION emitted, and the second derivation in one
#: process can be served from the engine's caches without re-emitting.)
VERDICT_FIELDS = (
    "benchmark_id", "severity", "equivalence_level", "comparison_status",
    "numerical_status", "formal_status", "reference_selfcheck", "comparison",
    "numerical", "adjudication", "notes", "autoeif_verdict", "autoeif_route",
    "tangent_status", "dependency_contract", "assumptions", "error",
    "raw_output", "latex_output", "expression_size", "raw_output_chars",
)


def _load_dev_runner():
    path = REPO / "scripts/run_generalisation_dev.py"
    spec = importlib.util.spec_from_file_location("generalisation_dev_runner_t", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def row():
    manifest = Manifest.load(REPO / "benchmarks/literature_eif/manifest.yaml")
    return next(r for r in manifest.rows if r.benchmark_id == CASE_ID)


@pytest.fixture(scope="module")
def runs(row):
    from autoeif.symbols import reset_registry

    reset_registry()
    handed_over = []

    def keep(result):
        # What the caller sees at hand-over time, before any diagnostic ran.
        handed_over.append((result, dict(result.to_dict())))

    with_profile = run_case(row, REPO, with_profile=True, verdict_ready=keep)
    reset_registry()
    without_profile = run_case(row, REPO, with_profile=False)
    return with_profile.to_dict(), without_profile.to_dict(), handed_over


def test_verdict_fields_are_identical_with_and_without_the_profile(runs):
    with_profile, without_profile, _ = runs
    for key in VERDICT_FIELDS:
        assert with_profile[key] == without_profile[key], key
    # The control is a real profile on one side and none on the other.
    assert with_profile["profile"].get("available") is True, with_profile["profile"]
    assert without_profile["profile"] == {}


def test_the_profile_decides_no_generalisation_row(runs):
    """``reasons_of`` scans ``profile`` only for obstruction/refusal KEYS, and a
    profile has none; so the metrics of a row are the same without it."""
    dev = _load_dev_runner()
    with_profile, without_profile, _ = runs
    assert not any("obstruction" in k.lower() or "refus" in k.lower()
                   for k in with_profile["profile"])
    assert dev.reasons_of(with_profile) == dev.reasons_of(without_profile)
    item = SimpleNamespace(is_refusal=False, expected_label="PASS-A")
    assert dev.metrics(item, with_profile, 3) == dev.metrics(item, without_profile, 3)


def test_the_verdict_is_handed_over_before_the_diagnostics_run(runs):
    with_profile, _, handed_over = runs
    assert len(handed_over) == 1
    result, at_hand_over = handed_over[0]
    assert isinstance(result, CaseResult)
    for key in VERDICT_FIELDS:
        assert at_hand_over[key] == with_profile[key], key
    assert at_hand_over["profile"] == {}
    assert at_hand_over["normalized_output"] == ""
    assert at_hand_over["phase_seconds"]["profile"] is None
    assert with_profile["normalized_output"] != ""


def test_rows_record_where_the_time_went(runs):
    with_profile, without_profile, _ = runs
    for res in (with_profile, without_profile):
        phases = res["phase_seconds"]
        assert set(phases) == PHASES
        for name in ("derive", "contract", "compare", "numeric", "normalise"):
            assert isinstance(phases[name], float) and phases[name] >= 0.0, name
        # derive + contract partition the derivation's wall time.
        assert abs(phases["derive"] + phases["contract"] - res["derivation_seconds"]) < 1e-6
        assert res["raw_output_chars"] == len(res["raw_output"])  # short output: untruncated
        assert set(res["expression_size"]) == {"ops", "nodes", "chars"}
    assert isinstance(with_profile["phase_seconds"]["profile"], float)
    assert without_profile["phase_seconds"]["profile"] is None


# ------------------------------------- the generalisation-benchmark runner's budget


def _verdict(row_in, **phases) -> CaseResult:
    return CaseResult(
        benchmark_id=row_in.benchmark_id, severity=Severity.PASS_REFERENCE_MATCH,
        equivalence_level=EquivalenceLevel.A,
        comparison_status=ComparisonStatus.EXACT_REFERENCE_FORM,
        numerical_status=NumericalStatus.PASS, formal_status=FormalStatus.NOT_ATTEMPTED,
        entry_surface="dsl", raw_output="phi", reference_selfcheck="PASS",
        phase_seconds={"derive": 1.0, "contract": 0.5, "compare": 0.2, "numeric": 0.1,
                       "normalise": None, "profile": None, **phases},
        raw_output_chars=3)


def _run_item_with(dev, fake_run_case, monkeypatch):
    monkeypatch.setattr(runner, "run_case", fake_run_case)
    previous = signal.getsignal(signal.SIGALRM)
    try:
        return dev.run_item("benchmarks.generalisation.dev.H02_att", False, 600)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_a_budget_alarm_during_diagnostics_keeps_the_verdict(monkeypatch):
    dev = _load_dev_runner()

    def verdict_then_slow_diagnostics(row_in, root, *, formal=False, verdict_ready=None,
                                      with_profile=True, deadline=None):
        verdict_ready(_verdict(row_in))
        raise dev._Timeout()          # the alarm fires inside the profile

    row = _run_item_with(dev, verdict_then_slow_diagnostics, monkeypatch)
    assert row["error"] == ""
    assert row["metrics"]["label_actual"] == "PASS-A"
    assert row["harness"]["severity"] == "PASS_REFERENCE_MATCH"
    assert row["harness"]["post_verdict_diagnostics"] == "TIMEOUT_600s"
    assert row["harness"]["profile"]["available"] is False
    assert row["harness"]["phase_seconds"]["numeric"] == 0.1
    assert row["harness"]["raw_output_chars"] == 3


def test_a_budget_alarm_before_the_verdict_is_still_a_timeout(monkeypatch):
    """Control: only the diagnostics are off the budget path."""
    dev = _load_dev_runner()

    def slow_verdict(row_in, root, *, formal=False, verdict_ready=None, with_profile=True,
                     deadline=None):
        raise dev._Timeout()          # the alarm fires inside the comparison

    row = _run_item_with(dev, slow_verdict, monkeypatch)
    assert row["error"] == "TIMEOUT_600s"
    assert row["harness"] is None
    assert row["metrics"]["label_actual"] == "FAIL:TIMEOUT_600s"


def test_a_completed_row_carries_the_observability_fields(monkeypatch):
    dev = _load_dev_runner()

    def complete(row_in, root, *, formal=False, verdict_ready=None, with_profile=True,
                 deadline=None):
        result = _verdict(row_in, normalise=0.01, profile=0.3)
        verdict_ready(result)
        result.profile = {"available": True, "passes": []}
        result.expression_size = {"ops": 1, "nodes": 3, "chars": 3}
        return result

    row = _run_item_with(dev, complete, monkeypatch)
    harness = row["harness"]
    assert row["error"] == ""
    assert harness["post_verdict_diagnostics"] is None
    assert harness["profile"] == {"available": True, "passes": []}
    assert harness["phase_seconds"]["profile"] == 0.3
    assert harness["expression_size"] == {"ops": 1, "nodes": 3, "chars": 3}
    assert harness["derivation_seconds"] == 0.0


@pytest.mark.parametrize("power", [1, 2, 3, 4])
def test_small_display_normalisation_is_byte_identical(power):
    x, y, z = sp.symbols("x y z")
    expr = (x + y) ** power / (sp.Function("density")(z) * (x - y)) + y
    cancelled = str(sp.cancel(sp.together(expr)))[:20000]
    assert runner._normalised_text(expr, str(expr)) == cancelled


@pytest.mark.parametrize("where", ["numerator", "denominator", "common_denominator"])
def test_display_expansion_is_skipped_with_reason(monkeypatch, where):
    xs = sp.symbols("x:14")
    product = sp.Mul(*(1 + x for x in xs))
    expr = {
        "numerator": product,
        "denominator": 1 / product,
        # No large product in the input: together must first expose it.
        "common_denominator": sum(1 / (1 + x) for x in xs),
    }[where]
    raw = str(expr)
    assert sp.count_ops(expr) < 120  # Below an op-count gate of 120.

    def forbidden(*args, **kwargs):
        pytest.fail("display expansion must call neither cancel nor simplify")

    monkeypatch.setattr(sp, "cancel", forbidden)
    monkeypatch.setattr(sp, "simplify", forbidden)
    if where == "numerator":
        monkeypatch.setattr(sp, "together", forbidden)
    text = runner._normalised_text(expr, raw)
    assert text == (
        "<display normalisation skipped: expansion estimate exceeds 4096 terms; "
        "raw output follows>\n" + raw)


def test_display_operation_limit_records_reason_and_caps_text(monkeypatch):
    expr = sp.Add(*(sp.Symbol(f"x{i}") for i in range(4002)))

    def forbidden(*args, **kwargs):
        pytest.fail("over-budget display must not normalise")

    monkeypatch.setattr(sp, "together", forbidden)
    monkeypatch.setattr(sp, "simplify", forbidden)
    text = runner._normalised_text(expr, "raw" * 10000)
    assert text.startswith("<display normalisation skipped: operation count exceeds 4000;")
    assert len(text) == 20000


def test_skipped_display_preserves_every_nondisplay_field_and_metric(row):
    from copy import deepcopy

    expr = sp.Mul(*(1 + x for x in sp.symbols("x:14")))
    result = _verdict(row)
    result.raw_output = str(expr)
    before = deepcopy(result.to_dict())
    runner._post_verdict_diagnostics(result, {}, SimpleNamespace(), expr, False)
    after = result.to_dict()
    assert "expansion estimate exceeds" in after["normalized_output"]
    assert after["phase_seconds"]["normalise"] >= 0
    for key in before:
        if key not in {"normalized_output", "phase_seconds"}:
            assert after[key] == before[key], key
    assert {k: v for k, v in after["phase_seconds"].items() if k != "normalise"} == {
        k: v for k, v in before["phase_seconds"].items() if k != "normalise"}
    dev = _load_dev_runner()
    item = SimpleNamespace(is_refusal=False, expected_label="PASS-A")
    assert dev.metrics(item, before, 3) == dev.metrics(item, after, 3)
    assert dev.reasons_of(before) == dev.reasons_of(after)


def test_display_keeps_small_simplify_fallback(monkeypatch):
    x = sp.Symbol("x")

    def failed_cancel(*args, **kwargs):
        raise ValueError("cannot cancel")

    monkeypatch.setattr(sp, "cancel", failed_cancel)
    monkeypatch.setattr(sp, "simplify", lambda expr: sp.Integer(7))
    assert runner._normalised_text(x, "raw") == "7"


def test_display_does_not_swallow_budget_interrupt(monkeypatch):
    class Deadline(BaseException):
        pass

    def interrupted(*args, **kwargs):
        raise Deadline

    monkeypatch.setattr(sp, "together", interrupted)
    with pytest.raises(Deadline):
        runner._normalised_text(sp.Symbol("x"), "raw")
