"""A corpus run that failed must not report success.

A corpus with three non-passing rows must make
``run_literature_eif_benchmarks.py`` exit non-zero; the 40-row fixture below has
three such rows: a ``CRITICAL_FALSE_ACCEPT`` (B04), a ``REFERENCE_MISMATCH``
whose numerical check ``FAIL``ed (F02) and a ``HARNESS_ERROR`` (F03). Per-case
outcomes and missing rows must reach the exit status, so that any gate consuming
that exit code sees the corpus as it is.

These tests pin both halves of the contract, because baseline measurement and
scientific acceptance are separate modes:

* **infrastructure trouble is always fatal** — a missing row, an unexpected
  row, an unreadable shard or a harness error means the measurement itself is
  untrustworthy, so it fails in either mode;
* **a scientific failure is fatal only under** ``--gate`` — a baseline run is
  supposed to record the current failures and still produce 40 rows.

The controls below are deliberately adversarial: each constructs a corpus that
*must* be detected. A test that only showed a clean corpus passing would not
distinguish a correct exit status from an unconditional zero.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import run_literature_eif_benchmarks as runner  # noqa: E402

PASS = {"severity": "PASS_REFERENCE_MATCH"}
FALSE_ACCEPT = {"severity": "CRITICAL_FALSE_ACCEPT"}
MISMATCH = {"severity": "REFERENCE_MISMATCH"}
HARNESS = {"severity": "HARNESS_ERROR"}
REFUSAL = {"severity": "PASS_CORRECT_REFUSAL"}


def outcome(expected, results, stamp="r1"):
    """Build an outcome from case -> shard.

    Rows are given a run id by default, because an attributable row is what a
    valid corpus contains; the attribution rules have their own tests below and
    opt out with ``stamp=None``. Without this default the attribution rule
    would shadow every severity assertion, since an unattributable corpus is
    refused under ``--gate`` before its severities are even consulted.
    """
    rows = {}
    for case, row in results.items():
        rows[case] = dict(row, run_id=stamp) if stamp else dict(row)
    return runner.CorpusOutcome(list(expected), rows)


# --------------------------------------------------------------- clean corpus

def test_a_fully_passing_corpus_exits_zero_in_both_modes():
    o = outcome(["A", "B"], {"A": PASS, "B": REFUSAL})
    assert o.infrastructure_ok
    assert o.exit_code(gate=False) == runner.EXIT_OK
    assert o.exit_code(gate=True) == runner.EXIT_OK


# ------------------------------------------------- scientific failure control

@pytest.mark.parametrize("bad", [FALSE_ACCEPT, MISMATCH],
                         ids=["critical_false_accept", "reference_mismatch"])
def test_a_scientific_failure_gates_but_does_not_break_a_baseline_run(bad):
    """A corpus with a scientific failure is not an unconditional exit 0 under ``--gate``."""
    o = outcome(["A", "B"], {"A": PASS, "B": bad})
    assert o.not_pass == ["B"]
    # Baseline mode records it and still succeeds: measuring today's failures
    # is the whole point of a baseline.
    assert o.exit_code(gate=False) == runner.EXIT_OK
    # Acceptance mode refuses.
    assert o.exit_code(gate=True) == runner.EXIT_SCIENTIFIC


def test_the_measured_baseline_shape_is_not_acceptable_under_gate():
    """The 40-row corpus fixture with three rows that are not passes."""
    results = {f"C{i:02d}": PASS for i in range(37)}
    results["B04_average_density_value"] = FALSE_ACCEPT
    results["F02_finite_h2_mdp"] = MISMATCH
    results["F03_finite_h3_mdp"] = HARNESS
    o = outcome(list(results), results)
    assert len(o.measured) == 40
    # F03 is a harness error, so this corpus is infrastructure-broken too.
    assert o.exit_code(gate=False) == runner.EXIT_INFRASTRUCTURE
    assert o.exit_code(gate=True) == runner.EXIT_INFRASTRUCTURE


# ---------------------------------------------- infrastructure controls

def test_a_missing_row_is_fatal_in_both_modes():
    o = outcome(["A", "B", "C"], {"A": PASS, "C": PASS})
    assert o.missing == ["B"]
    assert not o.infrastructure_ok
    assert o.exit_code(gate=False) == runner.EXIT_INFRASTRUCTURE
    assert o.exit_code(gate=True) == runner.EXIT_INFRASTRUCTURE


def test_an_unexpected_row_is_fatal_because_the_corpus_is_frozen():
    """A row nobody expected means the manifest and the shards disagree."""
    o = outcome(["A"], {"A": PASS, "Z_not_in_manifest": PASS})
    assert o.unexpected == ["Z_not_in_manifest"]
    assert o.exit_code(gate=False) == runner.EXIT_INFRASTRUCTURE


def test_a_harness_error_is_infrastructure_not_a_scientific_verdict():
    """A crash or timeout says nothing about the mathematics, and must not be
    reported as if it did -- but it still invalidates the measurement."""
    o = outcome(["A", "B"], {"A": PASS, "B": HARNESS})
    assert o.harness_errors == ["B"]
    assert o.not_pass == []          # not counted as a scientific failure
    assert o.exit_code(gate=False) == runner.EXIT_INFRASTRUCTURE


def test_an_all_passing_corpus_with_one_missing_row_still_fails():
    """Counting only the rows that exist is how a short corpus looks green."""
    o = outcome(["A", "B"], {"A": PASS})
    assert o.exit_code(gate=True) == runner.EXIT_INFRASTRUCTURE


# ------------------------------------------------------ unreadable shard

def test_an_unreadable_shard_becomes_a_harness_error_not_a_dropped_row(tmp_path,
                                                                      monkeypatch):
    """Silently skipping a corrupt shard would shorten the corpus invisibly."""
    shard_dir = tmp_path / "_shards"
    shard_dir.mkdir()
    (shard_dir / "A.json").write_text('{"severity": "PASS_REFERENCE_MATCH"}')
    (shard_dir / "B.json").write_text("{not json at all")

    class _Row:
        def __init__(self, bid):
            self.benchmark_id = bid

    class _Man:
        rows = [_Row("A"), _Row("B")]

    monkeypatch.setattr(runner, "SHARD_DIR", shard_dir)
    monkeypatch.setattr(runner, "load_manifest", lambda: _Man())

    o = runner.corpus_outcome()
    assert o.missing == []                 # the row is present, not dropped
    assert o.harness_errors == ["B"]       # and it is an error
    assert o.exit_code(gate=False) == runner.EXIT_INFRASTRUCTURE


# ------------------------------------------------------------- reporting

def test_the_report_names_what_went_wrong():
    o = outcome(["A", "B", "C"], {"A": PASS, "B": FALSE_ACCEPT})
    text = o.report(gate=True)
    assert "MISSING rows" in text and "C" in text
    assert "scientific failures" in text and "B" in text


def test_baseline_mode_says_it_is_not_gating_rather_than_implying_success():
    """Exit 0 with failures present must explain itself, or a reader will take
    it for a clean corpus."""
    o = outcome(["A"], {"A": MISMATCH})
    text = o.report(gate=False)
    assert "baseline mode" in text
    assert "--gate" in text


# ------------------------------------------------------- run attribution
# Rows accumulated over several runs look exactly like rows from one
# measurement once merged, and the commit check does not separate them because
# re-measuring one case at the same commit is a legitimate repair.

def test_rows_from_one_run_are_recognised_as_one_measurement():
    o = outcome(["A", "B"], {"A": PASS, "B": PASS})
    assert o.single_run
    assert o.exit_code(gate=True) == runner.EXIT_OK
    assert "measured by one run" in o.report(gate=True)


def test_rows_from_several_runs_are_reported_rather_than_hidden():
    """Mixing runs is NOT banned: re-measuring a failed case and merging is
    ordinary practice. It must simply be visible."""
    o = runner.CorpusOutcome(
        ["A", "B"],
        {"A": dict(PASS, run_id="r1"), "B": dict(PASS, run_id="r2")})
    assert not o.single_run
    assert set(o.runs) == {"r1", "r2"}
    text = o.report(gate=True)
    assert "2 run(s)" in text
    # Visible, but still acceptable: the rows are attributable.
    assert o.exit_code(gate=True) == runner.EXIT_OK


def test_an_unattributable_row_is_refused_under_gate():
    """A row with no run identity cannot be accepted: nothing records when or
    by what it was produced."""
    o = runner.CorpusOutcome(
        ["A", "B"], {"A": dict(PASS, run_id="r1"), "B": dict(PASS)})
    assert o.unstamped == ["B"]
    # A baseline run still records it rather than failing.
    assert o.exit_code(gate=False) == runner.EXIT_OK
    assert o.exit_code(gate=True) == runner.EXIT_INFRASTRUCTURE
    assert "not attributable" in o.report(gate=True)


def test_a_broken_measurement_outranks_a_scientific_verdict():
    """With both an unattributable row and a scientific failure present, the
    status must report the infrastructure problem: a corpus you cannot trust
    does not get to deliver a mathematical verdict."""
    o = runner.CorpusOutcome(
        ["A", "B"], {"A": dict(MISMATCH, run_id="r1"), "B": dict(PASS)})
    assert o.not_pass == ["A"]
    assert o.unstamped == ["B"]
    assert o.exit_code(gate=True) == runner.EXIT_INFRASTRUCTURE


# -------------------------------------------------- single-case exit status

def test_only_mode_exit_code_follows_the_case_outcome():
    """`--only` must not return 0 unconditionally: a case that crashes or comes
    back CRITICAL_FALSE_ACCEPT must not report success to its caller."""
    assert runner.single_case_exit_code("PASS_REFERENCE_MATCH", gate=False) == 0
    assert runner.single_case_exit_code("PASS_CORRECT_REFUSAL", gate=True) == 0


def test_a_single_harness_error_is_always_fatal():
    assert runner.single_case_exit_code("HARNESS_ERROR", gate=False) == \
        runner.EXIT_INFRASTRUCTURE
    assert runner.single_case_exit_code("HARNESS_ERROR", gate=True) == \
        runner.EXIT_INFRASTRUCTURE


@pytest.mark.parametrize("sev", ["CRITICAL_FALSE_ACCEPT", "REFERENCE_MISMATCH",
                                 "REPRESENTATION_FAILURE"])
def test_a_single_scientific_failure_gates_but_does_not_break_a_baseline(sev):
    assert runner.single_case_exit_code(sev, gate=False) == runner.EXIT_OK
    assert runner.single_case_exit_code(sev, gate=True) == runner.EXIT_SCIENTIFIC
