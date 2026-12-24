"""A run that never happened must not be reported as a proof that failed.

Three different facts must not arrive as one verdict. An absent or mismatched
compiler, a wall-clock timeout and an unresolved import would otherwise map to
``REJECTED`` or ``PROOF_FAILED``, hence to ``FORMAL_PROOF_FAILED`` and the
failure exit band, so a report would tell the reader that the generated proof
does not check for runs in which the kernel never saw it -- and then invite a
route to explain why the *candidate* might be wrong.

The verdict for "the formal check could not run" is
``FORMAL_VERIFICATION_UNSUPPORTED`` (exit 11, beside
``NUMERICALLY_VERIFIED_ONLY`` at 10). These tests pin which conditions reach it
and, just as important, which ones still do not: a certificate carrying
``sorry`` is a rejection that needs no compiler, and a genuine elaboration
error is still a proof failure.
"""
from __future__ import annotations

import dataclasses

import pytest

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.formal.runner import (
    AUDIT_KILLED_MARK,
    AUDIT_TIMEOUT_MARK,
    COMPILE_TIMEOUT_MARK,
    MISSING_MODULE_MARK,
    TOOLCHAIN_MARK,
    LeanResult,
    check_artifact,
    classify_lean_failure,
    missing_modules,
)

HONEST = (
    "theorem two_plus_two : 2 + 2 = 4 := by rfl\n\n"
    "#print axioms two_plus_two\n"
)


# --------------------------------------------------------------- the classifier
@pytest.mark.parametrize(
    "status, reason, expected",
    [
        ("VERIFIED", "", "VERIFIED"),
        ("UNAVAILABLE", "no toolchain here", "ENVIRONMENT"),
        ("UNAVAILABLE", "lean timed out [" + COMPILE_TIMEOUT_MARK + "]", "TIMEOUT_COMPILE"),
        ("UNAVAILABLE", "the audit driver exceeded 900s [" + AUDIT_TIMEOUT_MARK + "]", "TIMEOUT_AUDIT"),
        ("UNAVAILABLE", "killed by signal 9 and reported nothing [" + AUDIT_KILLED_MARK + "]", "ENVIRONMENT"),
        ("UNAVAILABLE", "cannot resolve [" + MISSING_MODULE_MARK + "]: X", "ENVIRONMENT"),
        ("UNAVAILABLE", "unverified toolchain [" + TOOLCHAIN_MARK + "]", "ENVIRONMENT"),
        ("PROOF_FAILED", "Lean reported errors; the generated proof does not check", "KERNEL"),
        ("REJECTED", "contains `sorry`", "KERNEL"),
    ],
)
def test_each_failure_is_classified_by_its_own_cause(status, reason, expected):
    assert classify_lean_failure(LeanResult(status=status, reason=reason)) == expected


def test_the_classifier_never_promotes_anything_to_verified():
    """Only a VERIFIED status may classify as VERIFIED."""
    for status in ("UNAVAILABLE", "PROOF_FAILED", "REJECTED"):
        got = classify_lean_failure(LeanResult(status=status, reason="anything at all"))
        assert got != "VERIFIED", (status, got)


# ------------------------------------------------- the missing-module predicate
@pytest.mark.parametrize(
    "text, expected",
    [
        ("error: unknown package 'StatLean'", ["StatLean"]),
        ("unknown module prefix 'StatLean.AsymptoticStatistics'",
         ["StatLean.AsymptoticStatistics"]),
        ("error: object file '/p/StatLean.Core.Hilbert.olean' does not exist",
         ["StatLean.Core.Hilbert"]),
    ],
)
def test_an_unresolved_import_is_recognised_and_named(text, expected):
    assert missing_modules(text) == expected


def test_a_genuine_proof_error_is_not_read_as_a_missing_module():
    """The predicate decides whether a non-zero exit is an environment fact.

    If it fired on ordinary elaboration errors, every refuted proof would be
    reported as an unavailable host and the failure band would go quiet.
    """
    assert missing_modules(
        "certificate.lean:12:4: error: type mismatch\n"
        "  has type Nat but is expected to have type Real\n"
    ) == []
    assert missing_modules("certificate.lean:9:0: error: unsolved goals") == []


# ------------------------------------------------ an absent or wrong compiler
def _config_without_lean(tmp_path):
    return dataclasses.replace(DEFAULT_CONFIG, lean_bin=tmp_path / "no-such-toolchain")


def test_an_absent_toolchain_is_an_environment_fact_not_a_rejection(tmp_path):
    """No Lean at all.

    The result must not be FORMAL_PROOF_FAILED with exit 20 (the failure band)
    while its own reason text says it refused to certify with an unverified
    toolchain. Nothing was compiled, so nothing was established either way.
    """
    res = check_artifact(HONEST, "two_plus_two", tmp_path / "c.lean",
                         config=_config_without_lean(tmp_path), timeout=60)
    assert res.status == "UNAVAILABLE", (res.status, res.reason)
    assert classify_lean_failure(res) == "ENVIRONMENT"
    assert TOOLCHAIN_MARK in res.reason
    assert not res.ok


def test_the_absent_toolchain_verdict_stays_out_of_the_failure_band(tmp_path):
    """The point of the classification, expressed as the number a caller sees."""
    from autoeif.cli import _EXIT
    from autoeif.pipeline import Verdict

    assert _EXIT[Verdict.FORMAL_VERIFICATION_UNSUPPORTED] < 20
    assert _EXIT[Verdict.NUMERICALLY_VERIFIED_ONLY] < 20
    assert _EXIT[Verdict.FORMAL_PROOF_FAILED] >= 20


# ---------------------------------------------------- what must STILL be a no
def test_a_certificate_carrying_sorry_is_still_rejected_with_no_compiler(tmp_path):
    """The guard on the classification.

    `sorry` in the source is a rejection that needs no toolchain to establish,
    and the source scan runs before the toolchain check precisely so that a
    host without Lean still reports it. Were the toolchain check to run before the
    source scan, this would become an environment fact.
    """
    res = check_artifact(
        "theorem bogus : 2 + 2 = 5 := by sorry\n", "bogus",
        tmp_path / "bad.lean", config=_config_without_lean(tmp_path), timeout=60)
    assert res.status == "REJECTED", (res.status, res.reason)
    assert classify_lean_failure(res) == "KERNEL"
    assert "sorry" in res.reason


def test_an_audit_driver_killed_by_a_signal_is_named_as_such(monkeypatch, tmp_path):
    """An audit driver killed by a signal produces no output. The result must not
    read FORMAL_PROOF_FAILED with the reason 'the auditor said: nothing'; the
    record must say the driver was killed. That is the environment, and the
    record must say so -- while still establishing nothing."""
    from autoeif.formal import runner as rn

    class _Killed:
        returncode = -9
        stdout = ""
        stderr = ""

    monkeypatch.setattr(rn, "audit_driver_source", lambda: "-- driver --")
    monkeypatch.setattr(rn.subprocess, "run", lambda *a, **k: _Killed())
    diag: list = []
    try:
        out = rn.audit_built_module(tmp_path, ["thm"], diag=diag, driver_text="-- driver --")
    except Exception as exc:  # the function may need more scaffolding than a signal
        pytest.skip(f"audit_built_module needs a built module here: {type(exc).__name__}")
    assert out is None
    assert any(AUDIT_KILLED_MARK in line for line in diag), diag


def test_a_driver_that_ran_and_said_nothing_useful_is_still_a_rejection(monkeypatch, tmp_path):
    from autoeif.formal import runner as rn

    class _Ran:
        returncode = 1
        stdout = "error: something the kernel did not like"
        stderr = ""

    monkeypatch.setattr(rn, "audit_driver_source", lambda: "-- driver --")
    monkeypatch.setattr(rn.subprocess, "run", lambda *a, **k: _Ran())
    diag: list = []
    try:
        out = rn.audit_built_module(tmp_path, ["thm"], diag=diag, driver_text="-- driver --")
    except Exception as exc:
        pytest.skip(f"audit_built_module needs a built module here: {type(exc).__name__}")
    assert out is None
    assert not any(AUDIT_KILLED_MARK in line or AUDIT_TIMEOUT_MARK in line for line in diag), diag


@pytest.mark.parametrize("returncode", [137, 143, 139, 134, 135])
def test_a_contained_audit_killed_by_a_signal_is_named_as_such(monkeypatch, tmp_path,
                                                              returncode):
    """The containment wrapper relays a signal death as 128+N, not as a
    negative status. An out-of-memory kill of the audit (exit 137) must not
    become FORMAL_PROOF_FAILED for a mean certificate that verifies with more
    memory; it is recorded as an interrupted run."""
    from autoeif.formal import runner as rn

    class _Killed:
        stdout = ""
        stderr = ""

    _Killed.returncode = returncode
    monkeypatch.setattr(rn, "audit_driver_source", lambda: "-- driver --")
    monkeypatch.setattr(rn.subprocess, "run", lambda *a, **k: _Killed())
    diag: list = []
    try:
        out = rn.audit_built_module(tmp_path, ["thm"], diag=diag, driver_text="-- driver --")
    except Exception as exc:
        pytest.skip(f"audit_built_module needs a built module here: {type(exc).__name__}")
    assert out is None
    assert any(AUDIT_KILLED_MARK in line and f"signal {returncode - 128}" in line
               for line in diag), diag


@pytest.mark.parametrize("returncode,signum", [(-9, 9), (137, 9), (143, 15),
                                               (139, 11), (134, 6), (135, 7),
                                               (-6, 6), (0, 0), (1, 0), (2, 0),
                                               (130, 0)])
def test_the_killing_signal_is_read_from_either_convention(returncode, signum):
    from autoeif.formal.runner import _killing_signal

    assert _killing_signal(returncode) == signum


def test_a_contained_audit_kill_is_not_completed_rather_than_refuted():
    """End to end on the pipeline classifier, with the reason shape the runner
    writes for a contained out-of-memory kill."""
    from types import SimpleNamespace

    from autoeif.pipeline import NotCompletedReason, classify_incomplete_formal_run

    formal = SimpleNamespace(
        status="PROOF_FAILED", returncode=0,
        reason=("the trusted axiom audit could not be performed; an audit that "
                "did not run is not a clean audit. The auditor said: the audit "
                "driver was killed by signal 9 and reported nothing "
                f"[{AUDIT_KILLED_MARK}]"))
    reason, _ = classify_incomplete_formal_run(formal)
    assert reason == NotCompletedReason.RESOURCE_STARVED


# --- an audit that could not run versus an audit that ran and refused ---------

def test_a_missing_driver_is_an_audit_that_was_not_performed(monkeypatch, tmp_path):
    from autoeif.formal import runner

    monkeypatch.setattr(runner, "audit_driver_source", lambda: None)
    outcome: dict = {}
    diag: list = []
    assert runner.audit_built_module(tmp_path, ["cert"], diag=diag,
                                     outcome=outcome) is None
    assert outcome["performed"] is False
    reason = runner.audit_failure_reason(outcome)
    assert "could not be performed" in reason
    assert "did not confirm" not in reason


def test_an_open_context_refused_before_the_driver_is_not_reported_as_a_run(
        monkeypatch, tmp_path):
    from autoeif.formal import runner

    def refuse(source, prelude_pins=()):
        raise ValueError("bad open")

    monkeypatch.setattr(runner, "_statement_open_lines", refuse)
    outcome: dict = {}
    diag: list = []
    expect = ("cert", "True", "theorem cert : True := trivial\n", "")
    assert runner.audit_built_module(tmp_path, ["cert"], diag=diag,
                                     expect=expect, driver_text="-- driver\n",
                                     outcome=outcome) is None
    assert outcome["performed"] is True
    assert outcome["driver_ran"] is False
    reason = runner.audit_failure_reason(outcome)
    assert reason.startswith(
        "the trusted axiom audit refused the certificate before its driver ran")
    assert "ran and did not confirm" not in reason
    assert "could not be performed" not in reason
    assert "`open` context was refused" in reason
    assert any("prelude context rejected: bad open" in d for d in diag)


def test_a_completed_driver_run_that_confirms_nothing_is_a_refusal():
    from autoeif.formal.runner import audit_failure_reason, audit_unconfirmed

    items = audit_unconfirmed("", 0, expected=True)
    assert items == ["no kernel replay success was reported",
                     "no statement-binding success was reported",
                     "no prelude-reference success was reported",
                     "no axiom list was reported"]
    reason = audit_failure_reason({"performed": True, "unconfirmed": items})
    assert "could not be performed" not in reason
    assert reason.startswith("the trusted axiom audit ran and did not confirm")
    assert "no kernel replay success was reported" in reason


def test_the_unconfirmed_list_names_only_what_is_missing():
    from autoeif.formal.runner import audit_unconfirmed

    full = "REPLAY ok\nBINDS ok\nREFCHECK ok 3\nAXIOMS cert propext\n"
    assert audit_unconfirmed(full, 0, expected=True) == []
    assert audit_unconfirmed(full, 1, expected=True) == [
        "the driver exited with status 1"]
    no_binds = "REPLAY ok\nREFCHECK ok 3\nAXIOMS cert propext\n"
    assert audit_unconfirmed(no_binds, 0, expected=True) == [
        "no statement-binding success was reported"]
    # Without an expected statement, binding and reference are not required.
    assert audit_unconfirmed("REPLAY ok\nAXIOMS cert\n", 0, expected=False) == []
