"""A Lean run that ran out of clock is not a Lean run that said no.

Both wall clocks in `autoeif.formal.runner` — the compile in `check_artifact`
and the kernel replay in `audit_built_module` — must not be reported in language
that reads as a mathematical verdict: "the generated proof does not check", or
the audit's empty "the auditor said: nothing". That is wrong in a measurable
way. On a shared host at load average 130-180 a certificate that verifies
in 156 s on an idle machine needs 931 s, against two 900 s budgets, so
the timeout fires on a CORRECT proof and the report blames the theorem.

These tests pin the distinction and nothing else. The classification changes no verdict: a run that did
not finish is not VERIFIED, and `classify_lean_failure` never returns
anything a caller could read as a pass.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from autoeif.formal import runner
from autoeif.formal.runner import (
    AUDIT_TIMEOUT_DIAG,
    AUDIT_TIMEOUT_MARK,
    COMPILE_TIMEOUT_MARK,
    COMPILE_TIMEOUT_REASON,
    LeanResult,
    classify_lean_failure,
)


def test_the_two_markers_are_distinct():
    assert COMPILE_TIMEOUT_MARK != AUDIT_TIMEOUT_MARK
    assert COMPILE_TIMEOUT_MARK in COMPILE_TIMEOUT_REASON
    assert AUDIT_TIMEOUT_MARK in AUDIT_TIMEOUT_DIAG


@pytest.mark.parametrize("status", ["UNAVAILABLE", "PROOF_FAILED"])
def test_compile_timeout_is_classified_as_a_timeout(status):
    r = LeanResult(status=status,
                   reason=COMPILE_TIMEOUT_REASON.format(timeout=900))
    assert classify_lean_failure(r) == "TIMEOUT_COMPILE"
    assert not r.ok


@pytest.mark.parametrize("status", ["UNAVAILABLE", "REJECTED"])
def test_audit_timeout_is_classified_as_a_timeout(status):
    r = LeanResult(
        status=status,
        reason="the trusted axiom audit could not be performed; …: "
               + AUDIT_TIMEOUT_DIAG.format(timeout=900))
    assert classify_lean_failure(r) == "TIMEOUT_AUDIT"
    assert not r.ok


def test_a_real_rejection_is_not_reclassified():
    r = LeanResult(status="PROOF_FAILED",
                   reason="Lean reported errors; the generated proof does not check")
    assert classify_lean_failure(r) == "KERNEL"


def test_a_missing_toolchain_is_an_environment_problem():
    r = LeanResult(status="UNAVAILABLE", reason="Lean toolchain not found")
    assert classify_lean_failure(r) == "ENVIRONMENT"


def test_a_pass_stays_a_pass_and_nothing_else_can_become_one():
    assert classify_lean_failure(LeanResult(status="VERIFIED")) == "VERIFIED"
    for status in ("PROOF_FAILED", "REJECTED", "UNAVAILABLE"):
        r = LeanResult(status=status, reason=COMPILE_TIMEOUT_MARK)
        assert classify_lean_failure(r) != "VERIFIED"
        assert not r.ok


def test_the_compile_timeout_says_what_it_means():
    text = COMPILE_TIMEOUT_REASON.format(timeout=900)
    assert "900" in text
    low = text.lower()
    assert "not about the proof" in low or "not a rejection" in low


def test_audit_timeout_is_reported_rather_than_swallowed(monkeypatch, tmp_path):
    """`audit_built_module` must not `return None` on a timeout with nothing
    appended to `diag`: the caller would then print
    `the auditor said: nothing` — indistinguishable from a missing
    driver, a crashed kernel and a rejected proof."""
    monkeypatch.setattr(runner, "_materialise_driver",
                        lambda stage, text=None: Path(stage) / "AuditDriver.lean")

    def boom(*a, **k):
        raise subprocess.TimeoutExpired(cmd="lean", timeout=900)

    monkeypatch.setattr(runner.subprocess, "run", boom)
    diag: list = []
    out = runner.audit_built_module(tmp_path, ["Thm"], timeout=900, diag=diag)
    assert out is None, "a timed-out audit must not return a result"
    assert diag, "the timeout was swallowed"
    assert AUDIT_TIMEOUT_MARK in " ".join(diag)
    assert "900" in " ".join(diag)


def test_the_markers_live_on_the_runner():
    """Deliberately NOT re-exported from `autoeif.formal`.

    They are not part of the `autoeif.formal` public `__all__`. A caller reaches
    them at `autoeif.formal.runner`, which is where `check_artifact` already
    lives, so nothing is hidden by that.
    """
    from autoeif.formal import runner as r
    assert r.COMPILE_TIMEOUT_MARK == COMPILE_TIMEOUT_MARK
    assert r.AUDIT_TIMEOUT_MARK == AUDIT_TIMEOUT_MARK
    assert r.classify_lean_failure is classify_lean_failure


# --- the budget is configurable, and the timeout message says how -------------

def test_the_default_budget_is_read_from_the_environment(monkeypatch):
    from autoeif.formal.config import LEAN_TIMEOUT_ENV, LEAN_TIMEOUT_SECONDS, LeanConfig

    monkeypatch.delenv(LEAN_TIMEOUT_ENV, raising=False)
    assert LeanConfig().timeout_s == LEAN_TIMEOUT_SECONDS == 900
    monkeypatch.setenv(LEAN_TIMEOUT_ENV, "2400")
    assert LeanConfig().timeout_s == 2400
    for bad in ("", "0", "-5", "1h", "12.5"):
        monkeypatch.setenv(LEAN_TIMEOUT_ENV, bad)
        assert LeanConfig().timeout_s == LEAN_TIMEOUT_SECONDS


@pytest.mark.parametrize("bad", [0, -1, 1.5, "900"])
def test_an_explicit_budget_must_be_a_positive_integer(bad):
    from autoeif.formal.config import LeanConfig

    with pytest.raises(ValueError):
        LeanConfig(timeout_s=bad)


def test_the_compile_timeout_message_names_the_setting():
    from autoeif.formal.config import LEAN_TIMEOUT_ENV

    assert LEAN_TIMEOUT_ENV in COMPILE_TIMEOUT_REASON
    assert "--timeout" in COMPILE_TIMEOUT_REASON


def test_check_artifact_uses_the_configured_budget_unless_given_one(monkeypatch, tmp_path):
    from autoeif.formal.config import LeanConfig

    seen = []

    def fake(source, theorem, out_path, **kw):
        seen.append(kw["timeout"])
        return LeanResult(status="UNAVAILABLE", theorem=theorem)

    monkeypatch.setattr(runner, "_check_artifact", fake)
    cfg = LeanConfig(timeout_s=1234)
    runner.check_artifact("", "t", tmp_path / "a.lean", config=cfg)
    runner.check_artifact("", "t", tmp_path / "b.lean", config=cfg, timeout=77)
    assert seen == [1234, 77]
