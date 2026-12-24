"""A Lean run that ran out of clock is not a Lean run that said no.

`tests/test_lean_timeout_classification.py` pins the RUNNER half of this: the
markers exist, the audit does not swallow its timeout, and
`classify_lean_failure` separates TIMEOUT_COMPILE / TIMEOUT_AUDIT from KERNEL.
This file pins the PIPELINE and REPORT half — that the distinction survives
adjudication and reaches the page.

A compile or audit budget that runs out produces a `PROOF_FAILED`/`REJECTED`
LeanResult. Adjudication must not map that to `FORMAL_PROOF_FAILED`: under
contention it would read as "the mathematics is wrong". It maps to
`FORMAL_VERIFICATION_NOT_COMPLETED`.

Every assertion below also checks that this state is NOT `FORMALLY_VERIFIED`,
carries no pass, and cannot be reached by a genuine rejection.
"""
from __future__ import annotations

import pytest

from autoeif import cli, report
from autoeif.formal.runner import (
    AUDIT_KILLED_MARK,
    AUDIT_TIMEOUT_DIAG,
    COMPILE_TIMEOUT_REASON,
    LeanResult,
    classify_lean_failure,
)
from autoeif.numeric import NumericalResult
from autoeif.pipeline import (
    NotCompletedReason,
    PipelineResult,
    Verdict,
    _adjudicate,
    classify_incomplete_formal_run,
)
from autoeif.spec import ProblemSpec

MEAN_SPEC = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}


def _passing_numerics() -> NumericalResult:
    """The numerical layer having passed — so the only open question is Lean."""
    return NumericalResult(status="PASS", paths=("point_mass",),
                           laws=("two_point",), n_directions=4)


def _result(formal: LeanResult, *, numerical=None) -> PipelineResult:
    spec = ProblemSpec.from_dict(MEAN_SPEC)
    spec.validate()
    out = PipelineResult(spec=spec, verdict="", formal=formal, route="demo_route")
    # A run the pipeline stamped: its retained-derivative binding is recorded.
    # (A kernel pass with no recorded binding is never FORMALLY_VERIFIED; that
    # rule is pinned in tests/test_retained_template_bridge.py.)
    from autoeif.formal.scope import ProofScope

    out.proof_scope = ProofScope(retained_derivative_binding="BOUND")
    out.numerical = _passing_numerics() if numerical is None else numerical
    out.candidate_latex = r"Y - \psi"
    out.candidate_ir = "(sub Y psi)"
    out.candidate_sha = "0" * 64
    return out


def _compile_timeout() -> LeanResult:
    return LeanResult(status="UNAVAILABLE", theorem="cert",
                      reason=COMPILE_TIMEOUT_REASON.format(timeout=900))


def _audit_timeout() -> LeanResult:
    return LeanResult(
        status="UNAVAILABLE", theorem="cert", returncode=0,
        reason="the trusted axiom audit could not be performed; an audit that "
               "did not run is not a clean audit. The auditor said: "
               + AUDIT_TIMEOUT_DIAG.format(timeout=900))


def _audit_killed() -> LeanResult:
    # The compile finished successfully; the separate audit was killed.
    return LeanResult(
        status="UNAVAILABLE", theorem="cert", returncode=0,
        reason="the trusted axiom audit did not run to completion. The auditor "
               "said: the audit driver was killed by signal 15 and reported "
               f"nothing [{AUDIT_KILLED_MARK}]")


def _missing_toolchain() -> LeanResult:
    return LeanResult(status="UNAVAILABLE", reason="Lean toolchain not found")


def _signal_kill() -> LeanResult:
    return LeanResult(
        status="PROOF_FAILED", theorem="cert", returncode=-9,
        reason="Lean reported errors; the generated proof does not check")


def _genuine_rejection() -> LeanResult:
    return LeanResult(status="PROOF_FAILED", theorem="cert", returncode=1,
                      reason="theorem depends on sorryAx — it is not proved")


def _genuine_audit_rejection() -> LeanResult:
    return LeanResult(
        status="REJECTED", theorem="cert", returncode=0,
        reason="the trusted audit returned no result for ['cert']; an audit "
               "that cannot find its subject has not audited it")


# ---------------------------------------------------------------------------
# (a) a timed-out run adjudicates to the not-completed state
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("make,expected", [
    (_compile_timeout, NotCompletedReason.COMPILE_TIMEOUT),
    (_audit_timeout, NotCompletedReason.AUDIT_TIMEOUT),
    (_audit_killed, NotCompletedReason.RESOURCE_STARVED),
    (_signal_kill, NotCompletedReason.RESOURCE_STARVED),
])
def test_an_unfinished_run_is_not_a_rejection(make, expected):
    out = _result(make())
    out.verdict = _adjudicate(out)
    assert out.verdict == Verdict.FORMAL_VERIFICATION_NOT_COMPLETED
    assert out.verdict != Verdict.FORMAL_PROOF_FAILED
    assert out.formal_not_completed_reason == expected
    assert expected in NotCompletedReason.ALL


@pytest.mark.parametrize("status", ["PROOF_FAILED", "REJECTED"])
@pytest.mark.parametrize("make,expected", [
    (_compile_timeout, NotCompletedReason.COMPILE_TIMEOUT),
    (_audit_timeout, NotCompletedReason.AUDIT_TIMEOUT),
    (_audit_killed, NotCompletedReason.RESOURCE_STARVED),
])
def test_interruption_statuses_keep_the_same_meaning_under_either_failed_status(status, make, expected):
    formal = make()
    formal.status = status
    assert classify_incomplete_formal_run(formal)[0] == expected
    assert _adjudicate(_result(formal)) == Verdict.FORMAL_VERIFICATION_NOT_COMPLETED


@pytest.mark.parametrize("returncode", [-9, -11, -15, 137, 139, 143])
def test_a_signal_exit_does_not_claim_an_oom_cause(returncode):
    formal = _signal_kill()
    formal.returncode = returncode
    reason, detail = classify_incomplete_formal_run(formal)
    assert reason == NotCompletedReason.RESOURCE_STARVED
    assert str(returncode) in detail
    assert "does not establish the cause" in detail
    assert "OOM killer" not in detail


@pytest.mark.parametrize("reason", ["Lean toolchain not found", ""])
def test_an_unavailable_dependency_is_not_an_interrupted_run(reason):
    formal = LeanResult(status="UNAVAILABLE", reason=reason)
    assert classify_incomplete_formal_run(formal) == ("", "")
    out = _result(formal)
    assert _adjudicate(out) == Verdict.NUMERICALLY_VERIFIED_ONLY
    assert out.formal_not_completed_reason == ""
    assert not formal.ok


def test_missing_toolchain_without_numerical_evidence_is_not_a_pass():
    out = _result(_missing_toolchain(),
                  numerical=NumericalResult(status="ERROR", reason="no evaluator"))
    assert _adjudicate(out) == Verdict.FORMAL_VERIFICATION_UNSUPPORTED
    assert out.formal_not_completed_reason == ""


@pytest.mark.parametrize("make", [_compile_timeout, _audit_timeout, _audit_killed])
def test_verified_results_are_not_reclassified_by_diagnostic_text(make):
    formal = make()
    formal.status = "VERIFIED"
    assert classify_incomplete_formal_run(formal) == ("", "")
    assert _adjudicate(_result(formal)) == Verdict.FORMALLY_VERIFIED


@pytest.mark.parametrize("outcome", [
    {"performed": False, "unconfirmed": []},
    {"performed": True, "unconfirmed": ["no kernel replay success was reported"]},
])
def test_the_empty_audit_is_not_a_rejection_either(outcome):
    """`The auditor said: nothing` is an empty audit result, in either shape the
    runner writes (audit not performed; driver ran and printed nothing)."""
    from autoeif.formal.runner import audit_failure_reason

    r = LeanResult(
        status="REJECTED", theorem="cert",
        reason=audit_failure_reason(outcome) + " The auditor said: nothing")
    out = _result(r)
    out.verdict = _adjudicate(out)
    assert out.verdict == Verdict.FORMAL_VERIFICATION_NOT_COMPLETED
    assert out.formal_not_completed_reason == NotCompletedReason.RESOURCE_STARVED


def test_a_rejection_shaped_result_with_no_diagnostic_is_not_a_rejection():
    out = _result(LeanResult(status="PROOF_FAILED", theorem="cert", reason=""))
    out.verdict = _adjudicate(out)
    assert out.verdict == Verdict.FORMAL_VERIFICATION_NOT_COMPLETED
    assert out.formal_not_completed_reason == NotCompletedReason.RESOURCE_STARVED


# ---------------------------------------------------------------------------
# (b) a genuine rejection is untouched
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("make", [_genuine_rejection, _genuine_audit_rejection])
def test_a_genuine_rejection_still_adjudicates_to_proof_failed(make):
    formal = make()
    assert classify_lean_failure(formal) == "KERNEL"
    assert classify_incomplete_formal_run(formal) == ("", "")
    out = _result(formal)
    out.verdict = _adjudicate(out)
    assert out.verdict == Verdict.FORMAL_PROOF_FAILED
    assert out.formal_not_completed_reason == ""


def test_proof_failed_requires_a_non_empty_diagnostic():
    """The rule, stated as a test rather than as a comment.

    Every path to FORMAL_PROOF_FAILED must carry text a reader can act on. A
    rejection with nothing behind it is not allowed.
    """
    for reason in ("", "   ", "\n"):
        for status in ("PROOF_FAILED", "REJECTED"):
            out = _result(LeanResult(status=status, theorem="c", reason=reason))
            out.verdict = _adjudicate(out)
            assert out.verdict != Verdict.FORMAL_PROOF_FAILED


# ---------------------------------------------------------------------------
# (c) the rendering says neither "verified" nor "proof failed"
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("make", [_compile_timeout, _audit_timeout, _audit_killed, _signal_kill])
def test_the_rendered_report_claims_nothing_in_either_direction(make):
    out = _result(make())
    out.verdict = _adjudicate(out)
    md = report.to_markdown(out)
    low = md.lower()

    # Never a claim of assurance.
    assert "verified" not in low, [
        ln for ln in md.splitlines() if "verified" in ln.lower()]
    # Never a claim that the mathematics was refused.
    for phrase in ("proof failed", "does not check", "did not check",
                   "rejected the", "the proof is wrong"):
        assert phrase not in low, phrase

    # And it does say what actually happened.
    assert "did not" in low
    assert out.formal_not_completed_reason in md


def test_the_verdict_gloss_is_not_a_verdict_about_the_candidate():
    gloss = report.VERDICT_GLOSS[Verdict.FORMAL_VERIFICATION_NOT_COMPLETED]
    low = gloss.lower()
    assert "verified" not in low
    assert "proof failed" not in low
    assert "did not finish" in low
    assert "neither" in low  # neither assurance nor a refutation


def test_the_json_payload_carries_the_reason_as_a_field():
    """A machine consumer must not have to grep prose."""
    import json

    out = _result(_compile_timeout())
    out.verdict = _adjudicate(out)
    payload = json.loads(report.to_json(out))
    assert payload["verdict"] == Verdict.FORMAL_VERIFICATION_NOT_COMPLETED
    assert payload["formal_not_completed_reason"] == \
        NotCompletedReason.COMPILE_TIMEOUT
    assert payload["formal_not_completed_detail"]


def test_a_genuine_rejection_still_reads_as_one():
    """The other side of (c): nothing was softened for real failures."""
    out = _result(_genuine_rejection())
    out.verdict = _adjudicate(out)
    md = report.to_markdown(out).lower()
    assert "refused" in md or "reject" in md
    assert "sorryax" in md
    assert "the run did not complete" not in md


# ---------------------------------------------------------------------------
# (d) nothing is weakened
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("make", [_compile_timeout, _audit_timeout, _audit_killed, _signal_kill,
                                  _genuine_rejection, _genuine_audit_rejection])
def test_an_unfinished_run_is_never_formally_verified(make):
    """The assertion every Lean-backed test in this suite makes, on a timeout.

    If a test says `assert result.verdict == Verdict.FORMALLY_VERIFIED`, it
    must still FAIL here — the unfinished state is a distinct string, and `.ok` on
    the underlying result is still False.
    """
    out = _result(make())
    out.verdict = _adjudicate(out)
    assert out.verdict != Verdict.FORMALLY_VERIFIED
    assert out.verdict != Verdict.NUMERICALLY_VERIFIED_ONLY
    assert not out.formal.ok
    assert Verdict.FORMAL_VERIFICATION_NOT_COMPLETED != Verdict.FORMALLY_VERIFIED


def test_the_failing_assertion_shows_the_true_reason():
    """A test that expected a proof and met a timeout must be told which one.

    Reproduces what such a test sees: the comparison it makes, and the reason
    it can read off the same result object without re-running anything.
    """
    out = _result(_audit_timeout())
    out.verdict = _adjudicate(out)
    with pytest.raises(AssertionError):
        assert out.verdict == Verdict.FORMALLY_VERIFIED
    assert out.formal_not_completed_reason == NotCompletedReason.AUDIT_TIMEOUT
    assert "900" in out.formal_not_completed_detail
    joined = " ".join(out.warnings)
    assert "DID NOT COMPLETE" in joined
    assert NotCompletedReason.AUDIT_TIMEOUT in joined


def test_a_numerical_refutation_still_outranks_an_unfinished_lean_run():
    """A wrong candidate is still reported as wrong."""
    fail = NumericalResult(status="FAIL", paths=("point_mass",),
                           failures=["E[phi] = 0.2 != 0"])
    out = _result(_compile_timeout(), numerical=fail)
    out.verdict = _adjudicate(out)
    assert out.verdict == Verdict.NUMERICAL_VERIFICATION_FAILED


def test_the_route_is_not_asked_to_explain_a_proof_that_never_ran():
    """`explain_proof_failure` produces a confident paragraph about a
    candidate. On a timeout there is nothing to explain, and the report must not contain
    "proof-failure diagnostic: …"."""
    out = _result(_compile_timeout())
    out.verdict = _adjudicate(out)
    assert not any("proof-failure diagnostic" in w for w in out.warnings)


# ---------------------------------------------------------------------------
# The shell agrees with the page
# ---------------------------------------------------------------------------
def test_the_exit_code_is_neither_success_nor_the_failure_band():
    assert cli._EXIT_MISSING_RESOURCE == 13
    assert cli._EXIT_FORMAL_NOT_COMPLETED == 14
    assert cli._EXIT_FORMAL_NOT_COMPLETED != cli._EXIT_MISSING_RESOURCE
    assert cli._EXIT_FORMAL_NOT_COMPLETED != 0
    assert cli._EXIT_FORMAL_NOT_COMPLETED < 20
    assert cli._EXIT_FORMAL_NOT_COMPLETED not in set(cli._EXIT.values())
    # The pinned verdict→code table is untouched.
    assert Verdict.FORMAL_VERIFICATION_NOT_COMPLETED not in cli._EXIT


def test_every_interface_explains_the_new_state():
    from autoeif.webui import VERDICT_MEANING

    v = Verdict.FORMAL_VERIFICATION_NOT_COMPLETED
    assert v in report.VERDICT_GLOSS
    assert v in VERDICT_MEANING
    from autoeif.report_pdf import _VERDICT_COLOUR
    assert _VERDICT_COLOUR[v] != "verifiedgreen"
    assert _VERDICT_COLOUR[v] != "failred"


def test_no_certificate_is_claimed_for_an_unfinished_run():
    out = _result(_compile_timeout())
    out.verdict = _adjudicate(out)
    assert report.certificate_present(out) is False
    assert report.resolve_scope(out) is None


# ---------------------------------------------------------------------------
# End to end: the real pipeline, with only the Lean subprocess replaced
# ---------------------------------------------------------------------------
def _run_with_lean_result(tmp_path, monkeypatch, lean_result):
    """The whole pipeline, with `check_artifact` returning a canned result.

    Everything else is real — derivation, IR, the numerical layer, route
    selection, scope resolution, reporting. Only the Lean subprocess is
    replaced, because the point is what the pipeline DOES with what Lean hands
    back, and running Lean on a contended host is the very failure under test.
    """
    from pathlib import Path

    from autoeif import pipeline

    def fake(source, theorem, path, **kw):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(source, encoding="utf-8")
        lean_result.artifact_path = str(path)
        lean_result.theorem = theorem
        return lean_result

    monkeypatch.setattr(pipeline, "check_artifact", fake)
    spec = ProblemSpec.from_dict(MEAN_SPEC)
    spec.validate()
    return pipeline.run(spec, artifact_dir=tmp_path / "lean",
                        skip_continuous=True)


def test_end_to_end_a_compile_timeout_does_not_become_a_rejection(
        tmp_path, monkeypatch):
    r = _run_with_lean_result(tmp_path, monkeypatch, _compile_timeout())
    assert r.verdict == Verdict.FORMAL_VERIFICATION_NOT_COMPLETED
    assert r.formal_not_completed_reason == NotCompletedReason.COMPILE_TIMEOUT
    # The assertion every Lean-backed test in this suite makes.
    with pytest.raises(AssertionError):
        assert r.verdict is Verdict.FORMALLY_VERIFIED
    # And the numerical layer, which DID run, is still reported honestly.
    assert r.numerical is not None and r.numerical.status == "PASS"


def test_end_to_end_a_genuine_rejection_is_still_a_rejection(
        tmp_path, monkeypatch):
    r = _run_with_lean_result(tmp_path, monkeypatch, _genuine_rejection())
    assert r.verdict == Verdict.FORMAL_PROOF_FAILED
    assert r.formal_not_completed_reason == ""


@pytest.mark.parametrize("make,expected_reason", [
    (_compile_timeout, NotCompletedReason.COMPILE_TIMEOUT),
    (_audit_timeout, NotCompletedReason.AUDIT_TIMEOUT),
    (_audit_killed, NotCompletedReason.RESOURCE_STARVED),
])
def test_end_to_end_the_shell_sees_a_code_outside_the_failure_band(
        tmp_path, monkeypatch, capsys, make, expected_reason):
    """`derive-report` on an unfinished run: not 0, and not in the 20s.

    Same harness as `tests/test_proof_scope_cli.py` — the real pipeline with
    only the kernel call replaced — because what is under test is the mapping
    from an unfinished Lean run to an exit status.
    """
    import json as _json
    from pathlib import Path

    from autoeif import cli, pipeline

    spec_path = tmp_path / "spec.json"
    spec_path.write_text(_json.dumps(MEAN_SPEC), encoding="utf-8")

    def fake_check(source, theorem, path, **kw):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(source, encoding="utf-8")
        res = make()
        res.artifact_path = str(path)
        res.theorem = theorem
        return res

    monkeypatch.setattr(pipeline, "check_artifact", fake_check)
    real = cli.run
    monkeypatch.setattr(
        cli, "run", lambda s, **kw: real(s, **{**kw, "skip_continuous": True}))

    code = cli.main(["derive-report", "--spec", str(spec_path),
                     "--out-dir", str(tmp_path / "out"), "--format", "json"])
    capsys.readouterr()
    assert code == cli._EXIT_FORMAL_NOT_COMPLETED
    assert code != 0, "an unfinished run must never look like success"
    assert code < 20, "and must not sit in the band that means the proof failed"
    assert code not in set(cli._EXIT.values())

    payload = _json.loads(
        (tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert payload["verdict"] == Verdict.FORMAL_VERIFICATION_NOT_COMPLETED
    assert payload["formal_not_completed_reason"] == expected_reason
    # The runner's verbatim text is not lost — it is just not the headline.
    assert payload["formal_verification"]["reason"] == make().reason
    assert payload["formal_verification"]["status"] == "UNAVAILABLE"


def test_end_to_end_missing_toolchain_keeps_numerical_only_exit_10(
        tmp_path, monkeypatch, capsys):
    import json

    result = _run_with_lean_result(tmp_path, monkeypatch, _missing_toolchain())
    assert result.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY
    assert result.formal_not_completed_reason == ""
    assert result.numerical.status == "PASS"
    monkeypatch.setattr(cli, "run", lambda *args, **kwargs: result)
    code = cli.main(["derive-report", "--spec-json", json.dumps(MEAN_SPEC),
                     "--out-dir", str(tmp_path / "out"), "--format", "json"])
    capsys.readouterr()
    assert code == 10
    assert code not in (0, cli._EXIT_MISSING_RESOURCE,
                        cli._EXIT_FORMAL_NOT_COMPLETED)
