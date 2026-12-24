"""Synthetic reporting controls; these are not mathematical proof evidence."""
import json

import pytest

from autoeif import cli
from autoeif.formal.runner import LeanResult
from autoeif.formal.scope import ProofScope
from autoeif.numeric import NumericalResult
from autoeif.pipeline import PipelineResult, Verdict
from autoeif.report import VERDICT_GLOSS, to_json, to_markdown
from autoeif.report_pdf import _tex_escape, to_latex_document
from autoeif.spec import ProblemSpec

SPEC = {"estimand": {"kind": "mean", "of": "Q"},
        "model": {"kind": "nonparametric", "observation": ["Q"]}}


@pytest.mark.parametrize("status,numerical", [
    ("UNAVAILABLE", "FAIL"), ("UNAVAILABLE", "PASS"),
    ("UNSUPPORTED", "FAIL"), ("PROOF_FAILED", "FAIL"),
])
@pytest.mark.parametrize("output_format", ["markdown", "json"])
def test_cross_format_formal_classification(status, numerical, output_format,
                                          tmp_path, monkeypatch, capsys):
    verdict = (Verdict.FORMAL_PROOF_FAILED if status == "PROOF_FAILED" else
               Verdict.NUMERICALLY_VERIFIED_ONLY if numerical == "PASS" else
               Verdict.FORMAL_VERIFICATION_UNSUPPORTED)
    reason = "synthetic classification control: missing_module & 50% " + status
    result = PipelineResult(
        spec=ProblemSpec.from_dict(SPEC), verdict=verdict,
        formal=LeanResult(status=status, reason=reason),
        numerical=NumericalResult(status=numerical, paths=(), laws=(), n_directions=0),
        proof_scope=ProofScope(),
    )
    payload = json.loads(to_json(result))
    meaning = payload["verdict_meaning"]
    tex = to_latex_document(result)
    assert _tex_escape(meaning) in tex
    assert _tex_escape(reason) in tex
    assert r"\item[Status] \texttt{" + _tex_escape(status) + "}" in tex
    assert meaning in to_markdown(result)
    assert payload["formal_verification"]["status"] == status
    assert payload["formal_verification"]["reason"] == reason
    if status == "UNAVAILABLE" and numerical == "FAIL":
        assert "infrastructure was unavailable" in meaning
        assert "No formal proof route covers" not in tex
    if status == "UNSUPPORTED":
        assert "No formal proof route covers" in meaning
    monkeypatch.setattr(cli, "run", lambda *args, **kwargs: result)
    code = cli.main(["derive-report", "--no-prove-target-derivative", "--spec-json", json.dumps(SPEC),
                     "--format", output_format, "--out-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == (20 if status == "PROOF_FAILED" else 10 if numerical == "PASS" else 11)
    if output_format == "json":
        assert json.loads(out)["formal_verification"]["status"] == status
        assert json.loads(out)["formal_verification"]["reason"] == reason
    else:
        assert status in out and reason in out
    assert json.loads((tmp_path / "report.json").read_text())["formal_verification"]["status"] == status
    (tmp_path / "classification.tex").write_text(tex)


@pytest.mark.parametrize("status", ["UNAVAILABLE", "PROOF_FAILED", "REJECTED"])
@pytest.mark.parametrize("axioms", [[], ["sorryAx"]])
def test_unsuccessful_existing_artifact_is_diagnostic(status, axioms, tmp_path):
    from autoeif.report_pdf import render_pdf

    source = "theorem rejected_attempt : False := by trivial\n"
    artifact = tmp_path / "attempt.lean"
    artifact.write_text(source)
    result = PipelineResult(
        spec=ProblemSpec.from_dict(SPEC),
        verdict=Verdict.FORMAL_VERIFICATION_UNSUPPORTED if status == "UNAVAILABLE"
        else Verdict.FORMAL_PROOF_FAILED,
        formal=LeanResult(status=status, reason="unsuccessful control", axioms=axioms,
                          artifact_path=str(artifact)),
        proof_scope=ProofScope(),
    )
    tex = to_latex_document(result, source)
    assert "Unaccepted generated Lean attempt" in tex
    assert "text the Lean kernel checked" not in tex
    assert "kernel attributes these axioms" not in tex
    assert "Contains" not in tex
    assert r"\section{Axiom audit}" not in tex
    assert ("Recorded axiom diagnostics" in tex) == bool(axioms)
    assert ("sorryAx" in tex) == bool(axioms)
    assert source.strip() in tex
    # Exercise actual failed-artifact loading without requiring TeX installation.
    from autoeif import report_pdf

    def fake_run(command, **kwargs):
        (tmp_path / "report.pdf").write_bytes(b"synthetic typesetter output")
        return type("Process", (), {"stdout": ""})()

    from unittest.mock import patch

    with patch.object(report_pdf.shutil, "which", return_value="xelatex"), \
            patch.object(report_pdf.subprocess, "run", side_effect=fake_run):
        render_pdf(result, tmp_path / "report.pdf")
    assert (tmp_path / "report.tex").read_text() == tex
    assert artifact.read_text() == source


@pytest.mark.parametrize("factory", [
    "_compile_timeout", "_audit_timeout", "_audit_killed", "_signal_kill",
])
def test_incomplete_pdf_matches_adjudicated_diagnostic(factory, tmp_path):
    import runpy

    from autoeif.pipeline import _adjudicate

    fixtures = runpy.run_path("tests/test_timeout_is_not_rejection.py")
    result = fixtures["_result"](fixtures[factory]())
    result.verdict = _adjudicate(result)
    assert result.verdict == Verdict.FORMAL_VERIFICATION_NOT_COMPLETED
    raw_before = to_json(result)
    tex = to_latex_document(result)
    assert result.formal_not_completed_detail in to_markdown(result)
    assert _tex_escape(result.formal_not_completed_detail) in tex
    assert _tex_escape(result.formal_not_completed_reason) in tex
    assert "fail-closed default" in tex
    assert "the generated proof does not check" not in tex
    assert to_json(result) == raw_before
    # Actual Unicode TeX compilation runs in the focused publication gate;
    # portable reporting coverage remains available without a typesetter.
    (tmp_path / "interruption.tex").write_text(tex)


def test_incomplete_pdf_does_not_fall_back_to_rejection_text_without_detail():
    result = PipelineResult(
        spec=ProblemSpec.from_dict(SPEC),
        verdict=Verdict.FORMAL_VERIFICATION_NOT_COMPLETED,
        formal=LeanResult(status="PROOF_FAILED", returncode=-9,
                          reason="the generated proof does not check"),
    )
    tex = to_latex_document(result)
    assert "the generated proof does not check" not in tex
    assert "(not recorded)" in tex
    assert "fail-closed default" in tex


# ---------------------------------------------------------------------------
# Headline wording for verdicts a reader can misread (wording only)
# ---------------------------------------------------------------------------
def _gloss_line(markdown: str) -> str:
    return next(line for line in markdown.splitlines() if line.startswith("> "))


@pytest.mark.parametrize("reason,no_route", [
    ("representer_full_tangent: no Riesz representer is encoded for estimand kind 'mean'", True),
    ("formal verification skipped by caller", False),
])
def test_exit_10_headline_says_whether_a_proof_route_exists(reason, no_route):
    result = PipelineResult(spec=ProblemSpec.from_dict(SPEC),
                            verdict=Verdict.NUMERICALLY_VERIFIED_ONLY,
                            route_unsupported_reason=reason)
    markdown = to_markdown(result)
    headline = _gloss_line(markdown)
    assert ("no proof route exists for this specification" in headline) == no_route
    assert headline.endswith(VERDICT_GLOSS[Verdict.NUMERICALLY_VERIFIED_ONLY])
    assert ("explicitly skipped (`--no-formal`)" in markdown) == (not no_route)
    assert json.loads(to_json(result))["verdict_meaning"] == headline[2:]


@pytest.mark.parametrize("numerical,passed", [("PASS", True), ("FAIL", False)])
def test_exit_20_headline_names_a_route_limit_and_the_numerical_layers(numerical, passed):
    result = PipelineResult(
        spec=ProblemSpec.from_dict(SPEC), verdict=Verdict.FORMAL_PROOF_FAILED,
        formal=LeanResult(status="PROOF_FAILED", reason="Lean reported errors"),
        numerical=NumericalResult(status=numerical, paths=(), laws=(), n_directions=0),
    )
    headline = _gloss_line(to_markdown(result))
    assert headline[2:].startswith(VERDICT_GLOSS[Verdict.FORMAL_PROOF_FAILED])
    assert "Exit 20 alone does not mean the candidate is wrong" in headline
    assert "polynomial degree" in headline
    assert ("did not refute the candidate (discrete exact check `PASS`; "
            "continuous check `not run`)" in headline) == passed


def test_exit_21_at_a_tie_names_the_missing_eif_instead_of_a_wrong_derivation():
    result = PipelineResult(
        spec=ProblemSpec.from_dict(SPEC), verdict=Verdict.NUMERICAL_VERIFICATION_FAILED,
        candidate_withheld={"status": "WITHHELD", "reason": "No candidate is released.",
                            "reason_codes": ["NUMERICAL_FAIL"]},
        target_obstruction={"established": True, "kind": "EXCEPTIONAL_LAW_TIE",
                            "excluded_by": "unique_argmax_almost_surely"},
    )
    headline = _gloss_line(to_markdown(result))
    assert "no EIF exists at ties (the target is not pathwise differentiable there)" in headline
    assert "Treat the derivation as wrong" not in headline
    assert "`unique_argmax_almost_surely`" in headline and "Reasons: NUMERICAL_FAIL." in headline
    # Without an established obstruction the refuting gloss is unchanged.
    result.target_obstruction = {}
    assert _gloss_line(to_markdown(result))[2:].startswith(
        VERDICT_GLOSS[Verdict.NUMERICAL_VERIFICATION_FAILED])


_EXPRESSION_SPEC = {
    "estimand": {"kind": "expression", "program": {
        "version": 1,
        "definitions": {"m": {"op": "conditional_expectation", "body": {"op": "coord", "name": "Y"},
                              "given": ["G"], "law": "P"}},
        "body": {"op": "expectation", "body": {"op": "ref", "name": "m"}, "over": ["G"], "law": "Q1"},
        "laws": {"Q1": {"kind": "fixed_finite", "coordinates": ["G"], "support": [["1"]],
                        "weights": ["1"]}}}},
    "model": {"kind": "nonparametric", "observation": ["Y", "G"],
              "structured_assumptions": [{"kind": "discrete", "of": "G"}]},
}


@pytest.mark.parametrize("reason,hinted", [
    ("raw Lebesgue reference integral has no exact finite-law evaluator", True),
    ("current-law joint density binding is absent", True),
    ("some other reason", False),
])
def test_exit_24_numerical_unsupported_expression_names_the_discrete_declaration(reason, hinted):
    result = PipelineResult(
        spec=ProblemSpec.from_dict(_EXPRESSION_SPEC), verdict=Verdict.REQUIRED_CHECKS_INCOMPLETE,
        candidate_withheld={"status": "WITHHELD", "reason": "No candidate is released.",
                            "reason_codes": ["NUMERICAL_UNSUPPORTED"]},
        numerical=NumericalResult(status="UNSUPPORTED", reason=reason),
    )
    headline = _gloss_line(to_markdown(result))
    assert "Reasons: NUMERICAL_UNSUPPORTED." in headline
    assert ("declare all coordinates (including the outcome) discrete (structured_assumptions "
            "kind discrete); not yet declared discrete: Y." in headline) == hinted


@pytest.mark.parametrize("verdict,shown", [
    (Verdict.NOT_IDENTIFIED, False), (Verdict.WITNESS_REPLAY_FAILED, False),
    (Verdict.DERIVATION_FAILED, False), (Verdict.NUMERICALLY_VERIFIED_ONLY, True),
])
def test_request_line_is_not_rendered_before_any_candidate_exists(verdict, shown):
    from autoeif import target_derivative_request as tdr

    result = PipelineResult(spec=ProblemSpec.from_dict(SPEC), verdict=verdict,
                            route_unsupported_reason="formal verification skipped by caller")
    result.target_derivative_request = tdr.not_obtained_record("synthetic reason")
    assert ("requested, NOT obtained" in to_markdown(result)) == shown
    assert ("requested, NOT obtained" in to_latex_document(result)) == shown
    assert bool(tdr.rendered_record(result)) == shown
    # The record itself stays in the JSON report.
    assert json.loads(to_json(result))["target_derivative_request"]["status"] == tdr.NOT_OBTAINED
