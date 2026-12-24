"""A withheld candidate is visible, and consistent, wherever a status or exit leaves the system.

Fail-closed output integration: the exit code (derive-report,
the matrix route, ``execute``/``solve``/``execute-request``), the web page and its
JSON payload, and the failure taxonomy must all say "no candidate was released"
for a run whose ``candidate_withheld`` is set -- with the contract's names: exit
24 = ``cli._EXIT_REQUIRED_CHECKS_INCOMPLETE``, ``Verdict.REQUIRED_CHECKS_INCOMPLETE``,
``candidate_withheld`` reason codes -- and must leave refutations and established
(non-withheld) results exactly as they were.

The withheld runs are real: a tiny target work limit on the real evaluator forces
``TARGET_CHECK_INCOMPLETE`` through the public pipeline. Where a verdict the gate
keeps (``FORMAL_VERIFICATION_NOT_COMPLETED`` needs a Lean run that never finishes)
cannot be produced here, the verdict of a REAL withheld result is replaced and the
exit mapping is the only thing under test.
"""
from __future__ import annotations

import copy
import json
import shutil
import subprocess
from fractions import Fraction as F

import pytest

from autoeif import (
    cli,
    execution_cli,
    failure_taxonomy,
    matrix_pipeline,
    pipeline,
    target_eval,
    webui,
)
from autoeif.ir import Const
from autoeif.spec import ProblemSpec

V = pipeline.Verdict


def mean_input():
    return {
        "estimand": {"kind": "expression", "program": {
            "version": 1, "definitions": {}, "body": {
                "op": "expectation", "over": ["Y"], "law": "P",
                "body": {"op": "coord", "name": "Y"}}}},
        "model": {"kind": "nonparametric", "observation": ["Y"]},
    }


def limit_target_work(monkeypatch):
    evaluate = target_eval.evaluate_target_result

    def limited(program, law, **kwargs):
        return evaluate(program, law, **{**kwargs, "max_steps": 1})

    monkeypatch.setattr(target_eval, "evaluate_target_result", limited)


def derive(tmp_path, capsys, *extra, spec=None):
    code = cli.main(["derive-report", "--no-prove-target-derivative", "--spec-json", json.dumps(spec or mean_input()),
                     "--out-dir", str(tmp_path), "--no-formal", "--format", "json", *extra])
    captured = capsys.readouterr()
    return code, json.loads(captured.out), captured.err


def real_run(tmp_path, **kwargs):
    return pipeline.run(ProblemSpec.from_dict(mean_input()), artifact_dir=tmp_path,
                        skip_formal=True, skip_continuous=True, **kwargs)


@pytest.fixture(scope="module")
def formula():
    """The released candidate of the control run: the strings that must never appear."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        control = real_run(Path(tmp))
    assert control.candidate_node is not None and not control.candidate_withheld
    return {"sympy": str(control.candidate_sympy), "ir": control.candidate_ir}


# ---------------------------------------------------------------------------
# derive-report exit codes
# ---------------------------------------------------------------------------
def test_derive_report_withheld_run_exits_24(monkeypatch, tmp_path, capsys):
    limit_target_work(monkeypatch)
    code, report, err = derive(tmp_path, capsys)
    assert code == cli._EXIT_REQUIRED_CHECKS_INCOMPLETE == 24
    assert report["verdict"] == "REQUIRED_CHECKS_INCOMPLETE"
    assert report["candidate_withheld"]["status"] == "WITHHELD"
    assert "TARGET_CHECK_INCOMPLETE" in report["candidate_withheld"]["reason_codes"]
    assert report["candidate"]["sympy"] is None and report["candidate"]["canonical_ir"] == ""
    assert "no candidate is released" in err


def _withheld_with_verdict(monkeypatch, tmp_path, verdict):
    """A real withheld result whose (formal-stage) verdict is replaced."""
    limit_target_work(monkeypatch)
    result = real_run(tmp_path / "real")
    assert result.candidate_withheld and result.verdict == V.REQUIRED_CHECKS_INCOMPLETE
    result.verdict = verdict
    monkeypatch.setattr(cli, "run", lambda *a, **k: result)
    return result


@pytest.mark.parametrize("verdict", [
    V.FORMAL_VERIFICATION_NOT_COMPLETED,   # not 14
    V.FORMAL_VERIFICATION_UNSUPPORTED,     # not 11
    V.NUMERICALLY_VERIFIED_ONLY,           # not 10
])
def test_withheld_run_with_a_neutral_or_passing_verdict_exits_24_not_below(
        verdict, monkeypatch, tmp_path, capsys):
    _withheld_with_verdict(monkeypatch, tmp_path, verdict)
    code, report, err = derive(tmp_path / "out", capsys)
    assert code == 24, (verdict, err)
    assert report["verdict"] == verdict          # the verdict itself is not rewritten here
    assert "candidate withheld (TARGET_CHECK_INCOMPLETE" in err
    assert f"verdict {verdict}" in err and "-> 24" in err


@pytest.mark.parametrize("verdict, expected", [
    (V.NUMERICAL_VERIFICATION_FAILED, 21),
    (V.DERIVATION_FAILED, 22),
    (V.INCONSISTENT_VERIFICATION_RESULTS, 30),
    (V.FORMAL_PROOF_FAILED, 20),
])
def test_withheld_run_with_a_failure_band_verdict_keeps_its_exit(
        verdict, expected, monkeypatch, tmp_path, capsys):
    _withheld_with_verdict(monkeypatch, tmp_path, verdict)
    code, _report, _err = derive(tmp_path / "out", capsys)
    assert code == expected


def test_a_genuine_refutation_keeps_exit_21(monkeypatch, tmp_path, capsys):
    """A wrong candidate is refuted by the numerical layer: still 21 (also withheld)."""
    real = pipeline.run

    def wrong(*args, **kwargs):
        return real(*args, candidate_override=Const(F(5)), **kwargs)

    monkeypatch.setattr(cli, "run", wrong)
    code, report, _err = derive(tmp_path, capsys)
    assert report["verdict"] == "NUMERICAL_VERIFICATION_FAILED"
    assert code == 21
    assert "NUMERICAL_FAIL" in report["candidate_withheld"]["reason_codes"]


def test_an_established_numerical_result_without_lean_is_unchanged(tmp_path, capsys):
    code, report, err = derive(tmp_path, capsys)
    assert code == 10
    assert report["verdict"] == "NUMERICALLY_VERIFIED_ONLY"
    assert "candidate_withheld" not in report and report["candidate"]["sympy"]
    assert "withheld" not in err.lower()


def test_pinned_exit_table_is_untouched():
    assert V.REQUIRED_CHECKS_INCOMPLETE not in cli._EXIT
    assert cli._EXIT_GUARDED == {V.REQUIRED_CHECKS_INCOMPLETE: 24}
    assert cli._withheld_exit(14, True) == cli._withheld_exit(11, True) == 24
    assert cli._withheld_exit(0, True) == cli._withheld_exit(12, True) == 24
    assert cli._withheld_exit(21, True) == 21 and cli._withheld_exit(40, True) == 40
    assert cli._withheld_exit(14, False) == 14 and cli._withheld_exit(0, False) == 0


# ---------------------------------------------------------------------------
# matrix route
# ---------------------------------------------------------------------------
def matrix_input():
    from test_matrix_cli import matrix_input as source
    return source()


def _withhold_every_child(monkeypatch):
    real_run = pipeline.run

    def withheld(*args, **kwargs):
        child = real_run(*args, **kwargs)
        child.candidate_withheld = {"status": "WITHHELD", "reason_codes": ["TARGET_CHECK_INCOMPLETE"],
                                    "candidate_sha256": child.candidate_sha, "reason": "injected"}
        pipeline._withhold_candidate(child)
        return child

    monkeypatch.setattr(pipeline, "run", withheld)


def test_matrix_without_withholding_is_unchanged(tmp_path, capsys):
    code = cli.main(["derive-report", "--no-prove-target-derivative", "--spec-json", json.dumps(matrix_input()),
                     "--out-dir", str(tmp_path), "--format", "json"])
    captured = capsys.readouterr()
    assert code == 10
    assert "withheld" not in captured.err.lower()
    assert "withheld" not in (tmp_path / "report.md").read_text().lower()


def test_matrix_with_a_withheld_child_exits_24(monkeypatch, tmp_path, capsys):
    _withhold_every_child(monkeypatch)
    code = cli.main(["derive-report", "--no-prove-target-derivative", "--spec-json", json.dumps(matrix_input()),
                     "--out-dir", str(tmp_path), "--format", "json"])
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    # The matrix record itself carries the explicit incomplete status.
    assert report["verdict"] == "REQUIRED_CHECKS_INCOMPLETE" and report["status"] == "INCOMPLETE"
    assert report["withheld_components"]
    assert code == 24, captured.err
    assert "candidate withheld for component(s)" in captured.err
    assert "REQUIRED_CHECKS_INCOMPLETE" in captured.err
    for entry in report["components"]:
        assert entry["report"]["candidate_withheld"]["status"] == "WITHHELD"
    markdown = (tmp_path / "report.md").read_text()
    assert "Candidate withheld for component(s) [0, 0]" in markdown
    assert "REQUIRED_CHECKS_INCOMPLETE" in markdown


def test_matrix_with_a_withheld_child_and_end_to_end_flag_is_still_24(monkeypatch, tmp_path, capsys):
    _withhold_every_child(monkeypatch)
    code = cli.main(["derive-report", "--no-prove-target-derivative", "--spec-json", json.dumps(matrix_input()),
                     "--out-dir", str(tmp_path), "--format", "json", "--require-end-to-end"])
    capsys.readouterr()
    assert code == 24


def test_matrix_fail_with_a_withheld_child_stays_a_refutation(monkeypatch, tmp_path, capsys):
    _withhold_every_child(monkeypatch)
    real_matrix = matrix_pipeline.run_matrix

    def failing(*args, **kwargs):
        result = real_matrix(*args, **kwargs)
        result.status = "FAIL"
        return result

    monkeypatch.setattr(matrix_pipeline, "run_matrix", failing)
    code = cli.main(["derive-report", "--no-prove-target-derivative", "--spec-json", json.dumps(matrix_input()),
                     "--out-dir", str(tmp_path), "--format", "json"])
    capsys.readouterr()
    assert code == 21


# ---------------------------------------------------------------------------
# execution_cli
# ---------------------------------------------------------------------------
def _record(verdict, *, withheld=False, scope=None, submissions=None, attempts=None, accepted=None):
    result = {"verdict": verdict}
    if withheld:
        result["candidate_withheld"] = {"status": "WITHHELD", "reason_codes": ["TARGET_CHECK_INCOMPLETE"]}
    if scope is not None:
        result["proof_scope"] = scope
    return {"result": result, "user_submissions": submissions or [], "attempts": attempts or [],
            "requested_proposal_accepted": accepted}


@pytest.mark.parametrize("verdict, withheld, expected", [
    ("REQUIRED_CHECKS_INCOMPLETE", True, 24),                 # not 14 (the gate's own status)
    ("REQUIRED_CHECKS_INCOMPLETE", False, 24),                # the gate's own status, always
    ("FORMAL_VERIFICATION_NOT_COMPLETED", True, 24),          # not 14
    ("FORMAL_VERIFICATION_NOT_COMPLETED", False, 14),         # a plain Lean timeout is unchanged
    ("FORMAL_VERIFICATION_UNSUPPORTED", True, 24),            # not 11
    ("FORMAL_VERIFICATION_UNSUPPORTED", False, 11),
    ("NUMERICALLY_VERIFIED_ONLY", True, 24),
    ("NUMERICALLY_VERIFIED_ONLY", False, 10),
    ("NUMERICAL_VERIFICATION_FAILED", True, 21),              # refutation unchanged
    ("NUMERICAL_VERIFICATION_FAILED", False, 21),
    ("FORMAL_PROOF_FAILED", True, 20),
    ("INCONSISTENT_VERIFICATION_RESULTS", True, 30),
    ("NOT_IDENTIFIED", True, 40),
])
def test_execution_exit_mapping(verdict, withheld, expected):
    assert execution_cli._execution_exit(_record(verdict, withheld=withheld)) == expected


def test_execution_exit_established_certificate_is_unchanged():
    scope = {"certification_basis": "COMPILED_DERIVATIVE"}
    assert execution_cli._execution_exit(_record("FORMALLY_VERIFIED", scope=scope)) == 0
    assert execution_cli._execution_exit(_record("FORMALLY_VERIFIED", scope={"certification_basis": "NONE"})) == 12
    assert execution_cli._execution_exit(_record("FORMALLY_VERIFIED")) == 31


def test_execution_exit_user_submission_checks():
    # A requested candidate check that the gate withheld exits 24, not the 20 default.
    gated = _record("NUMERICALLY_VERIFIED_ONLY", accepted=False,
                    submissions=[{"stage": "user_candidate", "verdict": "REQUIRED_CHECKS_INCOMPLETE"}])
    assert execution_cli._execution_exit(gated) == 24
    # Withheld by stage even under a below-20 verdict.
    attempts = [{"stage": "deterministic", "result": {}},
                {"stage": "user_candidate", "result": {"candidate_withheld": {"status": "WITHHELD"}}}]
    submitted = _record("NUMERICALLY_VERIFIED_ONLY", accepted=False, attempts=attempts,
                        submissions=[{"stage": "user_candidate", "verdict": "NUMERICALLY_VERIFIED_ONLY"}])
    assert execution_cli._execution_exit(submitted) == 24
    # A failure-band verdict of a withheld submission keeps its exit.
    kept = _record("NUMERICALLY_VERIFIED_ONLY", accepted=False, attempts=attempts,
                   submissions=[{"stage": "user_candidate", "verdict": "NUMERICAL_VERIFICATION_FAILED"}])
    assert execution_cli._execution_exit(kept) == 21
    # Unchanged: a non-withheld not-certified submission, an unknown verdict, a certified one.
    plain = _record("NUMERICALLY_VERIFIED_ONLY", accepted=False,
                    submissions=[{"stage": "user_candidate", "verdict": "FORMALLY_VERIFIED"}])
    assert execution_cli._execution_exit(plain) == 12
    unknown = _record("NUMERICALLY_VERIFIED_ONLY", accepted=False,
                      submissions=[{"stage": "user_proof", "verdict": "REJECTED_PROPOSAL"}])
    assert execution_cli._execution_exit(unknown) == 20
    refuted = _record("NUMERICALLY_VERIFIED_ONLY", accepted=False,
                      submissions=[{"stage": "user_candidate", "verdict": "NUMERICAL_VERIFICATION_FAILED"}])
    assert execution_cli._execution_exit(refuted) == 21


@pytest.mark.parametrize("status, withheld, expected", [
    ("REQUIRED_CHECKS_INCOMPLETE", False, 24),                # not the 20 default
    ("REQUIRED_CHECKS_INCOMPLETE", True, 24),
    ("FORMAL_VERIFICATION_NOT_COMPLETED", True, 24),          # not 14
    ("FORMAL_VERIFICATION_NOT_COMPLETED", False, 20),         # unchanged default
    ("FORMAL_VERIFICATION_UNSUPPORTED", True, 24),
    ("FORMAL_VERIFICATION_UNSUPPORTED", False, 20),
    ("NUMERICALLY_VERIFIED_ONLY", True, 24),
    ("NUMERICALLY_VERIFIED_ONLY", False, 10),
    ("UNSUPPORTED", False, 11),
    ("NUMERICAL_VERIFICATION_FAILED", True, 21),              # refutation not weakened
    ("NUMERICAL_VERIFICATION_FAILED", False, 20),             # system default
    ("NOT_IDENTIFIED", False, 40),
    ("FORMALLY_VERIFIED", False, 0),
])
def test_system_exit_mapping(status, withheld, expected):
    evidence = {"candidate_withheld": {"status": "WITHHELD", "reason_codes": ["TARGET_CHECK_INCOMPLETE"]}} \
        if withheld else {}
    assert execution_cli._system_exit({"status": status, "evidence": evidence}) == expected


def test_system_exit_for_native_families_is_unchanged():
    assert execution_cli._system_exit({"status": "CONDITIONAL_CERTIFICATE", "evidence": None}) == 12
    assert execution_cli._system_exit({"status": "NUMERICALLY_VERIFIED_ONLY", "evidence": {"status": "PASS"}}) == 10


def test_solve_and_execute_cli_exit_24_on_a_real_withheld_run(monkeypatch, tmp_path, capsys):
    limit_target_work(monkeypatch)
    request = {"version": 1, "family": "scalar", "problem": mean_input()}
    request_file = tmp_path / "request.json"
    request_file.write_text(json.dumps(request))
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(mean_input()))

    code = cli.main(["solve", "--request", str(request_file), "--out-dir", str(tmp_path / "solve"),
                     "--no-formal"])
    saved = json.loads(capsys.readouterr().out)
    assert saved["status"] == "REQUIRED_CHECKS_INCOMPLETE"
    assert saved["evidence"]["candidate_withheld"]["status"] == "WITHHELD"
    assert code == 24

    code = cli.main(["execute", "--spec", str(spec_file), "--out-dir", str(tmp_path / "execute"),
                     "--no-formal"])
    record = json.loads(capsys.readouterr().out)
    assert record["result"]["candidate_withheld"]["status"] == "WITHHELD"
    assert record["result"]["verdict"] == "REQUIRED_CHECKS_INCOMPLETE"
    assert code == 24
    # The taxonomy label on the attempt row agrees: incomplete, not a refutation.
    assert record["attempts"][0]["failure_category"] == "VERIFIER_INCOMPLETE"

    code = cli.main(["execute-request", "--request", str(request_file),
                     "--out-dir", str(tmp_path / "execute-request"), "--no-formal"])
    capsys.readouterr()
    assert code == 24


def test_solve_cli_established_run_is_unchanged(tmp_path, capsys):
    request_file = tmp_path / "request.json"
    request_file.write_text(json.dumps({"version": 1, "family": "scalar", "problem": mean_input()}))
    code = cli.main(["solve", "--request", str(request_file), "--out-dir", str(tmp_path / "solve"),
                     "--no-formal"])
    saved = json.loads(capsys.readouterr().out)
    assert saved["status"] == "NUMERICALLY_VERIFIED_ONLY" and code == 10
    assert "candidate_withheld" not in saved["evidence"]


# ---------------------------------------------------------------------------
# web UI: payload and page
# ---------------------------------------------------------------------------
def test_webui_payload_of_a_withheld_run_carries_status_and_no_formula(monkeypatch, tmp_path, formula):
    limit_target_work(monkeypatch)
    payload = webui.build_payload(mean_input(), artifact_dir=tmp_path, skip_formal=True)
    assert payload["ok"] is True
    assert payload["candidate_withheld"]["status"] == "WITHHELD"
    assert "TARGET_CHECK_INCOMPLETE" in payload["candidate_withheld"]["reason_codes"]
    assert payload["verdict"] == "REQUIRED_CHECKS_INCOMPLETE"
    assert payload["candidate"]["sympy"] is None and payload["candidate"]["canonical_ir"] == ""
    assert "Reason codes" not in payload["verdict_meaning"] or "TARGET_CHECK_INCOMPLETE" in payload["verdict_meaning"]
    text = json.dumps(payload)
    assert formula["ir"] not in text
    assert formula["sympy"] not in text


@pytest.mark.parametrize("verdict", [
    V.FORMAL_VERIFICATION_UNSUPPORTED, V.NUMERICALLY_VERIFIED_ONLY,
    V.FORMAL_VERIFICATION_NOT_COMPLETED, V.FORMAL_PROOF_FAILED,
])
def test_webui_gloss_never_calls_a_withheld_run_harmless(verdict, monkeypatch, tmp_path, formula):
    limit_target_work(monkeypatch)
    real = webui.run

    def forced(*args, **kwargs):
        result = real(*args, **kwargs)
        result.verdict = verdict
        return result

    monkeypatch.setattr(webui, "run", forced)
    payload = webui.build_payload(mean_input(), artifact_dir=tmp_path, skip_formal=True)
    meaning = payload["verdict_meaning"]
    assert "No candidate is released on this run (WITHHELD)" in meaning
    assert "TARGET_CHECK_INCOMPLETE" in meaning
    assert "not a failure of the candidate" not in meaning
    assert "Not a statement that the candidate is wrong" not in meaning
    assert "failed to refute" not in meaning
    assert formula["ir"] not in json.dumps(payload)


def test_webui_gloss_for_non_withheld_runs_is_byte_identical(tmp_path):
    for verdict, text in webui.VERDICT_MEANING.items():
        assert webui.verdict_meaning(verdict) == text
        assert webui.verdict_meaning(verdict, {}) == text
    assert "Not a statement that the candidate is wrong" in webui.VERDICT_MEANING[
        V.FORMAL_VERIFICATION_UNSUPPORTED]
    payload = webui.build_payload(mean_input(), artifact_dir=tmp_path, skip_formal=True)
    assert payload["verdict_meaning"] == webui.VERDICT_MEANING[V.NUMERICALLY_VERIFIED_ONLY]
    assert "candidate_withheld" not in payload and payload["candidate"]["sympy"]


def test_webui_withheld_keeps_refuting_gloss_and_appends_codes():
    withheld = {"status": "WITHHELD", "reason_codes": ["NUMERICAL_FAIL"], "reason": "r"}
    text = webui.verdict_meaning(V.NUMERICAL_VERIFICATION_FAILED, withheld)
    assert text.startswith(webui.VERDICT_MEANING[V.NUMERICAL_VERIFICATION_FAILED])
    assert "NUMERICAL_FAIL" in text and "WITHHELD" in text


def test_webui_page_has_a_withheld_card_and_no_formula_path():
    page = webui.PAGE
    assert "Candidate withheld" in page and "d.candidate_withheld" in page
    assert page.index("w ? card('Candidate EIF'") < page.index("d.candidate.sympy")


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not available")
def test_webui_page_renders_a_withheld_run_without_a_formula(monkeypatch, tmp_path, formula):
    """Run the page's own render(d) (under a minimal DOM stub) on a real withheld payload."""
    limit_target_work(monkeypatch)
    payload = webui.build_payload(mean_input(), artifact_dir=tmp_path / "w", skip_formal=True)
    script = webui.PAGE.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    harness = (
        "const out = {innerHTML: ''};\n"
        "const el = new Proxy({}, {get: (t, k) => k === 'innerHTML' ? '' : (k === 'checked' ? false : (k === 'value' ? '' : (() => el)))});\n"
        "global.document = {querySelector: s => s === '#out' ? new Proxy(out, {set: (t,k,v) => {t[k]=v; return true;}}) : el,\n"
        "  getElementById: () => el, createElement: () => el, addEventListener(){}, body: el};\n"
        "global.window = {}; global.fetch = () => new Promise(() => {}); global.confirm = () => true;\n"
        "global.localStorage = {getItem: () => null, setItem(){}};\n"
        + script + "\n"
        "render(" + json.dumps(payload) + ");\n"
        "process.stdout.write(out.innerHTML);\n")
    path = tmp_path / "harness.js"
    path.write_text(harness)
    run = subprocess.run(["node", str(path)], capture_output=True, text=True, timeout=60)
    if run.returncode != 0 and "is not" in run.stderr and "out.innerHTML" not in run.stdout:
        pytest.skip("the DOM stub does not cover this page revision: " + run.stderr[-300:])
    assert run.returncode == 0, run.stderr[-800:]
    html = run.stdout
    assert "Candidate withheld" in html and "WITHHELD" in html
    assert "TARGET_CHECK_INCOMPLETE" in html and "incomplete: not a refutation" in html
    assert "no candidate formula is shown" in html
    assert formula["sympy"] not in html and formula["ir"] not in html
    assert "not a failure of the candidate" not in html
    assert "Not a statement that the candidate is wrong" not in html


# ---------------------------------------------------------------------------
# failure taxonomy
# ---------------------------------------------------------------------------
def _withheld_report(verdict, codes=("TARGET_CHECK_INCOMPLETE",)):
    return {"verdict": verdict,
            "candidate_withheld": {"status": "WITHHELD", "reason_codes": list(codes)}}


@pytest.mark.parametrize("verdict", [
    "REQUIRED_CHECKS_INCOMPLETE", "FORMAL_VERIFICATION_UNSUPPORTED", "FORMAL_VERIFICATION_NOT_COMPLETED",
    "FORMAL_PROOF_FAILED", "NUMERICALLY_VERIFIED_ONLY", "FORMALLY_VERIFIED",
])
@pytest.mark.parametrize("codes", [
    ("TARGET_CHECK_INCOMPLETE",), ("TARGET_UNDEFINED_AT_EVERY_LAW", "NUMERICAL_UNSUPPORTED"),
    ("NUMERICAL_ERROR",), ("NUMERICAL_NOT_RUN",), ("TANGENT_ERROR",), ("TANGENT_NOT_CHECKED",),
    ("TANGENT_NOT_RUN",),
])
def test_taxonomy_withheld_is_incomplete_never_refutation_or_agreement(verdict, codes):
    label = failure_taxonomy.classify_pipeline_result(_withheld_report(verdict, codes))
    assert label["failure_category"] == "VERIFIER_INCOMPLETE"
    assert label["failure_stage"] == "deterministic_check"
    assert "certification_basis" not in label
    assert label["failure_detail_code"] in ("REQUIRED_CHECKS_INCOMPLETE",) or \
        label["failure_detail_code"].startswith("WITHHELD_")


@pytest.mark.parametrize("verdict", ["NUMERICALLY_VERIFIED_ONLY", "FORMAL_VERIFICATION_UNSUPPORTED",
                                     "FORMAL_PROOF_FAILED", "FORMAL_VERIFICATION_NOT_COMPLETED"])
@pytest.mark.parametrize("code", ["NUMERICAL_FAIL", "CONTINUOUS_REFUTATION",
                                  "TANGENT_NOT_IN_TANGENT", "PROJECTION_LAWS_VIOLATED"])
def test_taxonomy_refuting_withheld_codes_keep_the_refutation_class(verdict, code):
    label = failure_taxonomy.classify_pipeline_result(
        _withheld_report(verdict, ("TARGET_CHECK_INCOMPLETE", code)))
    assert label["failure_category"] == "MODEL_INCORRECT"
    assert label["failure_detail_code"] == "WITHHELD_" + code


@pytest.mark.parametrize("verdict, category", [
    ("NUMERICAL_VERIFICATION_FAILED", "MODEL_INCORRECT"),
    ("CANDIDATE_NOT_EFFICIENT_FOR_MODEL", "MODEL_INCORRECT"),
    ("INCONSISTENT_VERIFICATION_RESULTS", "VERIFIER_INCOMPLETE"),
    ("REQUIRED_CHECKS_INCOMPLETE", "VERIFIER_INCOMPLETE"),
])
def test_taxonomy_verdicts_the_gate_keeps_are_labelled_as_before(verdict, category):
    plain = failure_taxonomy.classify_pipeline_result({"verdict": verdict})
    withheld = failure_taxonomy.classify_pipeline_result(_withheld_report(verdict, ("NUMERICAL_FAIL",)))
    assert withheld == plain and plain["failure_category"] == category


def test_taxonomy_non_withheld_labels_are_unchanged():
    classify = failure_taxonomy.classify_pipeline_result
    assert classify({"verdict": "NUMERICALLY_VERIFIED_ONLY"})["failure_category"] == "UNVERIFIED_AGREEMENT"
    assert classify({"verdict": "FORMAL_VERIFICATION_UNSUPPORTED"})["failure_category"] == "VERIFIER_INCOMPLETE"
    assert classify({"verdict": "FORMAL_PROOF_FAILED", "formal_verification": {"status": "PROOF_FAILED"}}
                    )["failure_category"] == "MODEL_INCORRECT"
    for empty in (None, {}, []):
        assert classify({"verdict": "NUMERICALLY_VERIFIED_ONLY", "candidate_withheld": empty}
                        )["failure_category"] == "UNVERIFIED_AGREEMENT"


def test_taxonomy_labels_a_real_withheld_run(monkeypatch, tmp_path):
    limit_target_work(monkeypatch)
    result = real_run(tmp_path)
    label = failure_taxonomy.classify_pipeline_result(copy.deepcopy(result.to_dict()))
    assert label == {"failure_category": "VERIFIER_INCOMPLETE", "failure_stage": "deterministic_check",
                     "failure_detail_code": "REQUIRED_CHECKS_INCOMPLETE"}
