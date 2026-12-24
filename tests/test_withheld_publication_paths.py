"""A WITHHELD run publishes no candidate-bearing file, text or vector.

Design rule: no answer-usable candidate leaves the system when a required check
is incomplete or the candidate is refuted. The pipeline already removes the
candidate from the result object; these tests cover the two paths that read
files or other records instead:

* the Lean certificate (`noncomputable def candidate ...`) is generated
  before adjudication. The pipeline generates it privately and deletes it
  for a withheld run; should a stale record still point at one, the bundle
  must not ship it, the PDFs must not print it, and nothing published may link
  to it. Established output stays as it was.
* ``predictable_functional`` evidence keeps status, residuals and a hash on
  FAIL but returns no candidate / coefficient vector.

Fixtures. The withheld run is produced by the public pipeline with a one-step
target-evaluation budget (TARGET_CHECK_INCOMPLETE). Lean is not installed on the
test hosts, and without a toolchain the runner records ``formal.artifact_path``
but never writes the file; so the on-disk certificate that a Lean host would
leave is PLANTED at that path (with a recognisable marker and its real
SHA-256). The control test shows that the planted file is what the unguarded
`_ships_certificate` predicate keys on. A FAILing predictable evaluation cannot
be produced from valid inputs (the solve is exact), so one is built by damaging
the representation of a real PASS evaluation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path

import pytest

from autoeif import bundle as bundle_module
from autoeif import pipeline, system_request, target_eval
from autoeif.bundle import write_bundle
from autoeif.report_pdf import render_pdf, to_latex_document
from autoeif.sampling_predictable import evaluate_predictable_functional
from autoeif.spec import ProblemSpec
from autoeif.theorem_pdf import render_theorem_pdf, to_theorem_document
from autoeif.withheld_view import is_withheld, published_view

MARK = "PLANTED_CANDIDATE_MARKER_5c1e"
CERTIFICATE = (f"import StatLean\n-- candidate sha: {{sha}}\n"
               f"noncomputable def candidate (O : Obs) : Real := {MARK}\n"
               "theorem cert : True := trivial\n")

MEAN = {
    "estimand": {"kind": "expression", "program": {
        "version": 1, "definitions": {}, "body": {
            "op": "expectation", "over": ["Y"], "law": "P",
            "body": {"op": "coord", "name": "Y"}}}},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}

latex_available = pytest.mark.skipif(
    not (shutil.which("xelatex") or shutil.which("lualatex")),
    reason="no Unicode-capable LaTeX engine available here")


def _run(path, *, limit=False, monkeypatch=None, skip_formal=True):
    if limit:
        evaluate = target_eval.evaluate_target_result
        monkeypatch.setattr(target_eval, "evaluate_target_result",
                            lambda program, law, **kw: evaluate(program, law, **{**kw, "max_steps": 1}))
    return pipeline.run(ProblemSpec.from_dict(copy.deepcopy(MEAN)), artifact_dir=path,
                        skip_formal=skip_formal)


@pytest.fixture
def established(tmp_path):
    result = _run(tmp_path / "est")
    assert result.verdict == pipeline.Verdict.NUMERICALLY_VERIFIED_ONLY
    assert not result.candidate_withheld and result.candidate_ir
    return result


@pytest.fixture
def withheld(tmp_path, monkeypatch, established):
    """A real withheld run with a planted Lean certificate on disk."""
    result = _run(tmp_path / "wh", limit=True, monkeypatch=monkeypatch, skip_formal=False)
    assert result.candidate_withheld["status"] == "WITHHELD"
    assert "TARGET_CHECK_INCOMPLETE" in result.candidate_withheld["reason_codes"]
    assert result.candidate_node is None and result.candidate_ir == ""
    formal = result.formal
    # The pipeline itself does not leave the withheld
    # certificate in artifact_dir -- it is generated privately and deleted, and
    # the path is cleared. The surfaces below are the second line of defence, so
    # a certificate is PLANTED and re-attached as a stale record would carry it.
    assert formal is not None and formal.artifact_path == ""
    assert not list((tmp_path / "wh").rglob("*.lean"))
    path = tmp_path / "wh" / "AutoEIFCertificate_planted.lean"
    formal.artifact_path = str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = CERTIFICATE.format(sha=result.candidate_sha)
    path.write_text(text, encoding="utf-8")
    formal.certificate_sha = hashlib.sha256(text.encode()).hexdigest()
    formal.stderr = f"error: unknown term {MARK}"
    # the control candidate: the same input run without the budget limit
    result.control_ir = established.candidate_ir  # type: ignore[attr-defined]
    result.control_latex = established.candidate_latex  # type: ignore[attr-defined]
    return result


def _all_text(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): p.read_text(errors="ignore")
            for p in sorted(root.rglob("*")) if p.is_file() and p.suffix != ".pdf"}


def _assert_no_candidate(texts: dict[str, str], result) -> None:
    assert len(result.control_ir) > 8
    for name, text in texts.items():
        assert MARK not in text, f"{name} carries the certificate text"
        assert result.control_ir not in text, f"{name} carries the candidate IR"
        if result.control_latex:
            assert result.control_latex not in text, f"{name} carries the candidate LaTeX"


# ---------------------------------------------------------------------------
# Lean certificate: bundle
# ---------------------------------------------------------------------------
def test_control_planted_certificate_is_what_the_unguarded_predicate_keys_on(withheld):
    assert Path(withheld.formal.artifact_path).is_file()
    unguarded = copy.copy(withheld)
    unguarded.candidate_withheld = {}
    assert bundle_module._ships_certificate(unguarded) is True
    assert bundle_module._ships_certificate(withheld) is False


def test_withheld_bundle_has_no_certificate_and_no_candidate_text(withheld, tmp_path):
    manifest = write_bundle(withheld, tmp_path / "bundle", spec_dict=MEAN, pdf=False)
    root = tmp_path / "bundle"
    names = {p.name for p in root.iterdir()}
    assert not names & {"certificate.lean", "axioms.txt", "AuditDriver.lean",
                        "PINNED_BUILD_REQUIRED.txt", "estimator.py", "estimator_error.txt"}
    assert "certificate.lean" not in manifest.files
    assert manifest.certificate_sha256 == "" and manifest.axioms == []
    _assert_no_candidate(_all_text(root), withheld)
    # the identity and the reasons are published instead
    record = json.loads((root / "candidate.json").read_text())
    assert record["candidate_withheld"]["status"] == "WITHHELD"
    assert record["sha256"] == withheld.candidate_sha
    assert "sympy" not in record and "canonical_ir" not in record
    report = json.loads((root / "report.json").read_text())
    assert "TARGET_CHECK_INCOMPLETE" in report["candidate_withheld"]["reason_codes"]
    assert report["formal_verification"]["artifact_path"] == "[withheld]"
    assert report["formal_verification"]["stderr_tail"] in ("", "[withheld]")
    assert str(Path(withheld.formal.artifact_path).parent) not in (root / "report.md").read_text()
    assert "No candidate is released" in (root / "REPRODUCE.md").read_text()
    # SHA256SUMS lists exactly the files shipped
    listed = {line.split("  ", 1)[1] for line in (root / "SHA256SUMS").read_text().splitlines()}
    assert listed == set(manifest.files)
    # the file on disk belongs to the run, not to the bundle: it is untouched
    assert Path(withheld.formal.artifact_path).is_file()


@latex_available
def test_withheld_bundle_pdf_sources_carry_no_candidate(withheld, tmp_path):
    write_bundle(withheld, tmp_path / "bundle", spec_dict=MEAN, pdf=True)
    root = tmp_path / "bundle"
    assert (root / "report.tex").is_file() and (root / "theorem.tex").is_file()
    _assert_no_candidate(_all_text(root), withheld)
    assert "Candidate withheld" in (root / "report.tex").read_text()
    assert "Candidate withheld" in (root / "theorem.tex").read_text()


def test_established_bundle_is_unchanged(established, tmp_path):
    assert published_view(established) is established
    assert not is_withheld(established)
    manifest = write_bundle(established, tmp_path / "bundle", spec_dict=MEAN, pdf=False)
    root = tmp_path / "bundle"
    assert (root / "canonical_ir.txt").read_text() == established.candidate_ir + "\n"
    record = json.loads((root / "candidate.json").read_text())
    assert record == {"sympy": str(established.candidate_sympy), "latex": established.candidate_latex,
                      "canonical_ir": established.candidate_ir, "sha256": established.candidate_sha}
    assert (root / "estimator.py").is_file()
    assert "candidate_withheld" not in (root / "report.json").read_text()
    assert "candidate_withheld" not in manifest.to_json()


# ---------------------------------------------------------------------------
# Lean certificate: PDF sources
# ---------------------------------------------------------------------------
def test_report_pdf_source_does_not_print_the_generated_lean(withheld):
    source = Path(withheld.formal.artifact_path).read_text()
    # even when a caller hands the source to the renderer
    tex = to_latex_document(withheld, source)
    assert MARK not in tex and "noncomputable" not in tex
    assert "Unaccepted generated Lean attempt" not in tex
    assert "Candidate withheld" in tex and "TARGET\\_CHECK\\_INCOMPLETE" in tex
    assert withheld.candidate_sha in tex
    assert str(Path(withheld.formal.artifact_path).parent) not in tex
    # and the same document comes out without the argument
    assert to_latex_document(withheld) == tex


def test_established_report_pdf_source_unchanged(established):
    tex = to_latex_document(established)
    assert "Candidate withheld" not in tex
    assert established.candidate_ir.replace("\\", "") != "" and established.candidate_sha in tex
    assert established.candidate_latex in tex


def test_theorem_pdf_source_states_no_candidate(withheld):
    tex = to_theorem_document(withheld)
    assert MARK not in tex and "Candidate withheld" in tex
    assert "\\varphi(O)" not in tex
    assert "Status: no theorem is claimed" in tex


def test_established_theorem_pdf_source_unchanged(established):
    tex = to_theorem_document(established)
    assert "\\varphi(O)" in tex and "Candidate withheld" not in tex


@latex_available
def test_render_pdf_of_a_withheld_run_writes_no_candidate(withheld, tmp_path):
    out = render_pdf(withheld, tmp_path / "r" / "report.pdf",
                     lean_source=Path(withheld.formal.artifact_path).read_text())
    assert out.is_file()
    assert MARK not in out.with_suffix(".tex").read_text()
    out2 = render_theorem_pdf(withheld, tmp_path / "r" / "theorem.pdf")
    assert out2.is_file() and MARK not in out2.with_suffix(".tex").read_text()


def test_published_view_does_not_mutate_the_run(withheld):
    path, stderr = withheld.formal.artifact_path, withheld.formal.stderr
    view = published_view(withheld)
    assert view is not withheld and view.formal is not withheld.formal
    assert view.formal.artifact_path == "[withheld]" and view.formal.stderr == ""
    assert withheld.formal.artifact_path == path and withheld.formal.stderr == stderr


# ---------------------------------------------------------------------------
# predictable_functional evidence
# ---------------------------------------------------------------------------
def _predictable_pass():
    from test_sampling_predictable import BUDGET, _functional, _law

    return evaluate_predictable_functional(_functional(2), _law(0)[0], budget=BUDGET)


def _damaged(result):
    # one exact failure the check must notice: a non-centred candidate
    return replace(result, representation=replace(result.representation, candidate_mean=F(1, 7)))


def _keys(node, out=None):
    out = set() if out is None else out
    if isinstance(node, dict):
        for key, value in node.items():
            out.add(key)
            _keys(value, out)
    elif isinstance(node, list):
        for value in node:
            _keys(value, out)
    return out


def test_predictable_pass_keeps_its_vectors():
    result = _predictable_pass()
    record = result.to_dict()
    assert record["status"] == "PASS"
    assert record["retained_derivative"] == list(map(str, result.retained_derivative))
    assert "retained_derivative_withheld" not in record
    assert record["representation"] == result.representation.to_dict()
    assert record["representation"]["candidate"] and record["representation"]["coefficients"]
    assert "candidate_withheld" not in _keys(record)
    assert record["components"][0]["experiment"]["trajectories"][0]["candidate"]


def test_predictable_fail_withholds_vectors_but_keeps_evidence():
    good = _predictable_pass()
    result = _damaged(good)
    assert not result.ok
    record = result.to_dict()
    assert record["status"] == "FAIL"
    assert record["verification_status"] == "NUMERICAL_CHECK_FAILED"
    rep = record["representation"]
    assert "candidate" not in rep and "coefficients" not in rep
    assert rep["candidate_mean"] == "1/7" and rep["pairing_residuals"] and rep["variance"]
    # With Gram and scores published, the target actions
    # determine the candidate exactly, so they are withheld too (by hash).
    assert "target_actions" not in rep
    assert rep["target_actions_withheld"]["status"] == "WITHHELD"
    assert len(rep["target_actions_withheld"]["sha256"]) == 64
    withheld = rep["candidate_withheld"]
    assert withheld["status"] == "WITHHELD" and withheld["reason_codes"] == ["NUMERICAL_FAIL"]
    assert withheld["candidate_sha256"] == result.representation.candidate_sha256
    # the hash identifies the vector (and a different vector hashes differently)
    shifted = replace(result.representation,
                      candidate=tuple(v + 1 for v in result.representation.candidate))
    assert shifted.candidate_sha256 != withheld["candidate_sha256"]
    # the composed candidate is sum_i partial_i * component_i: no component vector either
    assert record["partials"]
    for row in record["components"]:
        assert "coefficients" not in row["experiment"]
        assert all("candidate" not in t for t in row["experiment"]["trajectories"])
        assert row["experiment"]["candidate_withheld"]["status"] == "WITHHELD"
        assert all("target_action" not in basis for basis in row["experiment"]["basis"])
        assert row["experiment"]["basis_target_actions_withheld"]["status"] == "WITHHELD"
    # the retained derivative vector is withheld on FAIL too; hash and residuals stay
    assert "retained_derivative" not in record
    assert record["retained_derivative_withheld"]["status"] == "WITHHELD"
    assert len(record["retained_derivative_withheld"]["sha256"]) == 64
    assert record["retained_derivative_mean"] == "0"
    assert record["retained_derivative_pairing_residuals"]
    assert json.dumps(list(map(str, good.retained_derivative))) not in json.dumps(record)
    vector = good.representation.to_dict()["candidate"]
    assert len(set(vector)) > 1
    dumped = json.dumps(record)
    assert json.dumps(vector) not in dumped
    assert json.dumps(good.representation.to_dict()["coefficients"]) not in dumped


def test_public_request_does_not_return_a_failed_predictable_candidate(monkeypatch, tmp_path):
    from test_system_request import _predictable

    request = _predictable(2, 0)
    passed = system_request.solve_request(request, tmp_path / "pass", skip_formal=True)
    assert passed["status"] == "NUMERICALLY_VERIFIED_ONLY"
    assert passed["evidence"]["representation"]["candidate"]
    real = system_request.evaluate_predictable_functional
    monkeypatch.setattr(system_request, "evaluate_predictable_functional",
                        lambda *a, **k: _damaged(real(*a, **k)))
    failed = system_request.solve_request(request, tmp_path / "fail", skip_formal=True)
    assert failed["status"] == "NUMERICAL_VERIFICATION_FAILED"
    assert failed["evidence"]["status"] == "FAIL"
    rep = failed["evidence"]["representation"]
    assert "candidate" not in rep and "coefficients" not in rep
    assert rep["candidate_withheld"]["candidate_sha256"]
    assert json.dumps(passed["evidence"]["representation"]["candidate"]) not in json.dumps(failed)
    assert "retained_derivative" not in failed["evidence"]
    assert failed["evidence"]["retained_derivative_withheld"]["status"] == "WITHHELD"
    assert failed["formal"]["accepted"] is False
