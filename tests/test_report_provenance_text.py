"""Report prose that depends on what the run produced.

The provenance paragraph, the sampling-scope sentence and the numerical layer
are rendered from the result; these tests pin that a run without a certificate
is not described as if it had one, and that the text refers only to sections
the report contains.
"""
from __future__ import annotations

import hashlib

from autoeif.pipeline import Verdict, run
from autoeif.report import to_markdown
from autoeif.spec import ProblemSpec

MEAN_SPEC = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}


def _numerical_only():
    s = ProblemSpec.from_dict(MEAN_SPEC)
    s.validate()
    return run(s, skip_formal=True)


def test_a_run_without_a_certificate_describes_no_certificate():
    md = to_markdown(_numerical_only())
    assert "No certificate was produced on this run" in md
    for absent in ("scope table above", "`candidate_bound` below", "the one inside the Lean theorem",
                   "emitted into the certificate as a comment",
                   "Structural candidate binding elaborated outside the artifact"):
        assert absent not in md, absent
    assert "S0" not in md
    assert "this report does not establish sampling-design validity" in md


def test_an_unbound_certificate_points_at_sections_that_exist(tmp_path):
    from autoeif.formal.runner import LeanResult
    from autoeif.formal.scope import ProofScope

    r = _numerical_only()
    cert = tmp_path / "c.lean"
    cert.write_text("-- " + r.candidate_sha + "\n", encoding="utf-8")
    r.formal = LeanResult(status="VERIFIED", theorem="T", artifact_path=str(cert),
                          axioms=["propext"], candidate_bound=False,
                          certificate_sha=hashlib.sha256(cert.read_bytes()).hexdigest())
    r.proof_scope = ProofScope(
        symbolic_derivative_numeric_check="PASS", candidate_representation="PROVED",
        tangent_connection="STRUCTURAL", candidate_membership="PROVED", axiom_audit="PASS",
        functional_derivative_lean="NONE", lean_typechecked=True)
    r.verdict = Verdict.FORMALLY_VERIFIED
    md = to_markdown(r)
    assert "the candidate rows of the “Proof scope” table below are not claimed" in md
    assert "`candidate_bound: false` in report.json" in md
    provenance = md.index("`candidate_bound: false` in report.json")
    assert md.index("## Proof scope") > provenance
    assert "scripts/verify_bundle.sh" not in md


def test_an_unsupported_numerical_layer_prints_no_empty_fields():
    r = _numerical_only()
    r.numerical.status = "UNSUPPORTED"
    r.numerical.reason = "no exact evaluator"
    section = to_markdown(r).split("## Numerical verification 1")[1].split("## ")[0]
    assert "- Reason: no exact evaluator" in section
    for absent in ("- Paths:", "- Laws:", "- Step sizes:", "Directions checked"):
        assert absent not in section, absent
