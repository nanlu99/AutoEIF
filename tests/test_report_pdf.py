"""PDF certificate: content requirements and anti-forgery audit.

The PDF is the human-facing artifact, so it is the one most likely to be read
without checking anything else. It therefore must never assert
``FORMALLY_VERIFIED`` unless every link in the chain

    displayed formula → canonical candidate → compiled certificate → kernel result

can be re-checked at render time. These tests break each link in turn and
require a loud failure.
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest

from autoeif.formal.config import DEFAULT_CONFIG
from autoeif.pipeline import Verdict, run
from autoeif.report_pdf import (
    CertificateMismatch,
    audit_certificate,
    render_pdf,
    to_latex_document,
)
from autoeif.spec import ProblemSpec

lean_available = pytest.mark.skipif(
    not DEFAULT_CONFIG.available(),
    reason="Lean toolchain / prebuilt StatLean oleans not available here",
)
latex_available = pytest.mark.skipif(
    not (shutil.which("xelatex") or shutil.which("lualatex")),
    reason="no Unicode-capable LaTeX engine available here",
)

MEAN_SPEC = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}


def _verified(tmp_path):
    s = ProblemSpec.from_dict(MEAN_SPEC)
    s.validate()
    r = run(s, artifact_dir=tmp_path / "lean")
    assert r.verdict == Verdict.FORMALLY_VERIFIED, r.to_dict()
    return r


# ---------------------------------------------------------------------------
# Content requirements
# ---------------------------------------------------------------------------
@lean_available
def test_latex_document_contains_every_required_element(tmp_path):
    r = _verified(tmp_path)
    tex = to_latex_document(r, Path(r.formal.artifact_path).read_text())

    required = [
        r.verdict.replace("_", r"\_"),  # overall verdict (LaTeX-escaped)
        "Estimand",
        "Model",
        "Assumptions",                  # declared assumptions
        "Canonical form and provenance",
        r.candidate_sha,                # candidate provenance hash
        r.formal.certificate_sha,       # certificate hash
        "What was proved",              # headline theorem statement
        "Proof argument",               # human-readable sketch
        r.formal.theorem,
        r"\section{The proof",          # the proof itself
        "Axiom audit",
        "propext",                      # #print axioms result
        "sorryAx",                      # explicit no-sorry audit
        "numerical",                    # numerical diagnostics
        r.formal.statlean_rev,          # StatLean revision
        r.formal.lean_toolchain,        # Lean toolchain
        "Reproducing this certificate",
    ]
    missing = [x for x in required if x not in tex]
    assert not missing, f"PDF source missing required elements: {missing}"


@lean_available
def test_printed_proof_is_the_compiled_proof(tmp_path):
    """The proof body in the document must be the compiled artifact verbatim."""
    r = _verified(tmp_path)
    src = Path(r.formal.artifact_path).read_text()
    tex = to_latex_document(r, src)
    # A distinctive, unwrapped line from the certificate must appear as-is.
    for line in src.splitlines():
        if line.strip().startswith("theorem autoeif_certificate") and len(line) < 100:
            assert line in tex
            break


@lean_available
@latex_available
def test_render_pdf_produces_a_file(tmp_path):
    r = _verified(tmp_path)
    pdf = render_pdf(r, tmp_path / "report.pdf")
    assert pdf.is_file() and pdf.stat().st_size > 10_000
    assert pdf.read_bytes()[:4] == b"%PDF"


# ---------------------------------------------------------------------------
# Anti-forgery: each broken link must fail loudly
# ---------------------------------------------------------------------------
@lean_available
def test_audit_rejects_missing_lean_source(tmp_path):
    r = _verified(tmp_path)
    Path(r.formal.artifact_path).unlink()
    with pytest.raises(CertificateMismatch, match="missing"):
        audit_certificate(r, None)


@lean_available
def test_audit_rejects_stale_certificate(tmp_path):
    """Editing the artifact after compilation must invalidate the claim."""
    r = _verified(tmp_path)
    p = Path(r.formal.artifact_path)
    p.write_text(p.read_text() + "\n-- tampered\n")
    with pytest.raises(CertificateMismatch, match="stale"):
        audit_certificate(r, None)


@lean_available
def test_audit_rejects_candidate_hash_mismatch(tmp_path):
    r = _verified(tmp_path)
    r.candidate_sha = "0" * 64
    with pytest.raises(CertificateMismatch, match="candidate hash"):
        audit_certificate(r, None)


@lean_available
def test_audit_rejects_missing_axiom_record(tmp_path):
    r = _verified(tmp_path)
    r.formal.axioms = None
    with pytest.raises(CertificateMismatch, match="axiom audit"):
        audit_certificate(r, None)


@lean_available
def test_audit_rejects_sorryax(tmp_path):
    r = _verified(tmp_path)
    r.formal.axioms = ["propext", "sorryAx"]
    with pytest.raises(CertificateMismatch, match="sorryAx"):
        audit_certificate(r, None)


@lean_available
def test_audit_rejects_display_source_differing_from_compiled(tmp_path):
    """Displaying a cosmetically equivalent proof must be caught."""
    r = _verified(tmp_path)
    doctored = Path(r.formal.artifact_path).read_text().replace(
        "autoeif_certificate", "autoeif_certificate_pretty"
    )
    with pytest.raises(CertificateMismatch, match="differs from the compiled"):
        audit_certificate(r, doctored)


def test_audit_rejects_unverified_status(tmp_path):
    """A non-VERIFIED result can never be audited into a verified claim."""
    s = ProblemSpec.from_dict(MEAN_SPEC)
    s.validate()
    r = run(s, artifact_dir=tmp_path / "lean", skip_formal=True)
    r.verdict = Verdict.FORMALLY_VERIFIED  # forged verdict
    with pytest.raises(CertificateMismatch, match="formal status"):
        audit_certificate(r, None)


@lean_available
@latex_available
def test_render_pdf_refuses_to_typeset_a_forged_verified_claim(tmp_path):
    r = _verified(tmp_path)
    Path(r.formal.artifact_path).unlink()
    with pytest.raises(CertificateMismatch):
        render_pdf(r, tmp_path / "forged.pdf")
    assert not (tmp_path / "forged.pdf").exists()


# ---------------------------------------------------------------------------
# Honest rendering for non-verified verdicts
# ---------------------------------------------------------------------------
def test_unverified_report_renders_without_claiming_a_proof(tmp_path):
    """Cases with no formal route must still produce a report — an honest one."""
    s = ProblemSpec.from_dict(MEAN_SPEC)
    s.validate()
    r = run(s, artifact_dir=tmp_path / "lean", skip_formal=True)
    assert r.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY
    tex = to_latex_document(r, None)
    assert "NUMERICALLY\\_VERIFIED\\_ONLY" in tex or "NUMERICALLY_VERIFIED_ONLY" in tex
    assert "What was proved" not in tex
    assert r"\section{The proof" not in tex


@lean_available
def test_certificate_sha_is_recorded_and_matches_disk(tmp_path):
    r = _verified(tmp_path)
    p = Path(r.formal.artifact_path)
    assert r.formal.certificate_sha == hashlib.sha256(p.read_bytes()).hexdigest()
    assert r.formal.certificate_sha in r.to_dict()["formal_verification"][
        "certificate_sha256"
    ]


# ---------------------------------------------------------------------------
# Glyph coverage
# ---------------------------------------------------------------------------
def test_missing_character_log_lines_are_parsed_even_when_wrapped():
    from autoeif.report_pdf import missing_characters

    log = ("Missing character: There is no ω (U+03C9) in font [lmroman10-regular]:mapping=tex-t\n"
           "ext;!\nMissing character: There is no ₀ in font cmr10!\n"
           "Missing character: There is no ω (U+03C9) in font [lmroman10-regular]:mapping=tex-text;!\n")
    found = missing_characters(log)
    assert [c for c, _ in found] == ["ω", "₀"]


def test_every_non_ascii_character_of_the_report_gets_a_glyph_declaration():
    s = ProblemSpec.from_dict(MEAN_SPEC)
    s.validate()
    tex = to_latex_document(run(s, skip_formal=True))
    body = tex.split(r"\begin{document}", 1)[1]
    for c in {c for c in body if ord(c) > 127 and not c.isspace()}:
        assert r"\AEIFdeclare{%d}" % ord(c) in tex, (c, hex(ord(c)))


@latex_available
def test_a_character_no_font_has_fails_the_build_and_keeps_no_pdf(tmp_path):
    from autoeif.report_pdf import _ENGINES, PdfGlyphsMissing, _typeset, with_glyph_fallbacks
    from autoeif.theorem_pdf import _PREAMBLE

    engine = next(e for e in _ENGINES if shutil.which(e))
    good = with_glyph_fallbacks("\n".join([
        _PREAMBLE, r"\begin{document}",
        "T = L²₀(P), g ↦ ∫ h·g dP, (Z ω), ⟪h, g⟫, ↥, 𝕜, xᵐ, ℝ, ∂",
        r"\begin{Verbatim}", "∀ ω : Ω, ∫ ω, f ω ∂μ ≤ ⊤ ↥ ↵", r"\end{Verbatim}",
        r"\end{document}"]))
    (tmp_path / "good.tex").write_text(good, encoding="utf-8")
    assert _typeset(engine, tmp_path / "good.tex", tmp_path / "good.pdf", passes=1).is_file()

    # A Tibetan syllable: none of the fonts consulted has it.
    bad = with_glyph_fallbacks("\n".join([_PREAMBLE, r"\begin{document}", "\u0f00",
                                          r"\end{document}"]))
    (tmp_path / "bad.tex").write_text(bad, encoding="utf-8")
    with pytest.raises(PdfGlyphsMissing, match="U\\+0F00"):
        _typeset(engine, tmp_path / "bad.tex", tmp_path / "bad.pdf", passes=1)
    assert not (tmp_path / "bad.pdf").exists()
