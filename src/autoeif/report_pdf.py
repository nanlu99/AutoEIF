"""PDF certificate rendering — the report that actually contains the proof.

The Markdown report states *that* a candidate was certified. This one shows
*why*: the statement that was proved, the argument in ordinary mathematical
prose, and the complete generated Lean source that the kernel checked, together
with the axiom audit and everything needed to re-run the check independently.

Typeset with XeLaTeX because the Lean source is full of Unicode (``ℝ``, ``⟪⟫``,
``∫``, ``↥``, ``ᵐ``). The proof is reproduced *verbatim* — a certificate whose
printed proof differed from the compiled one would defeat the purpose.

Because this is the artifact most likely to be read on its own, it carries the
proof scope in full: the statement the kernel checked is never typeset as an
unqualified "the candidate is the EIF of the declared estimand" unless
``scope.certified_eif_relative_to_compiled_derivative`` says so, and every open
item gets its own section rather than a footnote.

The same rule applies one level lower. "What was proved" may not typeset a
statement at all when ``lean_typechecked`` is false: an artifact with no typed
witness has no known proposition, so printing
``φ ∈ L²₀(P), DΨ_P(g) = ⟪φ,g⟫ ∀g ∈ T, φ ∈ T`` beside it would be this document
asserting the very thing the kernel did not check.

What is proved where: ``docs/trust-model.md``. Ψ → DΨ is compiled by
the symbolic layer (and proved in Lean where the target-derivative certificate
is obtained) and the core certificate starts at the compiled derivative, so the
certified statement is always *relative to* that derivative and the
tangent-space specification. "What was proved" calls the derivative the
estimand's exactly when :func:`autoeif.report.target_derivative_certificate_obtained`
holds, the rule the Markdown report uses for its target-derivative sentence:
over the declared model for ``PROVED_DECLARED_MODEL``, and only along the path
class a statement-bound headline names otherwise.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from .formal.scope import SCOPE_CONTRACT_VERSION, ProofScope
from .pipeline import PipelineResult, Verdict
from .report import (
    LIMITS_HEADING,
    NO_LIMITS_TEXT,
    _verdict_gloss,
    resolve_scope,
    target_derivative_certificate_obtained,
    target_derivative_certificate_sentence,
)
from .withheld_view import is_withheld, published_view, withheld_note

__all__ = ["to_latex_document", "render_pdf", "PdfUnavailable",
           "CertificateMismatch", "audit_certificate"]


class PdfUnavailable(RuntimeError):
    """No suitable LaTeX engine is installed."""


class CertificateMismatch(RuntimeError):
    """The evidence for a ``FORMALLY_VERIFIED`` claim could not be substantiated.

    Raised rather than silently degrading the claim. A PDF that says "formally
    verified" while the certificate is missing, stale, or inconsistent with the
    candidate would be worse than no PDF at all, because it looks authoritative.
    """


def audit_certificate(result: PipelineResult, lean_source: Optional[str]) -> str:
    """Check that a ``FORMALLY_VERIFIED`` verdict is fully substantiated.

    Returns the verified Lean source. Raises :class:`CertificateMismatch` if any
    link in the chain candidate → certificate → kernel result is broken.
    """
    f = result.formal
    if f is None or getattr(f, "status", None) != "VERIFIED":
        raise CertificateMismatch(
            f"verdict is {result.verdict} but the formal status is "
            f"{getattr(f, 'status', 'ABSENT')}"
        )
    path = Path(getattr(f, "artifact_path", "") or "")
    if not path.is_file():
        raise CertificateMismatch(f"generated Lean artifact is missing: {path}")

    on_disk = path.read_text(encoding="utf-8")
    if lean_source is not None and lean_source != on_disk:
        raise CertificateMismatch(
            "the Lean source supplied for printing differs from the compiled "
            "artifact; a report must display the proof that was actually checked"
        )
    lean_source = on_disk

    recorded = getattr(f, "certificate_sha", "")
    if not recorded:
        raise CertificateMismatch("no certificate hash was recorded at compile time")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != recorded:
        raise CertificateMismatch(
            f"certificate is stale: file hashes to {actual[:16]}… but "
            f"{recorded[:16]}… was checked"
        )

    # NOTE ON WHAT THIS ESTABLISHES. The hash appears in the certificate as a
    # COMMENT, so the kernel never reads it and nothing in the audit compares
    # it against the checked term. Its absence is conclusive -- the certificate
    # carries no provenance at all -- while its presence only shows that this
    # file was emitted for this candidate. It is not a cryptographic binding of
    # the checked term; what binds structurally is the route-supplied
    # `candidate_binding`, which is per route and not visible here. The prose in
    # the document says so rather than letting this check imply more.
    if not result.candidate_sha or result.candidate_sha not in lean_source:
        raise CertificateMismatch(
            "the candidate hash does not appear in the certificate; the "
            "certificate records no provenance for the displayed formula"
        )

    if getattr(f, "axioms", None) is None:
        raise CertificateMismatch("axiom audit is missing")
    if any("sorryAx" in a for a in f.axioms):
        raise CertificateMismatch("certificate depends on sorryAx")
    for bad in ("sorry", "admit"):
        if re.search(rf"(?<![A-Za-z_]){bad}(?![A-Za-z_])", lean_source):
            raise CertificateMismatch(f"certificate contains `{bad}`")

    return lean_source


_ENGINES = ("xelatex", "lualatex")


class PdfGlyphsMissing(PdfUnavailable):
    """The engine reported characters that no selected font could print.

    A PDF that silently drops ``ω`` or ``∫`` misstates the formula it shows, so
    such a PDF is deleted and this is raised instead of returning it.
    """


#: Text fonts, first available wins: a system font name, then the same font by
#: file name (TeX Live's own copy), then GNU FreeFont. With none of them the
#: engine's default (Latin Modern) stays selected; the per-character fallbacks
#: below cover what it lacks.
_MAIN_FONTS = (
    ("DejaVu Serif", ""),
    ("DejaVuSerif.ttf", "BoldFont=DejaVuSerif-Bold.ttf,ItalicFont=DejaVuSerif-Italic.ttf,"
                        "BoldItalicFont=DejaVuSerif-BoldItalic.ttf"),
    ("FreeSerif.otf", "BoldFont=FreeSerifBold.otf,ItalicFont=FreeSerifItalic.otf,"
                      "BoldItalicFont=FreeSerifBoldItalic.otf"),
)
_MONO_FONTS = (
    ("DejaVu Sans Mono", ""),
    ("DejaVuSansMono.ttf", "BoldFont=DejaVuSansMono-Bold.ttf"),
    ("FreeMono.otf", "BoldFont=FreeMonoBold.otf"),
)
#: Fonts consulted, in order, for a single character the current font lacks
#: and that has no LaTeX rendering in :data:`_GLYPH_FALLBACK`. Latin Modern
#: Math ships with every TeX Live that has `fontspec`.
_FALLBACK_FONTS = ("DejaVu Sans", "DejaVuSans.ttf", "DejaVu Sans Mono", "FreeSerif.otf",
                   "latinmodern-math.otf")


def _font_chain(command: str, fonts, scale: str = "") -> str:
    """Nested ``\\IfFontExistsTF`` selecting the first available font."""
    tail = ""
    for name, options in reversed(fonts):
        opts = ",".join(o for o in (options, f"Scale={scale}" if scale else "") if o)
        select = command + "{" + name + "}" + (f"[{opts}]" if opts else "")
        tail = r"\IfFontExistsTF{" + name + "}{" + select + "}{" + tail + "}"
    return tail


def _font_setup(mono_scale: str) -> str:
    r"""Font selection plus the per-character fallback machinery.

    ``\AEIFdeclare{<code point>}{<LaTeX>}`` (emitted by
    :func:`with_glyph_fallbacks` for every non-ASCII character a document
    uses) makes that character active only when the main or the mono font
    lacks it. The active character prints, in order: the glyph of the current
    font; the LaTeX rendering given; the glyph of the first fallback font that
    has it; otherwise the raw glyph, which the engine then logs as a missing
    character (``\tracinglostchars``), and :func:`_typeset` refuses the PDF.
    """
    letters = "ABCDEFGH"
    fallback = []
    for i, name in enumerate(_FALLBACK_FONTS):
        cmd = r"\AEIFfb" + letters[i]
        fallback.append(r"\IfFontExistsTF{" + name + "}{\\newfontfamily" + cmd + "{" + name
                        + "}}{\\let" + cmd + r"\relax}")
    tries = "".join(r"\AEIFviafont\AEIFfb" + letters[i] + "{#1}"
                    for i in range(len(_FALLBACK_FONTS)))
    return "\n".join([
        "% Fonts: the first available of each list; see autoeif.report_pdf.",
        _font_chain(r"\setmainfont", _MAIN_FONTS),
        _font_chain(r"\setmonofont", _MONO_FONTS, mono_scale),
        *fallback,
        r"\tracinglostchars=1",
        r"\newif\ifAEIFdone",
        r"\newif\ifAEIFneed",
        r"\protected\def\AEIFviafont#1#2{\ifAEIFdone\else\begingroup#1%",
        r"  \iffontchar\font#2\relax\symbol{#2}\global\AEIFdonetrue\fi\endgroup\fi}",
        r"\protected\def\AEIFglyph#1#2{\global\AEIFdonefalse",
        r"  \iffontchar\font#1\relax\symbol{#1}\global\AEIFdonetrue\fi",
        r"  \ifAEIFdone\else\if\relax\detokenize{#2}\relax\else#2\global\AEIFdonetrue\fi\fi",
        "  " + tries + "%",
        r"  \ifAEIFdone\else\symbol{#1}\fi}",
        r"\protected\def\AEIFdeclare#1#2{\begingroup\global\AEIFneedfalse",
        r"  {\normalfont\iffontchar\font#1\relax\else\global\AEIFneedtrue\fi}%",
        r"  {\ttfamily\iffontchar\font#1\relax\else\global\AEIFneedtrue\fi}%",
        r"  \ifAEIFneed\global\catcode#1=\active\lccode`\~=#1\relax",
        r"    \lowercase{\endgroup\protected\gdef~}{\AEIFglyph{#1}{#2}}%",
        r"  \else\endgroup\fi}",
        "",
    ])


def _greek(names: str, start: int) -> dict:
    return {chr(start + i): r"\ensuremath{\%s}" % n
            for i, n in enumerate(names.split()) if n != "-"}


#: LaTeX renderings for characters a text font commonly lacks. Used only when
#: the current font has no glyph (see :func:`_font_setup`).
_GLYPH_FALLBACK: dict = {
    **{chr(0x2080 + d): r"\textsubscript{%d}" % d for d in range(10)},
    **{c: r"\textsuperscript{%d}" % d for d, c in enumerate("⁰¹²³⁴⁵⁶⁷⁸⁹")},
    "⁻": r"\textsuperscript{\ensuremath{-}}", "⁺": r"\textsuperscript{\ensuremath{+}}",
    "ᵐ": r"\textsuperscript{m}", "ᶜ": r"\textsuperscript{c}", "ᶠ": r"\textsuperscript{f}",
    "ᵢ": r"\textsubscript{i}", "ⱼ": r"\textsubscript{j}", "ₙ": r"\textsubscript{n}",
    "ₜ": r"\textsubscript{t}",
    **_greek("alpha beta gamma delta varepsilon zeta eta theta iota kappa lambda mu nu xi "
             "- pi rho - sigma tau upsilon varphi chi psi omega", 0x03B1),
    **_greek("- - Gamma Delta - - - Theta - - Lambda - - Xi - Pi - - Sigma - Upsilon Phi "
             "- Psi Omega", 0x0391),
    "ϕ": r"\ensuremath{\phi}", "ϵ": r"\ensuremath{\epsilon}",
    "→": r"\ensuremath{\to}", "←": r"\ensuremath{\leftarrow}", "↑": r"\ensuremath{\uparrow}",
    "↓": r"\ensuremath{\downarrow}", "↔": r"\ensuremath{\leftrightarrow}",
    "↦": r"\ensuremath{\mapsto}", "⇒": r"\ensuremath{\Rightarrow}",
    "⇔": r"\ensuremath{\Leftrightarrow}", "⟶": r"\ensuremath{\longrightarrow}",
    "∀": r"\ensuremath{\forall}", "∃": r"\ensuremath{\exists}", "∂": r"\ensuremath{\partial}",
    "∇": r"\ensuremath{\nabla}", "∈": r"\ensuremath{\in}", "∉": r"\ensuremath{\notin}",
    "−": r"\ensuremath{-}", "∞": r"\ensuremath{\infty}", "∧": r"\ensuremath{\wedge}",
    "∨": r"\ensuremath{\vee}", "¬": r"\ensuremath{\neg}", "∫": r"\ensuremath{\int}",
    "∑": r"\ensuremath{\sum}", "∏": r"\ensuremath{\prod}", "√": r"\ensuremath{\surd}",
    "≠": r"\ensuremath{\neq}", "≡": r"\ensuremath{\equiv}", "≈": r"\ensuremath{\approx}",
    "≤": r"\ensuremath{\leq}", "≥": r"\ensuremath{\geq}", "≪": r"\ensuremath{\ll}",
    "≫": r"\ensuremath{\gg}", "⊤": r"\ensuremath{\top}", "⊥": r"\ensuremath{\bot}",
    "⟂": r"\ensuremath{\perp}", "⊆": r"\ensuremath{\subseteq}", "⊂": r"\ensuremath{\subset}",
    "∪": r"\ensuremath{\cup}", "∩": r"\ensuremath{\cap}", "∘": r"\ensuremath{\circ}",
    "×": r"\ensuremath{\times}", "·": r"\ensuremath{\cdot}", "±": r"\ensuremath{\pm}",
    "⟨": r"\ensuremath{\langle}", "⟩": r"\ensuremath{\rangle}",
    "⟪": r"\ensuremath{\langle\!\langle}", "⟫": r"\ensuremath{\rangle\!\rangle}",
    "‖": r"\ensuremath{\|}", "ℝ": r"\ensuremath{\mathbb{R}}", "ℕ": r"\ensuremath{\mathbb{N}}",
    "ℤ": r"\ensuremath{\mathbb{Z}}", "ℚ": r"\ensuremath{\mathbb{Q}}",
    "ℂ": r"\ensuremath{\mathbb{C}}", "𝕜": r"\ensuremath{\Bbbk}", "•": r"\textbullet{}",
    "§": r"\S{}",
}


def with_glyph_fallbacks(document: str) -> str:
    r"""Insert a ``\AEIFdeclare`` line for every non-ASCII character used.

    Derived from the document itself, so a character introduced anywhere in
    the emitted text (prose, estimand, Lean source) is covered without a list
    to keep in step. Inserted before ``\begin{document}``.
    """
    marker = r"\begin{document}"
    head, sep, body = document.partition(marker)
    if not sep:
        return document
    chars = sorted({c for c in body if ord(c) > 127 and not c.isspace()})
    if not chars:
        return document
    lines = [r"\AtBeginDocument{%"]
    lines += [r"\AEIFdeclare{%d}{%s}%%" % (ord(c), _GLYPH_FALLBACK.get(c, "")) for c in chars]
    lines.append("}")
    return head + "\n".join(lines) + "\n" + sep + body


#: ``Missing character: There is no ω (U+03C9) in font [lmroman10-regular]...!``
_MISSING_RE = re.compile(
    r"Missing character: There is no (.+?) (?:\(U\+[0-9A-Fa-f]+\) )?in font (.+?)!")


def missing_characters(log_text: str) -> list:
    """``(character, font)`` pairs the engine logged as missing, in order, unique."""
    # The log wraps long lines, so a message can be split across two of them.
    flat = log_text.replace("\n", "")
    seen: list = []
    for m in _MISSING_RE.finditer(flat):
        pair = (m.group(1), m.group(2))
        if pair not in seen:
            seen.append(pair)
    return seen


def _typeset(engine: str, tex_path: Path, out_path: Path, passes: int = 2) -> Path:
    """Run ``engine`` on ``tex_path``; return the PDF, or raise.

    A PDF left by an earlier run is removed first, so a failed run cannot hand
    back a stale document. A PDF the engine produced while dropping characters
    is removed too, and :class:`PdfGlyphsMissing` names them.
    """
    pdf = out_path.with_suffix(".pdf")
    log = out_path.with_suffix(".log")
    for stale in (pdf, log):
        if stale.exists():
            stale.unlink()
    proc = None
    for _ in range(passes):
        proc = subprocess.run(
            [engine, "-interaction=nonstopmode", "-halt-on-error",
             "-output-directory", str(out_path.parent), str(tex_path)],
            capture_output=True, text=True, timeout=600,
        )
    log_text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    for ext in (".aux", ".log", ".out"):
        q = out_path.with_suffix(ext)
        if q.exists():
            q.unlink()
    if not pdf.is_file():
        tail = ((proc.stdout if proc else "") or "")[-3000:]
        raise PdfUnavailable(f"{engine} did not produce a PDF:\n{tail}")
    missing = missing_characters(log_text)
    if missing:
        pdf.unlink()
        listed = "; ".join(f"{c!r} (U+{ord(c[0]):04X}) in {font}" for c, font in missing[:20])
        raise PdfGlyphsMissing(
            f"{engine} could not print {len(missing)} character(s), so no PDF was kept: "
            f"{listed}. Install a font that has them (DejaVu Serif and DejaVu Sans Mono "
            f"cover the characters AutoEIF emits) or add a LaTeX rendering to "
            f"autoeif.report_pdf._GLYPH_FALLBACK.")
    return pdf

_VERDICT_COLOUR = {
    Verdict.FORMALLY_VERIFIED: "verifiedgreen",
    Verdict.NUMERICALLY_VERIFIED_ONLY: "cautionorange",
    Verdict.FORMAL_VERIFICATION_UNSUPPORTED: "cautionorange",
    Verdict.NUMERICAL_VERIFICATION_FAILED: "failred",
    Verdict.FORMAL_PROOF_FAILED: "failred",
    # Orange, not red: an unfinished Lean run produced no answer at all, which
    # is not a verdict against the candidate. Orange is the colour for a
    # non-answer that is not a refutation. (REQUIRED_CHECKS_INCOMPLETE below
    # is red for a different reason: no answer is released.)
    Verdict.FORMAL_VERIFICATION_NOT_COMPLETED: "cautionorange",
    Verdict.DERIVATION_FAILED: "failred",
    Verdict.INCONSISTENT_VERIFICATION_RESULTS: "failred",
    # An answer about the target (red), and a fault that answered nothing.
    Verdict.NOT_IDENTIFIED: "failred",
    Verdict.WITNESS_REPLAY_FAILED: "failred",
    # Output gate: red, because no answer is released and a consumer must not
    # read the run as a pass. It is a non-pass, not a refutation: the candidate
    # is withheld and the gloss says the checks were incomplete.
    Verdict.REQUIRED_CHECKS_INCOMPLETE: "failred",
}


def _tex_escape(s: str) -> str:
    """Escape text destined for LaTeX prose (not verbatim blocks)."""
    repl = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(c, c) for c in s)


#: Symbols the prose fonts may not carry, mapped to real maths rather than being
#: dropped silently by XeLaTeX. Longest phrases first. The scope prose is used
#: verbatim by every interface, so it must stay legible here too.
_TEX_UNICODE = (
    ("\u27eah,\u00b7\u27eb", r"$\langle h,\cdot\rangle$"),
    ("\u27eah, \u00b7\u27eb", r"$\langle h,\cdot\rangle$"),
    ("L\u00b2\u2080(P)", r"$L^2_0(P)$"),
    ("\u03c6 \u2208 T", r"$\varphi \in T$"),
    ("d\u03c8", r"$d\psi$"),
    ("d\u03a8", r"$d\Psi$"),
    ("\u03a8", r"$\Psi$"),
    ("\u03c8", r"$\psi$"),
    ("\u03c6", r"$\varphi$"),
    ("\u03c0", r"$\pi$"),
    ("\u2208", r"$\in$"),
    ("\u00b7", r"$\cdot$"),
    ("\u27ea", r"$\langle$"),
    ("\u27eb", r"$\rangle$"),
)


def _tex_identifier(s: str) -> str:
    r"""``s`` in typewriter type, breakable after each underscore.

    Scope identifiers such as ``PROVED_BOUNDED_SCORE_PATH_CLASS`` are longer
    than a table column; typewriter type does not hyphenate, so without a
    break point they run into the next column.
    """
    return r"\texttt{" + _breakable_underscores(_tex_escape(s)) + "}"


def _breakable_underscores(escaped: str) -> str:
    return escaped.replace(r"\_", r"\_\allowbreak{}")


#: Markdown code spans, strong and emphasis in the shared prose. A delimiter
#: opens only after the start, a space or an opening bracket or quote, and
#: closes only before the end, a space or punctuation, so the ``*`` and ``**``
#: of a printed product or power (``f(X)*g(X)``, ``Y**2``) are left alone.
_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")
_OPENS = r"(?:^|(?<=[\s(\[\"'\u201c\u2018]))"
_CLOSES = r"(?=$|[\s.,;:!?)\]\"'\u201d\u2019])"
_STRONG_RE = re.compile(_OPENS + r"\*\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*\*" + _CLOSES)
_EMPH_RE = re.compile(_OPENS + r"\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*" + _CLOSES)


def _tex_unicode(out: str) -> str:
    for src, dst in _TEX_UNICODE:
        out = out.replace(src, dst)
    return out


def _tex_prose(s: str) -> str:
    r"""Escape LaTeX specials, convert Markdown markup, repair missing symbols.

    The text is escaped first, so the markup conversion only ever wraps
    already-escaped text: a code span becomes ``\texttt``, ``**x**``
    ``\textbf``, ``*x*`` ``\emph``. Emphasis is converted before the symbol
    repair introduces any ``$...$``, so it cannot reach into mathematics, and
    never inside a code span. None of the mapped symbols is a LaTeX special,
    so the passes cannot interfere.
    """
    out = []
    pieces = _CODE_SPAN_RE.split(_tex_escape(s))
    for i, piece in enumerate(pieces):
        if i % 2:   # the inside of a code span
            out.append(r"\texttt{" + _breakable_underscores(_tex_unicode(piece)) + "}")
            continue
        piece = _STRONG_RE.sub(r"\\textbf{\1}", piece)
        piece = _EMPH_RE.sub(r"\\emph{\1}", piece)
        out.append(_tex_unicode(piece))
    return "".join(out)


_WRAP_MARK = "\u21b5"  #↵ — marks a break inserted purely for the page width


def _soft_wrap(s: str, width: int = 104) -> str:
    """Hard-wrap over-long lines so nothing runs off the page.

    ``fvextra`` (which provides ``breaklines``) is not guaranteed to be
    installed, so wrapping is done here. Generated Lean routinely exceeds 250
    columns. Inserted breaks are flagged with ``↵`` and the document says so, so
    a reader is never misled into thinking a wrapped line is the real source —
    the authoritative text is the ``.lean`` artifact, whose path is printed.
    """
    out = []
    for line in s.replace("\r", "").split("\n"):
        if len(line) <= width:
            out.append(line)
            continue
        indent = " " * (len(line) - len(line.lstrip()) + 4)
        while len(line) > width:
            out.append(line[:width] + " " + _WRAP_MARK)
            line = indent + line[width:]
        out.append(line)
    return "\n".join(out)


def _verbatim(s: str, wrap: bool = True) -> str:
    """Emit source in a verbatim block sized to fit the page."""
    body = _soft_wrap(s) if wrap else s.replace("\r", "")
    return "\\begin{Verbatim}[fontsize=\\footnotesize]\n" + body + "\n\\end{Verbatim}"


def _scope_section(scope: ProofScope) -> list[str]:
    """Typeset the proof scope: the headline, the chain, and the gaps.

    The gaps get their own subsection and are never compressed into a
    parenthetical. A reader who stops after this page must still know which
    links the kernel did not close.
    """
    parts: list[str] = []
    parts.append(
        r"\section{Proof scope: what this certificate does and does not "
        r"establish}"
    )
    parts.append(r"\noindent\textbf{" + _tex_prose(scope.headline()) + r"}")
    parts.append(
        r"\vspace{4pt}\noindent Proof-scope contract version \texttt{" +
        str(SCOPE_CONTRACT_VERSION) + r"}. Certified EIF relative to the "
        r"compiled derivative: \textbf{" +
        ("yes" if scope.certified_eif_relative_to_compiled_derivative else "no") +
        r"}. " + (("Certified EIF relative to the estimand-template derivative (no "
                   "compiled derivative exists on this route): \\textbf{" +
                   ("yes" if scope.certified_eif_relative_to_estimand_template else "no")
                   + "}. ")
                  if scope.retained_derivative_binding == "ESTIMAND_TEMPLATE_BY_DESIGN"
                  else "") +
        r"Lean evidence for $\Psi \to D\Psi$ (\texttt{functional\_derivative\_lean}; "
        r"the target-derivative proof is requested by default in the CLI and not "
        r"required for the verdict): \texttt{" +
        _tex_escape(scope.functional_derivative_lean) + r"}. " +
        _tex_prose(target_derivative_certificate_sentence(scope))
    )
    parts.append(r"\vspace{4pt}")
    # A longtable, so the table breaks across pages instead of running into
    # the footer; ragged-right columns and breakable identifiers, so no cell
    # runs into the next one.
    column = r">{\raggedright\arraybackslash}p{%s\textwidth}"
    parts.append(r"{\small")
    parts.append(r"\begin{longtable}{@{}" + column % "0.27" + column % "0.21" +
                 column % "0.46" + r"@{}}")
    parts.append(
        r"\textbf{Dimension} & \textbf{State} & "
        r"\textbf{What that means} \\ \hline \endhead"
    )
    for name, value, prose in scope.explain():
        parts.append(
            _tex_identifier(name) + r" & " + _tex_identifier(value) + r" & " +
            _tex_prose(prose) + r" \\[3pt]"
        )
    parts.append(r"\end{longtable}")
    parts.append(r"}")

    parts.append(r"\subsection*{" + _tex_escape(LIMITS_HEADING) + "}")
    undischarged = scope.undischarged()
    if undischarged:
        parts.append(r"\begin{itemize}\setlength\itemsep{1pt}")
        for item in undischarged:
            parts.append(r"\item " + _tex_prose(item))
        parts.append(r"\end{itemize}")
        parts.append(
            r"\noindent A gap in the \emph{formal} argument is not a gap in "
            r"the numerical evidence: an item listed here may still be "
            r"supported by the numerical layers, which can refute but never "
            r"prove. A target-derivative certificate that was not obtained is "
            r"not a gap in the core certificate --- see "
            r"\texttt{docs/trust-model.md}."
        )
    else:
        parts.append(
            r"\noindent " + _tex_escape(NO_LIMITS_TEXT) + r" The headline theorem is bound to its "
            r"declared statement by a kernel-checked typed witness, the axiom "
            r"audit passed, the independent numerical check failed to refute, "
            r"Lean proved both the representation on $T$ and "
            r"$\varphi \in T$ against a tangent space connected to the model "
            r"by a theorem, and Lean additionally proved the "
            r"$\Psi \to D\Psi$ step over the declared model."
        )
    if scope.notes:
        parts.append(r"\subsection*{Route notes}")
        parts.append(r"\begin{itemize}\setlength\itemsep{1pt}")
        for note in scope.notes:
            parts.append(r"\item " + _tex_prose(note))
        parts.append(r"\end{itemize}")
        parts.append(
            r"\noindent Notes are explanatory only; nothing reads them to "
            r"decide anything, so no wording here can upgrade a claim."
        )
    parts.append(
        r"\vspace{4pt}\noindent The dimensions are independent --- a membership "
        r"proof says nothing about the representation, and a declared tangent "
        r"space is an input rather than a theorem --- so they are never "
        r"collapsed into a single score. Two of them are not links in the "
        r"argument at all: \texttt{symbolic\_derivative} states how "
        r"$D\Psi$ was produced ($\Psi \to D\Psi$ is compiled, not proved in the core "
        r"certificate; \texttt{functional\_derivative\_lean} records an end-to-end "
        r"proof where one was obtained; see \texttt{docs/trust-model.md}), and \texttt{lean\_typechecked} is the "
        r"precondition for every Lean row, since without a kernel-checked "
        r"typed witness the artifact merely compiled and nothing says which "
        r"proposition it proved."
    )
    return parts


def _layer_notes(layer) -> list[str]:
    """Warnings, contradictions and (for a layer that ran) the reason."""
    parts: list[str] = []
    for title, items in (("Warnings", list(layer.warnings or [])),
                         ("Contradictions", list(layer.failures or [])[:10])):
        if items:
            parts.append(r"\paragraph{" + title + r"}")
            parts.append(r"\begin{itemize}\setlength\itemsep{1pt}")
            for x in items:
                parts.append(r"\item " + _tex_prose(str(x)))
            parts.append(r"\end{itemize}")
    if layer.reason and layer.status != "UNSUPPORTED":
        parts.append(r"\noindent\textbf{Reason.} " + _tex_prose(layer.reason))
    return parts


def _numerical_discrete_section(n) -> list[str]:
    """The exact (discrete) layer, with the content of the Markdown report.

    A layer that did not apply checked nothing: its path, law and error fields
    are empty or zero, so only its status and reason are printed."""
    parts = [r"\subsection*{Discrete layer (exact)}"]
    if n is None:
        parts.append(r"\noindent Not run.")
        return parts
    parts.append(r"\begin{description}\setlength\itemsep{1pt}")
    parts.append(r"\item[Status] \texttt{" + _tex_escape(n.status) + r"}")
    if n.status == "UNSUPPORTED":
        parts.append(r"\item[Reason] " + _tex_prose(n.reason or "(not recorded)"))
    else:
        parts.append(r"\item[Perturbation paths] " + _tex_escape(", ".join(n.paths)))
        parts.append(r"\item[Laws] " + _tex_escape(", ".join(n.laws)))
        parts.append(r"\item[Step sizes] " + _tex_escape(", ".join(n.step_sizes)))
        parts.append(r"\item[Directions checked] " + str(n.n_directions))
        parts.append(r"\item[Exact rational arithmetic] " + str(n.exact_arithmetic))
        parts.append(r"\item[{$\max |E_P[\varphi]|$}] " + f"{n.max_mean_zero_error:.3e}")
        parts.append(r"\item[$\max |d\Psi/dt - \varphi|$] " +
                     f"{n.max_derivative_error:.3e}")
        parts.append(r"\item[Max relative error] " + f"{n.max_relative_error:.3e}")
        parts.append(r"\item[Convergence] " + ("ok" if n.converged else "NOT CONVERGENT"))
    parts.append(r"\end{description}")
    parts.extend(_layer_notes(n))
    parts.append(
        r"\noindent This layer can only refute, never prove. It is written "
        r"directly against the typed specification and shares no code with "
        r"the symbolic derivation, so a derivation bug shows up as "
        r"disagreement rather than being reproduced on both sides."
    )
    return parts


def _numerical_continuous_section(c) -> list[str]:
    """The continuous (floating-point) layer, with the content of the Markdown report."""
    parts = [r"\subsection*{Continuous layer (floating-point)}"]
    if c is None:
        parts.append(r"\noindent Not run.")
        return parts
    parts.append(r"\begin{description}\setlength\itemsep{1pt}")
    parts.append(r"\item[Status] \texttt{" + _tex_escape(c.status) + r"}")
    if c.status == "UNSUPPORTED":
        parts.append(r"\item[Reason] " + _tex_prose(c.reason or "(not recorded)"))
    else:
        parts.append(r"\item[Perturbation paths] " + _tex_escape(", ".join(c.paths)))
        parts.append(r"\item[Reference laws] " + _tex_escape(", ".join(c.laws)))
        parts.append(r"\item[Step sizes] " + _tex_escape(", ".join(c.step_sizes)))
        parts.append(r"\item[Score directions $\times$ paths checked] " +
                     str(c.n_directions))
        parts.append(r"\item[Quadrature] tensor Gauss--Legendre, " +
                     _tex_escape(" / ".join(str(k) for k in c.quadrature_nodes)) +
                     r" nodes per axis")
        parts.append(r"\item[{$\max |\mathrm{mass} - 1|$}] " + f"{c.max_mass_error:.3e}")
        parts.append(r"\item[{$\max$ $\Psi$ drift between node counts}] " +
                     f"{c.max_quadrature_drift:.3e}")
        parts.append(r"\item[{$\max |E_P[\varphi]|$}] " + f"{c.max_mean_zero_error:.3e}")
        parts.append(r"\item[{$\max |d\Psi/dt - \int\varphi\,s\,dP|$}] " +
                     f"{c.max_derivative_error:.3e}")
        parts.append(r"\item[Max relative error] " + f"{c.max_relative_error:.3e}")
        parts.append(r"\item[Inadmissible (off-model) perturbations skipped] " +
                     str(c.n_invalid_paths))
        parts.append(r"\item[Exact arithmetic] " + str(c.exact_arithmetic))
        parts.append(r"\item[Convergence] " + ("ok" if c.converged else "NOT CONVERGENT"))
    parts.append(r"\end{description}")
    if c.status != "UNSUPPORTED" and c.roundoff_limited:
        parts.append(r"\noindent Some directions reached the floating-point noise "
                     r"floor; their errors are small, not zero.")
    parts.extend(_layer_notes(c))
    parts.append(
        r"\noindent On a model dominated by Lebesgue measure the point-mass path "
        r"of the discrete layer leaves the model, so this layer perturbs along "
        r"model-valid density paths, $dP_t/dP = 1 + t s$ and "
        r"$dP_t/dP = e^{ts}/E[e^{ts}]$, and tests "
        r"$d\Psi/dt|_0 = \int \varphi\, s\, dP$. It is floating-point, so it "
        r"reports diagnostics rather than exact zeros, and it does not report "
        r"PASS when the quadrature cannot be shown to have converged."
    )
    return parts


def _adjudication_section(result: PipelineResult) -> list[str]:
    """The identification adjudication and the open conditions.

    Rendered from the record :func:`autoeif.pipeline.run` attached, with the
    content of the Markdown report; empty for a result that carries none.
    """
    adj = getattr(result, "adjudication", None) or {}
    if not adj:
        return []
    parts = [r"\section{Identification adjudication}"]
    parts.append(r"\noindent Decided from the target and the declared model "
                 r"before any candidate was derived.")
    parts.append(r"\begin{description}\setlength\itemsep{1pt}")
    parts.append(r"\item[Adjudication] \texttt{" + _tex_escape(str(adj.get("verdict"))) +
                 r"}; identification \texttt{" +
                 _tex_escape(str(adj.get("identification"))) +
                 r"}; search complete \texttt{" +
                 _tex_escape(str(adj.get("search_complete"))) + r"}")
    if adj.get("structural_reason"):
        parts.append(r"\item[Reason] " + _tex_prose(str(adj["structural_reason"])))
    witness = adj.get("witness") or {}
    if witness:
        replay = (adj.get("controls") or {}).get("replay") or {}
        parts.append(
            r"\item[Witness replay] \texttt{" +
            ("PASSED" if replay.get("ok") else "FAILED") + r"}" +
            (" (" + _tex_prose(str(replay["reason"])) + ")" if replay.get("reason") else "") +
            r", recomputed with the target evaluator, the observation mechanism "
            r"and exact model membership")
        parts.append(r"\item[Witness SHA-256] \texttt{" +
                     _tex_escape(str(adj.get("witness_sha256"))) +
                     r"}, bound to request \texttt{" +
                     _tex_escape(str(adj.get("request_sha256"))) + r"}")
        if adj.get("theorem_reference"):
            parts.append(r"\item[Theorem] " + _tex_prose(str(adj["theorem_reference"])))
    parts.append(r"\end{description}")
    if witness:
        parts.append(_verbatim(json.dumps(witness, indent=2, sort_keys=True,
                                          ensure_ascii=False)))
    parts.append(r"\subsection*{Open conditions (recorded, not discharged)}")
    conditions = list(getattr(result, "open_conditions", None) or [])
    if conditions:
        parts.append(r"\begin{itemize}\setlength\itemsep{1pt}")
        for condition in conditions:
            parts.append(r"\item \texttt{[" + _tex_escape(str(condition.get("kind"))) +
                         r"]} " + _tex_prose(str(condition.get("statement"))))
        parts.append(r"\end{itemize}")
    else:
        parts.append(r"\noindent No quotient denominator, positivity or identification "
                     r"condition was found in the target, the derivation or the "
                     r"checked candidate.")
    return parts


def to_latex_document(result: PipelineResult, lean_source: Optional[str] = None) -> str:
    """Render a full verification certificate as a standalone LaTeX document."""
    # Output gate: a withheld run prints no Lean source, whoever supplied
    # it, and no artifact path; the candidate section carries a note instead.
    withheld = is_withheld(result)
    if withheld:
        result = published_view(result)
        lean_source = None
    s = result.spec
    colour = _VERDICT_COLOUR.get(result.verdict, "failred")
    n = result.numerical
    f = result.formal
    # Resolved before anything is typeset: a certificate with no scope must
    # stop the document, not produce an unqualified one.
    scope = resolve_scope(result)

    route_note = ""
    if getattr(f, "status", None) == "VERIFIED" and result.route:
        route_note = _PROOF_SKETCHES.get(result.route, "")

    parts: list[str] = []
    parts.append(_PREAMBLE)
    parts.append(r"\begin{document}")

    # ---- title block ----------------------------------------------------
    parts.append(r"\begin{center}")
    parts.append(r"{\LARGE\bfseries AutoEIF verification certificate}\\[4pt]")
    parts.append(r"{\large " + _tex_escape(s.estimand.describe()) + r"}\\[10pt]")
    parts.append(
        r"\colorbox{" + colour + r"}{\parbox{0.92\textwidth}{\centering\vspace{3pt}"
        r"{\bfseries\color{white}\Large " + _tex_escape(result.verdict) +
        r"}\vspace{3pt}}}"
    )
    parts.append(r"\end{center}")
    parts.append(r"\vspace{4pt}")
    parts.append(r"\noindent\emph{" + _tex_prose(_verdict_gloss(result)) + r"}")
    if scope is not None:
        # The claim on the cover comes from the scope, never from the verdict,
        # so the headline and the breakdown cannot disagree.
        parts.append(r"\par\vspace{6pt}")
        parts.append(
            r"\noindent\textbf{What this certificate establishes:} " +
            _tex_prose(scope.headline()) +
            r" The link-by-link breakdown, including what it does \emph{not} "
            r"establish, is in \S`Proof scope'."
        )
    from .target_derivative_request import rendered_record, tex_text

    target_request = rendered_record(result)
    if target_request:
        # Only for a run that requested the target-derivative proof,
        # and not for a verdict decided before any candidate existed.
        parts.append(r"\par\vspace{6pt}")
        parts.append(tex_text(target_request, _tex_prose))
    parts.append(r"\par\vspace{8pt}")
    parts.append(
        r"\noindent\textbf{AutoEIF proposes; it does not certify itself.} "
        r"The symbolic engine derives the candidate below, an independent "
        r"numerical verifier tries to falsify it, and only the Lean kernel, "
        r"checking against StatLean, may issue \texttt{FORMALLY\_VERIFIED}."
    )

    # ---- problem --------------------------------------------------------
    parts.append(r"\section{Problem}")
    parts.append(r"\begin{description}")
    parts.append(r"\item[Estimand] " + _tex_escape(s.estimand.describe()))
    parts.append(r"\item[Model] " + _tex_escape(s.model.describe()))
    parts.append(r"\end{description}")
    if result.assumptions:
        parts.append(r"\subsection*{Assumptions carried by the certificate}")
        parts.append(r"\begin{itemize}\setlength\itemsep{1pt}")
        for a in result.assumptions:
            parts.append(r"\item " + _tex_prose(str(a)))
        parts.append(r"\end{itemize}")
        parts.append(
            r"\noindent These are model and regularity conditions. None of them "
            r"asserts that the candidate is correct --- that is what is proved."
        )
    parts.extend(_adjudication_section(result))

    # ---- derived EIF ----------------------------------------------------
    parts.append(r"\section{Derived efficient influence function}")
    if withheld:
        parts.append(r"\noindent\textbf{" + _tex_escape(withheld_note(result)) + r"}")
        parts.append(r"\noindent\textbf{Candidate SHA-256 (identity only):} \texttt{" +
                     _tex_escape(result.candidate_sha or "(none)") + r"}")
    elif result.candidate_latex:
        parts.append(r"\begin{equation*}")
        parts.append(r"\varphi(O) \;=\; " + result.candidate_latex)
        parts.append(r"\end{equation*}")
    if not withheld:
        parts.append(r"\subsection*{Canonical form and provenance}")
        has_certificate = bool(f is not None and (getattr(f, "artifact_path", "")
                                                  or getattr(f, "certificate_sha", "")))
        parts.append(
            r"\noindent The candidate is canonicalised into a closed typed IR. The "
            + (r"expression displayed here, the one stress-tested numerically, and "
               r"the one appearing in the Lean theorem are all" if has_certificate
               else r"expression displayed here and the one stress-tested "
                    r"numerically are both")
            + r" rendered from this single node in one run, and the hash below "
            r"names it."
        )
        if not has_certificate:
            parts.append(r"\noindent No Lean certificate was produced on this run; "
                         r"the hash below identifies the candidate.")
        elif getattr(f, "candidate_bound", False):
            parts.append(
                r"\noindent\textbf{The hash is provenance; a structural binding "
                r"ties the term.} The hash is emitted into the certificate as a "
                r"\emph{comment}, so the kernel never reads it. On this run the "
                r"audit also elaborated, outside the artifact, the equation "
                r"tying the certificate's \texttt{candidate} to the IR below and "
                r"proved it by \texttt{rfl} (\texttt{candidate\_bound}), so a "
                r"code-generation fault that emitted a different definition "
                r"under the same comment would have failed that elaboration."
            )
        else:
            parts.append(
                r"\noindent\textbf{The hash is provenance, not a binding of the "
                r"checked term.} It is emitted into the certificate as a "
                r"\emph{comment}, so the kernel never reads it, and on this run "
                r"no equation tying the certificate's \texttt{candidate} to the "
                r"IR below was elaborated (\texttt{candidate\_bound} is false). "
                r"Its absence would be conclusive --- a certificate with no "
                r"provenance block is refused --- but its presence says only that "
                r"this file was emitted for this candidate. A code-generation "
                r"fault that emitted a different definition while keeping the "
                r"comment would satisfy every hash check in this document; the "
                r"numerical section, or reading the Lean source, is what would "
                r"catch it."
            )
        parts.append(_verbatim(result.candidate_ir or "(none)"))
        parts.append(r"\noindent\textbf{Candidate SHA-256:} \texttt{" +
                     _tex_escape(result.candidate_sha or "(none)") + r"}")

    # ---- what was proved ------------------------------------------------
    if f is not None and getattr(f, "status", None) != "VERIFIED":
        parts.append(r"\section{Formal verification diagnostics}")
        parts.append(r"\begin{description}")
        if result.verdict == Verdict.FORMAL_VERIFICATION_NOT_COMPLETED:
            parts.append(r"\item[Status] \texttt{" + _tex_escape(f.status) +
                         r"} --- the runner's fail-closed default for an "
                         r"unfinished run. No proof rejection is established.")
            parts.append(r"\item[The run did not complete] \texttt{" +
                         _tex_escape(result.formal_not_completed_reason or
                                     "(not recorded)") + r"}")
            parts.append(r"\item[What stopped it] " + _tex_escape(
                (result.formal_not_completed_detail or "").strip() or "(not recorded)"))
            if f.returncode is not None:
                parts.append(r"\item[Process exit status] \texttt{" +
                             _tex_escape(str(f.returncode)) + r"}")
        else:
            parts.append(r"\item[Status] \texttt{" + _tex_escape(f.status) + r"}")
            if f.reason:
                parts.append(r"\item[Reason] " + _tex_escape(f.reason))
        parts.append(r"\end{description}")

    unbound = (scope is not None
               and not scope.lean_typechecked
               and f is not None and getattr(f, "status", None) == "VERIFIED")
    if unbound:
        # No typed witness ⟹ no known proposition. Typesetting the
        # `IsEfficientInfluenceFunction` shape here would be this document
        # supplying the binding the kernel did not check.
        parts.append(r"\section{What was proved}")
        parts.append(
            r"\noindent\textbf{The kernel accepted this file; nothing "
            r"establishes what it says.} This route declares no expected type, "
            r"so the artifact carries no witness "
            r"\texttt{" + _tex_escape(getattr(f, "theorem", "") + "_binds_declared_statement") +
            r"} tying its headline theorem to a declared statement. "
            r"Compilation and a clean axiom audit establish that \emph{some} "
            r"proposition was proved. No statement is typeset here, because "
            r"printing one would assert the binding this certificate does not "
            r"carry. The generated source is reproduced in full below and can "
            r"be read directly; \S`Proof scope' records the consequence."
        )
        parts.append(r"\noindent The Lean theorem is")
        parts.append(_verbatim(getattr(f, "theorem", "")))
        if route_note:
            parts.append(r"\subsection*{Proof argument}")
            parts.append(route_note)
    elif f is not None and getattr(f, "status", None) == "VERIFIED":
        parts.append(r"\section{What was proved}")
        # Whether $\dot\Psi_P$ may be called "the pathwise derivative of the
        # estimand" turns on `functional_derivative_lean`, NOT on the core
        # verdict. Under the trust model the core verdict certifies the
        # candidate RELATIVE TO the compiled derivative; only the
        # target-derivative certificate proves that the compiled derivative is
        # the estimand's. Whether one was obtained is decided by the rule the
        # Markdown report uses for its target-derivative sentence, so the two
        # documents cannot disagree; the value then says over what.
        obtained = scope is not None and target_derivative_certificate_obtained(scope)
        end_to_end = (obtained and scope is not None
                      and scope.functional_derivative_lean == "PROVED_DECLARED_MODEL")
        path_class = (_PATH_CLASS_TEX.get(scope.functional_derivative_lean,
                                          _NAMED_PATH_CLASS_TEX)
                      if obtained and not end_to_end and scope is not None else "")
        template = (scope is not None
                    and scope.certification_basis == "ESTIMAND_TEMPLATE")
        if template:
            parts.append(
                r"\noindent Writing $T$ for the model's tangent space and "
                r"$\dot\Psi_P$ for the \emph{template-defined} derivative --- "
                r"the coordinate the route's estimand template assigns on the "
                r"model's generators, keyed to the estimand's declarations; "
                r"\emph{no} derivative was compiled on this route "
                r"(\texttt{docs/trust-model.md}) --- the machine-checked "
                r"statement is"
            )
        elif end_to_end:
            parts.append(
                r"\noindent Writing $T$ for the model's tangent space and "
                r"$\dot\Psi_P$ for the pathwise derivative of the estimand --- "
                r"which Lean proved the compiled derivative to be, over the "
                r"declared model --- the machine-checked statement is"
            )
        else:
            parts.append(
                r"\noindent Writing $T$ for the model's tangent space and "
                r"$\dot\Psi_P$ for the \emph{compiled} derivative $D\Psi$ that "
                r"AutoEIF's symbolic layer handed to the theorem "
                r"(\texttt{docs/trust-model.md}), the machine-checked "
                r"statement is"
            )
        parts.append(r"\begin{equation*}")
        parts.append(
            r"\varphi \in L^2_0(P), \qquad "
            r"\dot\Psi_P(g) = \langle \varphi, g\rangle_{L^2(P)} "
            r"\;\; \forall g \in T, \qquad \varphi \in T,"
        )
        parts.append(r"\end{equation*}")
        if end_to_end:
            parts.append(
                r"\noindent which is exactly StatLean's "
                r"\texttt{IsEfficientInfluenceFunction}, instantiated at the "
                r"declared estimand and model. The Lean theorem is"
            )
        elif path_class:
            parts.append(
                r"\noindent which has the shape of StatLean's "
                r"\texttt{IsEfficientInfluenceFunction}. In addition, the "
                r"headline theorem proves from $\Psi$ itself that $\dot\Psi_P$ "
                r"is the pathwise derivative of $\Psi$ relative to " + path_class +
                r", not along every path of the model; \S`Proof scope' gives "
                r"the exact extent. The Lean theorem is"
            )
        else:
            # The shape is StatLean's, but $\dot\Psi_P$ here is whatever the
            # route supplied, so the statement must not be read as a proof
            # about the declared estimand.
            parts.append(
                r"\noindent which has the shape of StatLean's "
                r"\texttt{IsEfficientInfluenceFunction}. Read it with care: "
                r"$\dot\Psi_P$ is the derivative \emph{as this route supplies "
                r"it}, not one proved to be the pathwise derivative of the "
                r"declared $\Psi$, so the statement is not on its own a proof "
                r"that the candidate is the efficient influence function of "
                r"the declared estimand. \S`Proof scope' says which links are "
                r"missing. The Lean theorem is"
            )
        parts.append(_verbatim(getattr(f, "theorem", "")))
        if route_note:
            parts.append(r"\subsection*{Proof argument}")
            parts.append(route_note)

    # ---- proof scope ----------------------------------------------------
    if scope is not None:
        parts.extend(_scope_section(scope))

    # ---- the proof ------------------------------------------------------
    if lean_source and getattr(f, "status", None) == "VERIFIED":
        parts.append(r"\section{The proof (generated Lean source)}")
        parts.append(
            r"\noindent This is the text the Lean kernel checked. It was "
            r"generated from the canonical candidate above rather than written "
            r"by hand --- which says how the file was produced, not that the "
            r"definitions inside it are that candidate. Where this run "
            r"elaborated a structural binding outside the artifact, the formal "
            r"section above records it as \texttt{candidate\_bound}; where it "
            r"did not, the candidate rows of the scope table are not claimed. "
            r"Line breaks marked \texttt{" + _WRAP_MARK + r"} were "
            r"inserted only to fit the page; the authoritative source is the "
            r"\texttt{.lean} artifact named under `Reproducing this "
            r"certificate'."
        )
        parts.append(_verbatim(lean_source))
    elif lean_source:
        parts.append(r"\section{Unaccepted generated Lean attempt}")
        parts.append(r"\noindent This generated source is reproduced for "
                     r"diagnosis. It is not an accepted certificate; no "
                     r"successful kernel check is claimed for this attempt.")
        parts.append(_verbatim(lean_source))

    # ---- axioms ---------------------------------------------------------
    if (f is not None and getattr(f, "status", None) == "VERIFIED"
            and getattr(f, "axioms", None) is not None):
        parts.append(r"\section{Axiom audit}")
        ax = ", ".join(f.axioms) if f.axioms else "(none)"
        # The kernel's answer, not the file's. `AuditDriver.lean` reads it out
        # of the compiled module; the certificate's own transcript is parsed
        # only so that a disagreement can be a rejection.
        parts.append(r"\noindent The kernel attributes these axioms to the "
                     r"headline theorem: \texttt{" + _tex_escape(ax) + r"}")
        has_sorry = any("sorryAx" in a for a in f.axioms)
        parts.append(
            r"\vspace{4pt}\noindent\textbf{Contains \texttt{sorryAx}: " +
            ("YES --- NOT PROVED" if has_sorry else "no") + r"}"
        )
        parts.append(
            r"\vspace{4pt}\noindent \texttt{propext}, \texttt{Classical.choice} "
            r"and \texttt{Quot.sound} are the standard foundational axioms of "
            r"Lean and Mathlib, and are listed above whenever the theorem uses them. "
            r"Any occurrence of \texttt{sorryAx} would mean the theorem is not "
            r"proved."
        )
        parts.append(
            r"\vspace{4pt}\noindent\textbf{Scope of the collection.} The "
            r"kernel reports axioms for every declaration the module "
            r"introduces and the allow-list is applied to all of them; every "
            r"declaration is also replayed through \texttt{addDeclCore} with "
            r"\texttt{doCheck := true} in an environment built only from the "
            r"module's imports. The headline theorem and its typed witness are "
            r"the two whose reports are \emph{required} --- an audit missing "
            r"either is a rejection --- and a failure to compute an axiom set "
            r"for any other declaration is an error and a non-zero exit, never "
            r"a silent omission. Every \verb|#print axioms| line the "
            r"certificate printed "
            r"is held to the same allow-list, but those lines are the "
            r"artifact's own output; what makes them usable is that a "
            r"disagreement with the kernel on the headline is a rejection."
        )
    elif f is not None and getattr(f, "axioms", None):
        parts.append(r"\section{Recorded axiom diagnostics}")
        parts.append(r"\noindent The unsuccessful formal result recorded "
                     r"these axioms: \texttt{" +
                     _tex_escape(", ".join(f.axioms)) + r"}. "
                     r"This is diagnostic evidence, not a completed "
                     r"successful kernel audit.")

    # ---- numerical ------------------------------------------------------
    parts.append(r"\section{Independent numerical falsification}")
    parts.extend(_numerical_discrete_section(n))
    parts.extend(_numerical_continuous_section(
        getattr(result, "numerical_continuous", None)))

    # ---- reproduction ---------------------------------------------------
    parts.append(r"\section{Reproducing this certificate}")
    parts.append(r"\begin{description}\setlength\itemsep{1pt}")
    if f is not None:
        # RECORDED versus CHECKED. The toolchain string was compared against
        # `lean --version` before the compiler was used; the library revisions
        # were compared against nothing. The labels keep the two apart.
        parts.append(r"\item[StatLean revision (recorded)] \texttt{" +
                     _tex_escape(getattr(f, "statlean_rev", "")) + r"}")
        parts.append(r"\item[Lean toolchain (compared against \texttt{lean "
                     r"-{}-version})] \texttt{" +
                     _tex_escape(getattr(f, "lean_toolchain", "")) + r"}")
        parts.append(r"\item[Artifact] \texttt{" +
                     _tex_escape(getattr(f, "artifact_path", "")) + r"}")
        parts.append(r"\item[Certificate SHA-256] \texttt{" +
                     _tex_escape(getattr(f, "certificate_sha", "") or "(none)") + r"}")
    parts.append(r"\end{description}")
    if f is not None:
        parts.append(
            r"\noindent\textbf{Recorded is not authenticated.} AutoEIF asks "
            r"the compiler its version and refuses to certify when it "
            r"disagrees with the toolchain above, so that line is a checked "
            r"fact. The StatLean and Mathlib revisions are not: nothing in "
            r"this run authenticates the \texttt{.olean} bytes on the search "
            r"path. The auditor admits a certificate's imports by module-name "
            r"prefix (\texttt{StatLean}, \texttt{Mathlib}, \texttt{Init}), "
            r"which constrains \emph{which modules} may be loaded, not "
            r"\emph{which bytes} answered to those names. Read the revisions "
            r"as provenance --- what this run was configured against. "
            r"\texttt{verify\_bundle.sh} compares a StatLean \emph{source} "
            r"checkout against the recorded revision when "
            r"\texttt{AUTOEIF\_STATLEAN\_SRC} points at one, and says so "
            r"when it does not; it does not check the Mathlib revision at all."
        )
    # The bundle is the thing a reader actually has; `lean/scripts/run_lean.sh`
    # is a path inside an AutoEIF checkout, which they may not have at all.
    parts.append(_verbatim(
        "# from inside the proof bundle (self-contained, no checkout needed):\n"
        "bash verify_bundle.sh .\n"
        "# or, from an AutoEIF checkout, against the artifact above:\n"
        "bash lean/scripts/run_lean.sh <artifact>.lean lean/build/lib"
    ))

    if result.warnings:
        parts.append(r"\section{Warnings}")
        parts.append(r"\begin{itemize}\setlength\itemsep{1pt}")
        for w in result.warnings:
            parts.append(r"\item " + _tex_escape(w))
        parts.append(r"\end{itemize}")

    parts.append(r"\end{document}")
    return with_glyph_fallbacks("\n".join(parts))


#: The path class over which a statement-bound headline proves the derivative,
#: by ``functional_derivative_lean`` value (the scope sentences say the same).
_PATH_CLASS_TEX = {
    "PROVED_BOUNDED_SCORE_PATH_CLASS":
        r"the bounded-score affine paths $dP_t = (1 + t g)\,dP$",
    "PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL":
        r"the bounded-score affine paths $dP_t = (1 + t g)\,dP$ that are proved "
        r"to stay inside the declared model",
}
_NAMED_PATH_CLASS_TEX = r"the bounded mean-zero affine paths the headline specifies"


_PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage{fontspec}
\usepackage{amsmath,amssymb}
\usepackage{fancyvrb}
\usepackage{array,longtable}
\usepackage{xcolor}
\usepackage[colorlinks=true,linkcolor=black,urlcolor=blue]{hyperref}
\usepackage{parskip}

\definecolor{verifiedgreen}{RGB}{22,120,62}
\definecolor{cautionorange}{RGB}{190,110,20}
\definecolor{failred}{RGB}{160,30,30}

""" + _font_setup("0.82") + r"""
\setcounter{secnumdepth}{1}
"""


_PROOF_SKETCHES = {
    "constant_functional_full_tangent": (
        r"A constant functional has zero pathwise derivative. The artifact "
        r"\emph{proves} this rather than assuming it: along every QMD path the "
        r"difference quotient $(c-c)/t$ vanishes identically, giving "
        r"\texttt{PathwiseDifferentiableAt} with \texttt{derivative = 0}. The "
        r"candidate $\varphi \equiv 0$ lifts to $0$ in $L^2_0(P)$, so "
        r"$\langle \varphi, g\rangle = 0 = \dot\Psi_P(g)$ for every $g$, and "
        r"StatLean's \texttt{candidate\_isEIF\_of\_full\_tangent} concludes. "
        r"Here $\dot\Psi_P$ is the zero functional, defined without reference "
        r"to $\varphi$."
    ),
    "representer_full_tangent": (
        r"The derivative is built \emph{from the estimand} as "
        r"$\dot\Psi_P(g) = \langle h, g\rangle = \int h\,g\,dP$, a bounded "
        r"linear functional because $h \in L^2(P)$; it never mentions the "
        r"candidate. The candidate's $L^2$ class is shown to be "
        r"$h - (\int h)\cdot 1$, whence "
        r"\[ \langle h - (\textstyle\int h)\cdot 1,\; g\rangle "
        r"= \langle h, g\rangle - (\textstyle\int h)\,\langle 1, g\rangle "
        r"= \langle h, g\rangle \] "
        r"since $\langle 1, g\rangle = 0$ for every $g$ in the mean-zero "
        r"subspace --- which is precisely StatLean's "
        r"$L^2_0(P) = \ker(\texttt{integralL2})$. "
        r"\texttt{candidate\_isEIF\_of\_full\_tangent} then concludes."
    ),
    "mar_mean_library_adapter": (
        r"A library-theorem adapter. StatLean already proves "
        r"\texttt{marMean\_isEIF} for the MAR mean; this certificate does not "
        r"re-prove it but \emph{connects} the AutoEIF candidate to it. The "
        r"bridge lemma \texttt{autoeif\_eq\_statlean} proves that the candidate "
        r"rendered from the canonical IR is pointwise equal to StatLean's "
        r"representative \texttt{marMean\_eif} (by \texttt{field\_simp; ring} "
        r"under positivity $\pi(X) \neq 0$). The \texttt{CandidateIF} "
        r"obligations are transported along that equality and the library "
        r"theorem is applied to the transported $L^2$ element. Had AutoEIF "
        r"derived a different expression, the equality would simply fail to "
        r"compile and no certificate would be issued."
    ),
}


def render_pdf(result: PipelineResult, out_path: Path | str,
               lean_source: Optional[str] = None,
               keep_tex: bool = True) -> Path:
    """Write a PDF certificate to ``out_path``.

    Raises :class:`PdfUnavailable` if no Unicode-capable LaTeX engine is on the
    PATH or the engine produced no PDF, and :class:`PdfGlyphsMissing` (a
    subclass) if it could not print some character. The Lean source is read
    from the generated artifact when not supplied.
    """
    engine = next((e for e in _ENGINES if shutil.which(e)), None)
    if engine is None:
        raise PdfUnavailable(
            "no Unicode-capable LaTeX engine found (looked for: "
            + ", ".join(_ENGINES) + "); the generated Lean is Unicode-heavy so "
            "pdflatex alone is not sufficient"
        )

    # A FORMALLY_VERIFIED claim must be fully substantiated before anything
    # that asserts it is typeset. Other verdicts render without a proof
    # section.
    if is_withheld(result):
        # Output gate: no Lean source is read, audited or printed.
        result = published_view(result)
        lean_source = None
    elif result.verdict == Verdict.FORMALLY_VERIFIED:
        lean_source = audit_certificate(result, lean_source)
    elif lean_source is None and result.formal is not None:
        ap = getattr(result.formal, "artifact_path", "")
        if ap and Path(ap).is_file():
            lean_source = Path(ap).read_text(encoding="utf-8")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path = out_path.with_suffix(".tex")
    tex_path.write_text(to_latex_document(result, lean_source), encoding="utf-8")

    # Two passes: the second settles any references.
    try:
        return _typeset(engine, tex_path, out_path, passes=2)
    finally:
        if not keep_tex and tex_path.exists():
            tex_path.unlink()
