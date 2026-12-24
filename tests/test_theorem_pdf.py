"""The paper-style theorem document.

Two of these tests carry the weight. The first is the negative control: a run
that did NOT certify must not produce a document that states a theorem --- the
whole point of generating this rather than writing it by hand. The second is
the coverage test: every registered route must supply proof prose, because a
route without it would render no proof argument at all, silently.
"""
from __future__ import annotations

import pytest

from autoeif.formal.routes import ALL_ROUTES
from autoeif.spec import ProblemSpec
from autoeif.theorem_pdf import to_theorem_document

MEAN_SPEC = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}


def _spec(d: dict) -> ProblemSpec:
    s = ProblemSpec.from_dict(d)
    s.validate()
    return s


def test_every_route_supplies_a_proof() -> None:
    """The gap this generator exists to close.

    The proof prose lives on the route (`proof_latex`), not in a dict keyed by
    route name, where a missing key is just `""` and renders no proof argument
    at all without anything saying so. This test is what makes adding a route
    without a proof impossible to do quietly.
    """
    missing = [r.name for r in ALL_ROUTES if not getattr(r, "proof_latex", "")]
    assert missing == [], (
        "these routes would render a certificate with no proof: " + repr(missing))
    for r in ALL_ROUTES:
        # Prose, not a placeholder: a proof that cannot mention the tangent
        # space or the derivative is not a proof of this theorem.
        assert len(r.proof_latex) > 200, r.name


def _dynamic_routes():
    from autoeif.formal.dag_projection_codegen import DAGBlockProjection
    from autoeif.formal.retained_projection_codegen import RetainedChainProjection

    return (DAGBlockProjection(), RetainedChainProjection())


@pytest.mark.parametrize("route", _dynamic_routes(), ids=lambda route: route.name)
def test_declared_route_opening_and_proof_keep_conditional_scope(route):
    from dataclasses import replace

    res = _dressed(replace(_template_scope("BOUND"), tangent_connection="DECLARED"))
    res.route = route.name
    document = to_theorem_document(res)
    opening = document.split(r"\begin{proof}")[0]
    theorem = opening.split(r"\begin{theorem}")[1].split(r"\end{theorem}")[0]
    assert "Conditional representation on a declared span" in opening
    assert "Identification of $T$ with the full model tangent space" in opening
    assert "is not established" in opening
    assert "relative to the compiled derivative" in theorem
    assert "does not establish full-model efficiency" in theorem
    assert "symbolic compilation, not proved by this Lean certificate" in theorem
    assert r"the efficient influence function of $\Psi$ over" not in opening
    assert route.proof_latex in document


def test_declared_scope_without_certificate_does_not_state_a_theorem():
    from dataclasses import replace

    res = _dressed(replace(_template_scope("NOT_RECORDED"), tangent_connection="DECLARED"))
    assert r"\begin{theorem}" not in to_theorem_document(res)


def test_a_run_that_did_not_certify_states_no_theorem() -> None:
    """THE NEGATIVE CONTROL.

    A template would happily typeset "the efficient influence function is ..."
    for any candidate handed to it. This document is generated so that it
    cannot: the theorem environment is gated on
    `certified_eif_relative_to_compiled_derivative`, and a run without it gets
    a status section that says so in as many words.
    """
    from autoeif.pipeline import run

    # Numerical layer only: no Lean certificate, so nothing is certified.
    res = run(_spec(MEAN_SPEC), skip_formal=True)
    doc = to_theorem_document(res)

    assert r"\begin{theorem}" not in doc, (
        "a run with no certificate produced a theorem environment")
    assert "no theorem is claimed" in doc.lower()
    # It must still show the candidate -- refusing to state a theorem is not a
    # reason to withhold the derivation.
    assert r"\varphi(O)" in doc


@pytest.mark.slow
def test_a_certified_run_states_the_theorem_and_its_limits(tmp_path) -> None:
    """The positive case, and the part a reader is least likely to seek out.

    A certified run states the theorem -- and must ALSO state what was not
    established. On this route the derivative is checked only along one named
    path class, so the document has to say that; a document that stated the
    theorem and stopped would be the overclaim this project exists to avoid.
    """
    from autoeif.formal.config import DEFAULT_CONFIG
    from autoeif.pipeline import run

    if not DEFAULT_CONFIG.available():
        pytest.skip("Lean toolchain / prebuilt StatLean oleans not available here")

    res = run(_spec(MEAN_SPEC), artifact_dir=tmp_path / "lean")
    doc = to_theorem_document(res)

    assert r"\begin{theorem}" in doc
    assert r"\begin{proof}" in doc
    # The limits section is not optional on a certified run.
    assert r"\section{Proof scope: not proved by this certificate}" in doc
    # And the derivative caveat must name the gap, not gesture at it.
    assert "path class" in doc or "was not machine-checked" in doc
    # The statement Lean accepted is quoted, so the reader can check the
    # theorem above against the one the kernel saw.
    assert "IsEfficientInfluenceFunction" in doc


def test_the_document_reads_the_scope_rather_than_asserting_prose() -> None:
    """The verification section must be derived, not written.

    The note is generated from the scope, so it cannot understate or overstate
    the derivative step; this test pins the wiring rather than the wording.
    """
    import inspect

    from autoeif import theorem_pdf

    src = inspect.getsource(theorem_pdf._verification_note)
    for field in ("functional_derivative_lean", "candidate_representation",
                  "candidate_membership", "tangent_connection"):
        assert field in src, (
            f"the verification note ignores scope.{field}, so it can drift "
            "from the run it describes")


def test_the_preamble_supports_every_environment_the_module_emits(tmp_path) -> None:
    """The preamble typesets every environment the module emits.

    Every other test here calls `to_theorem_document`, which returns LaTeX
    source without typesetting it. `_verification_note` calls the inherited
    `report_pdf._verbatim`, which emits fancyvrb's `\\begin{Verbatim}[...]`, so
    `_PREAMBLE` must load `fancyvrb` as well as `amsthm`; without it xelatex
    stops on "Environment Verbatim undefined". `write_bundle` swallows
    typesetting errors so that presentation cannot break a verdict, so such a
    preamble would still let every bundle report success, with a
    `theorem_pdf_error.txt` in place of the document.

    Typesetting the constructs directly keeps this cheap -- no Lean, no
    certificate, a couple of seconds -- so it can run where the slow
    Lean-backed test cannot.
    """
    import shutil
    import subprocess

    from autoeif.report_pdf import _ENGINES, _verbatim
    from autoeif.theorem_pdf import _PREAMBLE

    engine = next((e for e in _ENGINES if shutil.which(e)), None)
    if engine is None:
        pytest.skip("no Unicode-capable LaTeX engine here")

    # The environments this module actually emits: amsthm's two, and the
    # verbatim block used to quote the statement Lean accepted.
    doc = "\n".join([
        _PREAMBLE,
        r"\begin{document}",
        r"\section{Setup}",
        r"\begin{theorem}Statement.\end{theorem}",
        r"\begin{proof}Argument.\end{proof}",
        _verbatim("theorem foo : IsEfficientInfluenceFunction P T φ := by\n  simp"),
        r"\end{document}",
    ])
    tex = tmp_path / "probe.tex"
    tex.write_text(doc, encoding="utf-8")
    proc = subprocess.run(
        [engine, "-interaction=nonstopmode", "-halt-on-error",
         "-output-directory", str(tmp_path), str(tex)],
        capture_output=True, text=True, timeout=300,
    )
    assert (tmp_path / "probe.pdf").is_file(), (
        "the preamble cannot typeset the module's own output:\n"
        + (proc.stdout or "")[-2000:])


def test_every_route_proof_actually_typesets(tmp_path) -> None:
    """Typeset the proof of every route, not just the few the bundles exercise.

    The committed bundles select only some routes, so no bundle typesets the
    other proofs. `test_every_route_supplies_a_proof` only checks the prose is
    present and long enough; prose that is present and does not compile ships
    a `theorem_pdf_error.txt` instead of a document. One document holding all
    proofs costs one engine run.
    """
    import shutil
    import subprocess

    from autoeif.report_pdf import _ENGINES
    from autoeif.theorem_pdf import _PREAMBLE

    engine = next((e for e in _ENGINES if shutil.which(e)), None)
    if engine is None:
        pytest.skip("no Unicode-capable LaTeX engine here")

    body = [_PREAMBLE, r"\begin{document}"]
    for r in [*ALL_ROUTES, *_dynamic_routes()]:
        body.append(r"\section{" + r.name.replace("_", r"\_") + "}")
        body.append(r"\begin{proof}")
        body.append(r.proof_latex)
        body.append(r"\end{proof}")
    body.append(r"\end{document}")

    tex = tmp_path / "routes.tex"
    tex.write_text("\n".join(body), encoding="utf-8")
    proc = subprocess.run(
        [engine, "-interaction=nonstopmode", "-halt-on-error",
         "-output-directory", str(tmp_path), str(tex)],
        capture_output=True, text=True, timeout=300,
    )
    assert (tmp_path / "routes.pdf").is_file(), (
        "at least one route's proof prose does not typeset:\n"
        + (proc.stdout or "")[-2500:])


CONSTANT_SPEC = {
    "estimand": {"kind": "constant", "value": 1},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}


@pytest.mark.slow
def test_the_closing_note_cannot_contradict_the_link_it_summarises(tmp_path) -> None:
    """One document must not say the derivative was and was not checked.

    On a PROVED_NAMED_PATH_CLASS or NONE run the closing note says the
    derivative is the symbolic compiler's, not the kernel's. On a
    PROVED_DECLARED_MODEL run (the constant functional is one) the derivative is
    machine-checked over every path the declared model admits, so the note must
    not say otherwise.

    As with `_verification_note`, a sentence about a scope field has to
    be generated from that field. This assertion keeps the two halves of the
    document consistent.
    """
    from autoeif.formal.config import DEFAULT_CONFIG
    from autoeif.pipeline import run
    from autoeif.report import resolve_scope

    if not DEFAULT_CONFIG.available():
        pytest.skip("Lean toolchain / prebuilt StatLean oleans not available here")

    res = run(_spec(CONSTANT_SPEC), artifact_dir=tmp_path / "lean")
    doc = to_theorem_document(res)

    scope = resolve_scope(res)
    assert scope is not None
    assert str(scope.functional_derivative_lean) == "PROVED_DECLARED_MODEL", (
        "the constant route must prove the derivative on the declared model")

    # `_tex_escape` escapes the underscores, so the literal enum name is NOT
    # in the document.
    assert r"PROVED\_DECLARED\_MODEL" in doc
    assert "not the kernel" not in doc, (
        "the closing note calls the derivative untrusted while the "
        "link-by-link section says the kernel proved it")
    assert "rendering of the estimand" in doc


def test_every_shipped_example_typesets_its_own_candidate(tmp_path) -> None:
    """The gap the other typesetting tests leave open.

    They compile the preamble and the routes' prose -- both fixed text. Neither
    compiles a CANDIDATE, and the candidate is the one part of the document
    that differs for every estimand. A candidate such as ``Y_star**2`` must not print as
    ``Y^{\\ast}^{2}``, a LaTeX *error* that yields no PDF at all.

    Each shipped spec runs with ``skip_formal=True``, so this needs no Lean and
    no certificate: the candidate goes through the same ``_candidate_latex``
    path either way, and an uncertified document still prints it.
    """
    import json
    import pathlib
    import shutil
    import subprocess

    from autoeif.pipeline import run
    from autoeif.report_pdf import _ENGINES

    engine = next((e for e in _ENGINES if shutil.which(e)), None)
    if engine is None:
        pytest.skip("no Unicode-capable LaTeX engine here")

    specs_dir = pathlib.Path(__file__).resolve().parents[1] / "examples" / "specs"
    paths = sorted(specs_dir.glob("*.json"))
    assert paths, "no example specs found to check"

    failures = []
    for spec_path in paths:
        data = json.loads(spec_path.read_text(encoding="utf-8"))
        try:
            res = run(_spec(data), skip_formal=True)
            doc = to_theorem_document(res)
        except Exception:            # derivation gaps are not this test's subject
            continue
        tex = tmp_path / (spec_path.stem + ".tex")
        tex.write_text(doc, encoding="utf-8")
        proc = subprocess.run(
            [engine, "-interaction=nonstopmode", "-halt-on-error",
             "-output-directory", str(tmp_path), str(tex)],
            capture_output=True, text=True, timeout=300)
        if not tex.with_suffix(".pdf").is_file():
            failures.append(spec_path.stem + ": " + (proc.stdout or "")[-600:])

    assert not failures, "these examples do not typeset:\n" + "\n\n".join(failures)


def _dressed(scope):
    """The real pipeline (formal skipped), dressed as a kernel-accepted run."""
    from autoeif.formal.runner import LeanResult
    from autoeif.pipeline import Verdict, run

    res = run(_spec(MEAN_SPEC), skip_formal=True)
    res.formal = LeanResult(
        status="VERIFIED", theorem="AutoEIF.Generated.candidate_isEIF",
        artifact_path="/tmp/x.lean", axioms=["propext", "Classical.choice"],
        certificate_sha="ab" * 32, statlean_rev="deadbeef", lean_toolchain="v4.x")
    res.proof_scope = scope
    res.verdict = Verdict.FORMALLY_VERIFIED
    return res


def _template_scope(binding="ESTIMAND_TEMPLATE_BY_DESIGN"):
    from autoeif.formal.scope import ProofScope

    return ProofScope(
        symbolic_derivative_numeric_check="PASS", candidate_representation="PROVED",
        tangent_connection="PROVED", candidate_membership="PROVED", axiom_audit="PASS",
        functional_derivative_lean="NONE", lean_typechecked=True,
        retained_derivative_binding=binding)


def test_a_template_defined_run_never_calls_its_derivative_compiled() -> None:
    """A template run must not enter the certified branch, whose
    derivative passages say "the symbolic compiler's ... relative to that
    compiled derivative". No derivative is compiled on such a route."""
    from autoeif.report_pdf import to_latex_document

    res = _dressed(_template_scope())
    for doc in (to_theorem_document(res), to_latex_document(res)):
        flat = " ".join(doc.split())
        assert "template-defined" in flat.lower()
        assert "relative to that compiled derivative" not in flat
        assert r"\emph{compiled} derivative" not in flat
        assert "is the symbolic compiler's" not in flat
    assert r"\begin{theorem}" in to_theorem_document(res)


@pytest.mark.parametrize("binding", ["NOT_RECORDED", "REFUSED"])
def test_an_unbound_derivative_states_no_theorem(binding) -> None:
    doc = to_theorem_document(_dressed(_template_scope(binding)))
    assert r"\begin{theorem}" not in doc


def test_the_document_names_the_section_the_shared_paragraph_refers_to() -> None:
    """The target-derivative paragraph (shared with the report) refers to the
    "Proof scope" section below; the theorem document has one whenever it has a
    scope, and it does not call a one-paragraph proof a complete argument."""
    from autoeif.theorem_pdf import _SCOPE_SECTION

    doc = to_theorem_document(_dressed(_template_scope()))
    assert r"\section{" + _SCOPE_SECTION + "}" in doc
    assert _SCOPE_SECTION.startswith("Proof scope")
    assert doc.index(r"\section{What was checked by machine}") < doc.index(_SCOPE_SECTION)
    assert "complete mathematical argument" not in doc
    assert "Throughout we assume" not in doc


def test_every_non_ascii_character_gets_a_glyph_declaration() -> None:
    doc = to_theorem_document(_dressed(_template_scope()))
    body = doc.split(r"\begin{document}", 1)[1]
    used = {c for c in body if ord(c) > 127 and not c.isspace()}
    assert used, "the fixture document should contain Unicode text"
    for c in used:
        assert r"\AEIFdeclare{%d}" % ord(c) in doc, (c, hex(ord(c)))


def test_the_rendered_theorem_document_drops_no_character(tmp_path) -> None:
    """`render_theorem_pdf` refuses a PDF whose log reports a missing
    character, so producing one at all is the assertion."""
    import shutil

    from autoeif.report_pdf import _ENGINES
    from autoeif.theorem_pdf import render_theorem_pdf

    if not any(shutil.which(e) for e in _ENGINES):
        pytest.skip("no Unicode-capable LaTeX engine here")
    pdf = render_theorem_pdf(_dressed(_template_scope()), tmp_path / "theorem.pdf")
    assert pdf.is_file()


def _compiled_scope(**over):
    from autoeif.formal.scope import ProofScope

    kw = dict(
        symbolic_derivative_numeric_check="PASS", candidate_representation="PROVED",
        tangent_connection="STRUCTURAL", candidate_membership="PROVED", axiom_audit="PASS",
        functional_derivative_lean="NONE", lean_typechecked=True,
        retained_derivative_binding="BOUND")
    kw.update(over)
    return ProofScope(**kw)


def _theorem_box(doc: str) -> str:
    box = doc.split(r"\begin{theorem}", 1)[1].split(r"\end{theorem}", 1)[0]
    return " ".join(box.split())


@pytest.mark.parametrize("scope_kw, qualifier", [
    ({}, "relative to the compiled derivative"),
    ({"functional_derivative_lean": "PROVED_NAMED_PATH_CLASS"},
     "relative to the compiled derivative"),
    ({"functional_derivative_lean": "PROVED_NAMED_PATH_CLASS",
      "functional_derivative_statement_bound": True},
     "which Lean also proved to be the derivative of $\\Psi$ along the bounded-score"),
    ({"functional_derivative_lean": "PROVED_BOUNDED_SCORE_PATH_CLASS",
      "functional_derivative_statement_bound": True},
     "at $P$, relative to the bounded-score affine paths"),
    ({"retained_derivative_binding": "ESTIMAND_TEMPLATE_BY_DESIGN",
      "tangent_connection": "PROVED"},
     "relative to the template-defined derivative"),
])
def test_the_theorem_names_what_the_efficient_influence_function_is_relative_to(
        scope_kw, qualifier) -> None:
    """Unless Lean proved the derivative over the declared model, the theorem box
    itself (not only the notes below it) says what the EIF is relative to."""
    box = _theorem_box(to_theorem_document(_dressed(_compiled_scope(**scope_kw))))
    assert qualifier in box, box


def test_only_the_declared_model_derivative_leaves_the_theorem_unqualified() -> None:
    box = _theorem_box(to_theorem_document(
        _dressed(_compiled_scope(functional_derivative_lean="PROVED_DECLARED_MODEL"))))
    assert "relative to" not in box, box
    assert r"over $\mathcal{M}$ at $P$ is" in box


def test_a_statement_bound_named_path_run_is_not_called_unchecked() -> None:
    """Statement-bound, the derivative clause is in the externally re-elaborated
    headline: a wrong derivative would fail it, so the document must not say the
    proof would still check or that the result does not rest on the bridge."""
    doc = " ".join(to_theorem_document(_dressed(_compiled_scope(
        functional_derivative_lean="PROVED_NAMED_PATH_CLASS",
        functional_derivative_statement_bound=True))).split())
    assert "statement-bound" in doc
    assert "would still check" not in doc
    assert "does not rest on it" not in doc
    assert "is the symbolic compiler's, not the kernel's" not in doc


def test_an_unbound_named_path_run_does_not_claim_a_wrong_derivative_would_check() -> None:
    doc = " ".join(to_theorem_document(_dressed(_compiled_scope(
        functional_derivative_lean="PROVED_NAMED_PATH_CLASS"))).split())
    assert "would still check" not in doc
    assert "would fail to compile" in doc
    assert "does not rest on it" in doc
