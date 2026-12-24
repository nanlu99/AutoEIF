"""Reporting must state what a certificate establishes — and what it does not.

Two distinctions, both of which a report has to keep.

1. WHAT LEAN CERTIFIED IS RELATIVE. Ψ → DΨ is AutoEIF's symbolic
   compiler step (``docs/trust-model.md``); Lean starts at the compiled derivative.
   So a certificate may say the candidate is the EIF *relative to that
   derivative and the tangent-space specification*, and may NOT say Lean
   verified the derivation from the input estimand — that sentence belongs to
   ``functional_derivative_lean == "PROVED_DECLARED_MODEL"`` alone.

2. A CERTIFICATE MAY NOT SAY WHAT IT PROVED UNLESS IT WAS BOUND. With no
   kernel-checked typed witness, the artifact compiled and nothing establishes
   which proposition it proved, so no candidate-specific claim may be rendered.

And a scope that cannot be trusted must stop the report rather than be skipped.

``ProofScope`` objects are built directly here: the property under test is how
reporting renders a scope, not whether Lean is installed.
"""
from __future__ import annotations

import json

import pytest

from autoeif.formal.runner import LeanResult
from autoeif.formal.scope import SCOPE_CONTRACT_VERSION, ProofScope, ScopeError
from autoeif.pipeline import PipelineResult, Verdict
from autoeif.report import VERDICT_GLOSS, resolve_scope, to_json, to_markdown
from autoeif.report_pdf import to_latex_document
from autoeif.spec import ProblemSpec

MEAN_SPEC = {
    "estimand": {"kind": "mean", "of": "Y"},
    "model": {"kind": "nonparametric", "observation": ["Y"]},
}

#: What most routes establish: the candidate is certified against the COMPILED
#: derivative, and Lean did not additionally re-prove Ψ → DΨ.
NO_PSI_BRIDGE = ProofScope(
    symbolic_derivative_numeric_check="PASS",
    candidate_representation="PROVED",
    tangent_connection="DECLARED",
    candidate_membership="PROVED",
    functional_derivative_lean="NONE",
    notes=("Substituting the representer of a DIFFERENT functional still "
           "yields a certificate the kernel accepts.",),
    # A RECORDED scope, so it carries the two facts the PIPELINE stamps
    # from the run rather than from the route: the kernel accepted the
    # artifact with a clean axiom audit, and a typed witness bound the
    # headline theorem to its declared statement. Without them, the scope contract
    # makes every value above unreachable — an unbound artifact records
    # nothing but weakest values, whatever its route declared. The pipeline
    # also stamps the retained-derivative binding; a certified run records
    # BOUND (certification is strict on it).
    lean_typechecked=True,
    axiom_audit="PASS",
    retained_derivative_binding="BOUND",
)

#: The target-derivative certificate as well: Lean also proved that the
#: compiled derivative is the declared Ψ's, over every path the model admits.
#: This is the ONLY state that licenses end-to-end wording.
END_TO_END = ProofScope(
    symbolic_derivative_numeric_check="PASS",
    candidate_representation="PROVED",
    tangent_connection="PROVED",
    candidate_membership="PROVED",
    functional_derivative_lean="PROVED_DECLARED_MODEL",
    # A RECORDED scope, so it carries the two facts the PIPELINE stamps
    # from the run rather than from the route: the kernel accepted the
    # artifact with a clean axiom audit, and a typed witness bound the
    # headline theorem to its declared statement. Without them, the scope contract
    # makes every value above unreachable — an unbound artifact records
    # nothing but weakest values, whatever its route declared. The pipeline
    # also stamps the retained-derivative binding; a certified run records
    # BOUND (certification is strict on it).
    lean_typechecked=True,
    axiom_audit="PASS",
    retained_derivative_binding="BOUND",
)

#: Sentences that may appear only when Lean ALSO proved Ψ → DΨ over the
#: declared model. Without that, the derivative in the theorem is the compiled
#: one and the report must say so.
_END_TO_END_CLAIMS = (
    "instantiated at the declared estimand and model",
    "chain from the input estimand is closed formally",
    "pathwise derivative of the estimand",
)


def _spec():
    s = ProblemSpec.from_dict(MEAN_SPEC)
    s.validate()
    return s


def _certificate(**kw) -> LeanResult:
    base = dict(
        status="VERIFIED",
        theorem="theorem autoeif_certificate : True",
        artifact_path="/tmp/does-not-need-to-exist.lean",
        axioms=["propext", "Classical.choice", "Quot.sound"],
        certificate_sha="a" * 64,
        statlean_rev="deadbeef",
        lean_toolchain="leanprover/lean4:v4.x",
    )
    base.update(kw)
    return LeanResult(**base)


def _result(scope, *, status="VERIFIED", verdict=Verdict.FORMALLY_VERIFIED):
    """A result carrying a certificate with the given scope.

    The scope is attached with ``setattr`` so the test exercises the reporting
    contract (``result.proof_scope``) rather than a particular field ordering
    in ``PipelineResult``.
    """
    r = PipelineResult(
        spec=_spec(),
        verdict=verdict,
        candidate_latex=r"Y - \psi",
        candidate_ir="Sub(Obs(Y), Param(psi))",
        candidate_sha="b" * 64,
        formal=None if status is None else _certificate(status=status),
        route="representer_full_tangent",
    )
    r.proof_scope = scope
    return r


# ---------------------------------------------------------------------------
# A partial certificate must read as partial
# ---------------------------------------------------------------------------
def test_a_certificate_without_the_psi_bridge_makes_no_end_to_end_claim():
    md = to_markdown(_result(NO_PSI_BRIDGE))

    for claim in _END_TO_END_CLAIMS:
        assert claim not in md, f"unqualified end-to-end claim rendered: {claim!r}"
    # The unqualified end-to-end claim, in either of its halves.
    assert "Machine-checked by the Lean kernel" not in md
    assert "The exact candidate below was certified" not in md

    # What it MAY say, and must: the claim is relative, and the report names
    # what it is relative to and where the trust boundary is documented.
    assert "relative to that compiled derivative" in md
    assert "docs/trust-model.md" in md
    assert "Certified EIF relative to the compiled derivative**: **yes**" in md
    # ... and it must name the target-derivative certificate as not obtained, without calling it a
    # failure.
    assert "TARGET-DERIVATIVE CERTIFICATE NOT OBTAINED" in md
    assert "The core certificate starts at the compiled derivative" in md


def test_a_partial_scope_prints_every_open_item():
    scope = NO_PSI_BRIDGE
    md = to_markdown(_result(scope))

    assert "### Not proved by this certificate" in md
    undischarged = scope.undischarged()
    assert undischarged, "a representer-only scope leaves links open by construction"
    for item in undischarged:
        assert item in md, f"undischarged link not rendered: {item!r}"
    # The reader must be able to see the whole chain, not only its gaps.
    for name, value, prose in scope.explain():
        assert f"`{name}`" in md and f"`{value}`" in md and prose in md
    assert f"contract version**: `{SCOPE_CONTRACT_VERSION}`" in md
    for note in scope.notes:
        assert note in md


def test_verdict_gloss_alone_asserts_no_end_to_end_proof():
    """The gloss may report kernel acceptance; the claim comes from the scope."""
    gloss = VERDICT_GLOSS[Verdict.FORMALLY_VERIFIED]
    for claim in _END_TO_END_CLAIMS:
        assert claim not in gloss
    assert "Proof scope" in gloss


# ---------------------------------------------------------------------------
# A complete certificate may say so
# ---------------------------------------------------------------------------
def test_the_optional_stronger_mode_produces_the_end_to_end_headline():
    scope = END_TO_END
    assert scope.certified_eif_relative_to_compiled_derivative
    md = to_markdown(_result(scope))

    assert scope.headline() in md
    assert "chain from the input estimand is closed formally" in md
    assert "Certified EIF relative to the compiled derivative**: **yes**" in md
    assert not scope.undischarged()
    assert "None: every link is at its strongest recorded state." in md


def test_the_end_to_end_wording_appears_for_no_weaker_scope():
    """The sentence is the whole point of `functional_derivative_lean`.

    It must be reachable only from `PROVED_DECLARED_MODEL` — a named path class
    is a real, weaker result and does not license it.
    """
    from dataclasses import replace as _replace  # noqa: F401  (documentation)

    for weaker in ("NONE", "PROVED_NAMED_PATH_CLASS"):
        scope = ProofScope(**{**END_TO_END.__dict__,
                              "functional_derivative_lean": weaker})
        md = to_markdown(_result(scope))
        for claim in _END_TO_END_CLAIMS:
            assert claim not in md, (weaker, claim)


# ---------------------------------------------------------------------------
# A scope that cannot be trusted stops the report
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "forged",
    [
        pytest.param({**END_TO_END.to_dict(), "totally_proved": True}, id="unknown-field"),
        pytest.param({**END_TO_END.to_dict(), "contract_version": 999}, id="future-contract"),
    ],
)
def test_forged_scope_dict_raises_rather_than_rendering(forged):
    r = _result(forged)
    with pytest.raises(ScopeError):
        to_markdown(r)
    with pytest.raises(ScopeError):
        to_json(r)
    with pytest.raises(ScopeError):
        to_latex_document(r, None)


def test_certificate_without_a_scope_is_a_hard_failure():
    r = _result(None)
    with pytest.raises(ScopeError, match="no proof scope"):
        to_markdown(r)
    with pytest.raises(ScopeError):
        to_latex_document(r, None)


def test_scope_with_an_unknown_value_raises():
    with pytest.raises(ScopeError):
        ProofScope(candidate_representation="proved_obviously")


# ---------------------------------------------------------------------------
# No certificate: nothing to scope, and reporting must still work
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "status,verdict",
    [
        (None, Verdict.NUMERICALLY_VERIFIED_ONLY),          # skip_formal
        ("UNAVAILABLE", Verdict.NUMERICALLY_VERIFIED_ONLY),  # no toolchain
        ("PROOF_FAILED", Verdict.FORMAL_PROOF_FAILED),       # route too weak
    ],
)
def test_reporting_works_without_a_certificate(status, verdict):
    r = _result(None, status=status, verdict=verdict)
    assert resolve_scope(r) is None
    md = to_markdown(r)
    assert "Proof scope" not in md
    payload = json.loads(to_json(r))
    assert payload.get("proof_scope") is None
    tex = to_latex_document(r, None)
    assert "Proof scope" not in tex


def test_an_unsupported_route_is_scoped_only_by_its_absence():
    r = PipelineResult(spec=_spec(), verdict=Verdict.FORMAL_VERIFICATION_UNSUPPORTED,
                       route_unsupported_reason="no route encodes this estimand")
    md = to_markdown(r)
    assert "no route encodes this estimand" in md
    assert "Proof scope" not in md


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------
def test_to_json_round_trips_the_scope():
    scope = NO_PSI_BRIDGE
    payload = json.loads(to_json(_result(scope)))

    nested = payload["formal_verification"]["proof_scope"]
    assert ProofScope.from_dict(nested) == scope
    assert payload["proof_scope"] == nested
    assert nested["contract_version"] == SCOPE_CONTRACT_VERSION
    assert nested["certified_eif_relative_to_compiled_derivative"] is True
    assert nested["functional_derivative_lean"] == "NONE"
    assert nested["undischarged"] == list(scope.undischarged())


def test_json_never_reports_a_derived_conclusion_from_the_wire():
    """The core decision is recomputed from the dimensions, never believed."""
    weakened = dict(NO_PSI_BRIDGE.to_dict(), candidate_membership="UNVERIFIED")
    forged = {**weakened,
              "certified_eif_relative_to_compiled_derivative": True}
    assert (ProofScope.from_dict(forged)
            .certified_eif_relative_to_compiled_derivative is False)


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def test_pdf_qualifies_the_statement_when_lean_did_not_prove_the_derivative():
    tex = to_latex_document(_result(NO_PSI_BRIDGE), None)

    assert "Proof scope" in tex
    assert "Not proved by this certificate" in tex
    for claim in _END_TO_END_CLAIMS:
        assert claim not in tex, f"unqualified end-to-end claim typeset: {claim!r}"
    # The statement is still shown, but the derivative in it is named as the
    # COMPILED one rather than as the estimand's.
    assert "IsEfficientInfluenceFunction" in tex
    assert "compiled" in tex
    assert "trust-model" in tex
    assert str(SCOPE_CONTRACT_VERSION) in tex


def test_pdf_states_the_full_claim_only_for_an_end_to_end_certificate():
    tex = to_latex_document(_result(END_TO_END), None)
    assert "instantiated at the declared estimand and model" in tex
    assert "None: every link is at its strongest recorded state." in tex


def test_pdf_typesets_no_statement_at_all_for_an_unbound_certificate():
    """An artifact with no typed witness has no known proposition.

    Printing `φ ∈ L²₀(P), DΨ_P(g) = ⟪φ,g⟫ ∀g ∈ T, φ ∈ T` beside it would be the
    document supplying the binding the kernel did not check — the overclaim produced by
    substituting `True := by trivial`.
    """
    unbound = ProofScope(**{**NO_PSI_BRIDGE.__dict__,
                            "lean_typechecked": False,
                            "candidate_representation": "UNVERIFIED",
                            "tangent_connection": "UNVERIFIED",
                            "candidate_membership": "UNVERIFIED"})
    tex = to_latex_document(_result(unbound), None)
    assert "nothing establishes what it says" in tex
    assert "IsEfficientInfluenceFunction" not in tex
    assert r"\varphi \in L^2_0(P)" not in tex
    assert "as this route supplies" not in tex


def test_pdf_scope_prose_survives_latex_escaping():
    """Underscores in the vocabulary must not break the document."""
    tex = to_latex_document(_result(NO_PSI_BRIDGE), None)
    # In the scope table an identifier may break after each underscore.
    assert r"\texttt{TRUSTED\_\allowbreak{}COMPILER}" in tex
    assert r"\texttt{functional\_derivative\_lean}" in tex
    assert r"\texttt{lean\_typechecked}" in tex


#: Lean proved, from Ψ, the derivative along the bounded-score affine paths, and the
#: headline carrying it is statement-bound.
BOUNDED_PATHS = ProofScope(**{**NO_PSI_BRIDGE.__dict__,
                              "tangent_connection": "STRUCTURAL",
                              "functional_derivative_lean": "PROVED_BOUNDED_SCORE_PATH_CLASS",
                              "functional_derivative_statement_bound": True})


@pytest.mark.parametrize("scope", [NO_PSI_BRIDGE, BOUNDED_PATHS, END_TO_END],
                         ids=["none", "bounded_paths", "declared_model"])
def test_pdf_what_was_proved_follows_the_target_derivative_rule_of_the_report(scope):
    """§'What was proved' calls the derivative the estimand's exactly when the Markdown
    report's target-derivative sentence says a certificate was obtained, and then only
    over what the scope value names."""
    from autoeif.report import target_derivative_certificate_obtained

    tex = to_latex_document(_result(scope), None)
    md = to_markdown(_result(scope))
    obtained = target_derivative_certificate_obtained(scope)
    assert ("A target-derivative certificate was obtained on this run." in md) is obtained
    assert ("as this route supplies" in tex) is not obtained
    assert ("not one proved to be the pathwise derivative" in tex) is not obtained
    if scope is BOUNDED_PATHS:
        assert ("proves from $\\Psi$ itself that $\\dot\\Psi_P$ is the pathwise derivative "
                "of $\\Psi$ relative to the bounded-score affine paths") in tex
        assert "not along every path of the model" in tex
        assert "instantiated at the declared estimand and model" not in tex
    if scope is END_TO_END:
        assert "instantiated at the declared estimand and model" in tex


def test_pdf_converts_markdown_emphasis_and_leaves_products_alone():
    from autoeif.report_pdf import _tex_prose

    assert _tex_prose("a claim about *which* one; see **Proof scope** below.") == (
        r"a claim about \emph{which} one; see \textbf{Proof scope} below.")
    assert _tex_prose("(*it*)") == r"(\emph{it})"
    # Products and powers of printed expressions keep their asterisks.
    for expr in ("R_star*rho_0(A0_star, S0_star)*rho_1(A1_star)",
                 "Expectation(W)**2*Expectation(X)**2 - x", "f(X)*(1 - g(X))*(Y)",
                 "a * b * c", "Y**2"):
        assert _tex_prose(expr).count("*") == expr.count("*"), expr
    # Nothing inside a code span is emphasised; the span is typewriter text.
    assert _tex_prose("see `x_*y*`") == r"see \texttt{x\_\allowbreak{}*y*}"
    # Emphasis is converted before symbols become mathematics.
    assert _tex_prose("*Ψ* and φ") == r"\emph{$\Psi$} and $\varphi$"


@pytest.mark.parametrize("scope", [NO_PSI_BRIDGE, BOUNDED_PATHS, END_TO_END],
                         ids=["none", "bounded_paths", "declared_model"])
def test_pdf_prints_no_literal_markdown_and_uses_a_breakable_scope_table(scope):
    tex = to_latex_document(_result(scope), None)
    body = tex.split(r"\begin{document}", 1)[1]
    gloss_and_cover = body.split(r"\section{Problem}", 1)[0]
    assert "*" not in gloss_and_cover
    assert r"\begin{longtable}" in body and r"\begin{tabular}" not in body
    assert r"\endhead" in body
    assert r"\usepackage{array,longtable}" in tex


# ---------------------------------------------------------------------------
# The target-derivative line agrees with the headline
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("value,obtained", [
    ("NONE", False), ("PROVED_NAMED_PATH_CLASS", False), ("PROVED_DECLARED_MODEL", True)])
def test_the_target_derivative_line_never_contradicts_the_headline(value, obtained):
    """A PROVED_NAMED_PATH_CLASS bridge that is not statement-bound is not a target-derivative
    certificate: the headline says none was obtained, and so must the line that shows the value."""
    from autoeif.report import target_derivative_certificate_obtained

    scope = ProofScope(**{**NO_PSI_BRIDGE.__dict__, "functional_derivative_lean": value})
    assert target_derivative_certificate_obtained(scope) is obtained
    md = to_markdown(_result(scope))
    tex = to_latex_document(_result(scope), None)
    head = scope.headline()
    assert ("No target-derivative certificate was obtained" in head) is (not obtained)
    for text in (md, tex):
        assert ("No target-derivative certificate was obtained on this run" in text) is (not obtained)
        assert ("A target-derivative certificate was obtained on this run." in text) is obtained
        assert "Target-derivative certificate (Lean proof" not in text


# ---------------------------------------------------------------------------
# PDF: the numerical layers and the adjudication record
# ---------------------------------------------------------------------------
def test_pdf_renders_an_unsupported_layer_by_its_status_and_reason_and_the_continuous_layer():
    from autoeif.numeric import NumericalResult
    from autoeif.numeric_continuous import ContinuousResult

    r = _result(NO_PSI_BRIDGE)
    r.numerical = NumericalResult(status="UNSUPPORTED", reason="no finite law for this target")
    r.numerical_continuous = ContinuousResult(status="PASS", paths=("linear",), laws=("beta",),
                                              step_sizes=("1e-3",), n_directions=4, quadrature_nodes=(16, 32))
    tex = to_latex_document(r, None)
    discrete = tex.split(r"\subsection*{Discrete layer (exact)}")[1].split(r"\subsection*{Continuous layer")[0]
    assert "UNSUPPORTED" in discrete and "no finite law for this target" in discrete
    for empty in ("Directions checked", "Convergence", r"\max |E_P[\varphi]|"):
        assert empty not in discrete, empty
    continuous = tex.split(r"\subsection*{Continuous layer (floating-point)}")[1]
    assert r"\texttt{PASS}" in continuous and "16 / 32 nodes per axis" in continuous


def test_pdf_carries_the_identification_adjudication_record():
    from autoeif.adjudication import adjudicate

    r = _result(NO_PSI_BRIDGE)
    r.adjudication = adjudicate(_spec()).to_dict()
    tex = to_latex_document(r, None)
    assert r"\section{Identification adjudication}" in tex
    assert "Open conditions (recorded, not discharged)" in tex
    assert "Identification adjudication" not in to_latex_document(_result(NO_PSI_BRIDGE), None)


def test_the_withholding_gloss_does_not_repeat_the_gate_reason():
    from autoeif.report import _verdict_gloss

    r = PipelineResult(spec=_spec(), verdict=Verdict.REQUIRED_CHECKS_INCOMPLETE,
                       candidate_withheld={"status": "WITHHELD", "reason_codes": ["NUMERICAL_NOT_RUN"],
                                           "reason": "No candidate is released: GATE REASON."})
    gloss = _verdict_gloss(r)
    assert gloss.startswith(VERDICT_GLOSS[Verdict.REQUIRED_CHECKS_INCOMPLETE])
    assert "GATE REASON" not in gloss and "Reasons: NUMERICAL_NOT_RUN." in gloss
    # another verdict with a withheld candidate keeps the gate's reason
    r.verdict = Verdict.NUMERICAL_VERIFICATION_FAILED
    assert "GATE REASON" in _verdict_gloss(r)
