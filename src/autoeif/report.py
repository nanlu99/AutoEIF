"""Report rendering — Markdown for humans, JSON for machines.

The report's job is to say exactly *which* kind of assurance was obtained. A
numerical PASS with no Lean certificate is rendered as
``NUMERICALLY_VERIFIED_ONLY``, never as "verified", and the word "proved" is
reserved for a completed Lean certificate.

WHAT IS PROVED WHERE. ``docs/trust-model.md`` is canonical and this
module links to it rather than restating it. The one fact every sentence below
depends on: Ψ → DΨ is compiled by the symbolic layer (and proved in Lean where
the target-derivative certificate is obtained), and the core certificate's Lean
verification *begins at that compiled derivative*. So a report never says "Lean
verified the derivation from the input estimand" — that wording is reserved for
``functional_derivative_lean == "PROVED_DECLARED_MODEL"``, a value of the
target-derivative certificate. It states what the compiled derivative is checked by: the corpus and
mutation tests, the canonical IR, the hash provenance, and the independent
numerical falsification recorded beside it in the scope.

Kernel acceptance does not even establish *which* proposition was proved. That
is the typed witness's job, and a route that declares no ``expected_type`` gets
none: ``LeanResult.type_checked`` is then ``False``, the recorded scope has
``lean_typechecked`` false with every Lean row at its weakest value, and such a
run is rendered here as what it is — a compiled artifact whose statement nobody
checked — never as a proof about the candidate.

Four rules follow, and none may be relaxed:

* the ``FORMALLY_VERIFIED`` gloss states only that the kernel accepted the
  certificate; the *claim* comes from ``scope.headline()``;
* when a certificate exists, a missing or malformed scope is a hard failure
  (:func:`autoeif.formal.scope.require`), never a silently unscoped verdict;
* an unbound certificate confers no candidate-specific claim, in any interface;
* a Lean run that did not FINISH is rendered as an unfinished run. ``PROOF_FAILED``
  arriving from a wall clock or an OOM kill is a fail-closed default, not the
  kernel's answer, and this module never dresses it as one — see
  ``Verdict.FORMAL_VERIFICATION_NOT_COMPLETED`` and
  ``PipelineResult.formal_not_completed_reason``.

JSON layout. ``to_json`` emits the full ``scope.to_dict()`` in two places, which
are byte-identical: at the top level under ``"proof_scope"`` (where
``PipelineResult.to_dict`` also puts it) and, for locality, nested inside
``"formal_verification"`` under the same key. Both carry ``contract_version`` so
an archived report cannot be silently reinterpreted against a later vocabulary.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .formal.lean_errors import error_summary as _lean_error_summary
from .formal.lean_errors import markdown_lines as lean_error_lines
from .formal.runner import COMPILE_TIMEOUT_MARK
from .formal.scope import SCOPE_CONTRACT_VERSION, ProofScope
from .formal.scope import require as require_scope
from .next_steps import markdown_lines as next_steps_lines
from .next_steps import next_steps as next_steps_record
from .pipeline import PipelineResult, Verdict

__all__ = ["to_json", "to_markdown", "VERDICT_GLOSS", "REPORT_SCHEMA_VERSION",
           "certificate_present", "resolve_scope"]

#: Version of the ``derive-report`` JSON report (``report.json``, ``--format
#: json``), written as the top-level ``report_schema_version`` of every report
#: :func:`to_json` produces, with or without a certificate. Independent of the
#: proof-scope ``contract_version``, which versions only the scope vocabulary.
REPORT_SCHEMA_VERSION = 1

VERDICT_GLOSS: Dict[str, str] = {
    Verdict.FORMALLY_VERIFIED:
        "The generated certificate was accepted by the Lean kernel against "
        "StatLean; no `sorry`, no `sorryAx`. Kernel acceptance is not by itself "
        "a claim that the candidate is the EIF of the declared estimand, and — "
        "where the route bound no statement — not even a claim about *which* "
        "proposition was proved. What this certificate establishes is stated "
        "link by link under **Proof scope** below.",
    Verdict.NUMERICALLY_VERIFIED_ONLY:
        "The candidate survived independent numerical falsification, but it was "
        "NOT formally proved. This is evidence, not a proof.",
    Verdict.NUMERICAL_VERIFICATION_FAILED:
        "The independent numerical verifier CONTRADICTED the candidate. Treat the "
        "derivation as wrong until this is explained.",
    Verdict.FORMAL_VERIFICATION_UNSUPPORTED:
        "No formal proof route covers this estimand/model yet. Formal semantics "
        "have not been encoded for it.",
    Verdict.FORMAL_PROOF_FAILED:
        "A proof route applied, Lean ran to completion, and the kernel or the "
        "trusted audit REFUSED the generated certificate, with a diagnostic "
        "recorded below. This is an answer about the mathematics.",
    Verdict.FORMAL_VERIFICATION_NOT_COMPLETED:
        "The Lean run DID NOT FINISH, so nothing was established in either "
        "direction. A wall clock expired or the operating system killed the "
        "process; that is a fact about this host, not about the candidate or "
        "the theorem. It is neither assurance nor a refutation. Re-run on an "
        "uncontended machine with the CPU and memory the elaboration needs.",
    Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL: (
        "The candidate satisfies the derivative identity but lies OUTSIDE the "
        "declared tangent space. It is an influence function, not the efficient "
        "one for this model."
    ),
    Verdict.DERIVATION_FAILED:
        "AutoEIF could not derive a candidate in the supported fragment.",
    Verdict.INCONSISTENT_VERIFICATION_RESULTS:
        "The numerical and formal layers DISAGREE. This is a system fault and "
        "must be investigated; no assurance is claimed.",
    Verdict.NOT_IDENTIFIED:
        "The TARGET is not identified on the declared full-data model: two laws "
        "of that model induce the same observed law but give different target "
        "values. The witness below was replayed in exact arithmetic before this "
        "refusal was issued. It is a statement about the target and the declared "
        "model, decided before any candidate existed; no candidate was built. It "
        "is not a Lean certificate.",
    Verdict.WITNESS_REPLAY_FAILED:
        "An identification witness was produced but did NOT replay. Fail-closed: "
        "this is neither a refusal nor a result, no candidate was built, and the "
        "adjudication record below says which check failed.",
    Verdict.REQUIRED_CHECKS_INCOMPLETE:
        "No answer is released. A required check -- the target evaluation, the "
        "numerical derivative check, a root's validity, or on a restricted model "
        "the candidate's membership in the tangent space -- did not complete, so "
        "nothing establishes the candidate. This is not a refutation, a "
        "non-identification or a claim that no EIF exists; the reason codes and "
        "every check record are kept for diagnosis and a re-run.",
}


#: Heading of the list :meth:`ProofScope.undischarged` renders, in every
#: surface (report.md, report.pdf, theorem.pdf, REPRODUCE.md). Each item states
#: what a dimension's value leaves unproved, so the heading names exactly that.
LIMITS_HEADING = "Not proved by this certificate"

#: What that list says when it is empty.
NO_LIMITS_TEXT = "None: every link is at its strongest recorded state."


# ---------------------------------------------------------------------------
# The reporting gate
# ---------------------------------------------------------------------------
def certificate_present(result: PipelineResult) -> bool:
    """Is there a kernel-accepted certificate to describe?

    Only a ``VERIFIED`` Lean result counts. A route that ran and failed, or one
    that could not run because Lean was unavailable, produced no certificate, so
    there is nothing for a scope to describe and nothing is claimed about it.
    ``skip_formal`` and unsupported routes never reach here at all.
    """
    f = getattr(result, "formal", None)
    return f is not None and getattr(f, "status", None) == "VERIFIED"


def resolve_scope(result: PipelineResult) -> Optional[ProofScope]:
    """The scope every interface must render, or ``None`` if none is owed.

    Deliberately a hard failure when a certificate exists: printing a verdict
    whose coverage could not be determined is the exact failure this machinery
    was built to prevent, so it raises :class:`~autoeif.formal.scope.ScopeError`
    rather than degrading to an unqualified claim.
    """
    if not certificate_present(result):
        return None
    return require_scope(getattr(result, "proof_scope", None))


#: ``route_unsupported_reason`` of a run made with ``--no-formal``.
_SKIPPED_BY_CALLER = "formal verification skipped by caller"

#: Reasons the exact (discrete) numerical layer gives when an ``expression``
#: program reaches a coordinate that is not declared discrete.
_NEEDS_DISCRETE_COORDINATES = (
    "raw Lebesgue reference integral has no exact finite-law evaluator",
    "current-law joint density binding is absent",
)


def _no_proof_route(result: PipelineResult) -> bool:
    """Exit 10 with formal verification ON: no route covered the specification.

    Distinguished from a ``--no-formal`` run, whose reason says the caller
    skipped formal verification. Wording only; the verdict is unchanged.
    """
    reason = getattr(result, "route_unsupported_reason", "") or ""
    return (result.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY
            and getattr(result, "formal", None) is None
            and bool(reason) and reason != _SKIPPED_BY_CALLER)


def _tie_obstruction(result: PipelineResult) -> Dict[str, Any]:
    """The established exceptional-law (tie) obstruction, or ``{}``."""
    from .exceptional_law import OBSTRUCTION_KIND

    obstruction = getattr(result, "target_obstruction", None) or {}
    if obstruction.get("established") and obstruction.get("kind") == OBSTRUCTION_KIND:
        return obstruction
    return {}


def _numerical_layers_passed(result: PipelineResult) -> str:
    """One sentence naming the numerical layers that passed, or ``""``.

    Empty unless at least one layer passed and none failed.
    """
    layers = (("discrete exact check", getattr(result, "numerical", None)),
              ("continuous check", getattr(result, "numerical_continuous", None)))
    states = [(name, getattr(layer, "status", None) or "not run") for name, layer in layers]
    if "FAIL" in (state for _, state in states) or "PASS" not in (state for _, state in states):
        return ""
    listed = "; ".join(f"{name} `{state}`" for name, state in states)
    return f"The numerical layers that ran did not refute the candidate ({listed})."


def _discrete_coordinates_hint(result: PipelineResult) -> str:
    """For a withheld ``expression`` run whose exact numerical layer could not run
    because some coordinate is not declared discrete: say which declaration fixes it."""
    codes = (getattr(result, "candidate_withheld", None) or {}).get("reason_codes") or ()
    if "NUMERICAL_UNSUPPORTED" not in codes:
        return ""
    spec = getattr(result, "spec", None)
    if spec is None or getattr(getattr(spec, "estimand", None), "kind", None) != "expression":
        return ""
    reason = getattr(getattr(result, "numerical", None), "reason", "") or ""
    if not any(text in reason for text in _NEEDS_DISCRETE_COORDINATES):
        return ""
    model = spec.model
    declared = set(getattr(model, "discrete_coordinates", ()) or ())
    missing = [name for name in model.observation if name not in declared]
    if not missing:
        return ""
    return (f" The exact numerical check could not run ({reason.rstrip('.')}): for an "
            f"`expression` program it needs a finite law. To let it run, declare all "
            f"coordinates (including the outcome) discrete (structured_assumptions kind "
            f"discrete); not yet declared discrete: {', '.join(missing)}.")


def _verdict_gloss(result: PipelineResult) -> str:
    """Describe unavailable checking separately from mathematical coverage.

    The top-level unsupported verdict also covers unavailable Lean
    infrastructure when the numerical check did not pass. Its raw formal
    status remains UNAVAILABLE; the report must preserve that distinction.
    A withheld candidate (output gate) is glossed by its reasons. Every
    sentence added here is wording only: verdicts and exit codes are decided
    elsewhere and are not read from this text.
    """
    base = VERDICT_GLOSS.get(result.verdict, "")
    tie = _tie_obstruction(result)
    if result.verdict == Verdict.NUMERICAL_VERIFICATION_FAILED and tie:
        assumption = tie.get("excluded_by") or "a tie-excluding hypothesis"
        base = (
            "The independent numerical verifier CONTRADICTED the candidate, and the "
            "reason is known: the declared model does not exclude ties, and no EIF "
            "exists at ties (the target is not pathwise differentiable there). The "
            f"candidate formula holds only under the added assumption `{assumption}`; "
            "the exceptional-law obstruction under Warnings gives the exact witness.")
    if getattr(result, "candidate_withheld", None):
        # REQUIRED_CHECKS_INCOMPLETE is the withholding verdict: its gloss
        # already says what the gate's reason says, so it is not repeated.
        reason = ("" if result.verdict == Verdict.REQUIRED_CHECKS_INCOMPLETE
                  else " " + result.candidate_withheld["reason"])
        return (base + reason
                + " Reasons: " + ", ".join(result.candidate_withheld["reason_codes"]) + "."
                + _discrete_coordinates_hint(result)).strip()
    if _no_proof_route(result):
        return ("Formal verification was on, but no proof route exists for this "
                "specification, so Lean was not run (this is not a `--no-formal` run; "
                "the reason is under Formal verification below). " + base)
    if (result.verdict == Verdict.FORMAL_PROOF_FAILED
            and getattr(getattr(result, "formal", None), "status", None) == "PROOF_FAILED"):
        passed = _numerical_layers_passed(result)
        return (base + " Exit 20 alone does not mean the candidate is wrong: a limit of "
                "the proof route (a candidate shape or polynomial degree its generated "
                "proof does not handle) also causes this, and the proof-failure diagnostic "
                "cannot always tell the two apart." + (" " + passed if passed else ""))
    if (result.verdict == Verdict.FORMAL_VERIFICATION_UNSUPPORTED
            and getattr(getattr(result, "formal", None), "status", None) == "UNAVAILABLE"):
        return (
            "A formal proof route applied, but its Lean infrastructure was unavailable. "
            "The certificate was not checked; this establishes neither a proof failure "
            "nor unsupported mathematical coverage. See the formal status and reason below."
        )
    return VERDICT_GLOSS.get(result.verdict, "")


def _md_cell(text: str) -> str:
    """Make prose safe inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def _adjudication_markdown(result: PipelineResult) -> List[str]:
    """The adjudication of the TARGET and the open conditions.

    Rendered from the record :func:`autoeif.pipeline.run` attached; empty for a
    result that carries none. Nothing here is read off a candidate."""
    adj: Dict[str, Any] = getattr(result, "adjudication", None) or {}
    if not adj:
        return []
    L = ["## Identification adjudication (decided before any candidate)", ""]
    L.append(f"- **Adjudication**: `{adj.get('verdict')}`; identification "
             f"`{adj.get('identification')}`; search complete "
             f"`{adj.get('search_complete')}`")
    L.append(f"- {_md_cell(str(adj.get('structural_reason') or ''))}")
    witness = adj.get("witness") or {}
    if witness:
        replay = (adj.get("controls") or {}).get("replay") or {}
        L.append(f"- Witness replay (recomputed with the target evaluator, the observation "
                 f"mechanism and exact model membership): "
                 f"`{'PASSED' if replay.get('ok') else 'FAILED'}`"
                 + (f" ({_md_cell(str(replay.get('reason')))})" if replay.get("reason") else ""))
        L.append(f"- Witness SHA-256 `{adj.get('witness_sha256')}`, bound to request "
                 f"`{adj.get('request_sha256')}`")
        if adj.get("theorem_reference"):
            L.append(f"- {_md_cell(str(adj['theorem_reference']))}")
        L.append("")
        L.append("```json")
        L.append(json.dumps(witness, indent=2, sort_keys=True, ensure_ascii=False))
        L.append("```")
    L.append("")
    L.append("### Open conditions (recorded, not discharged)")
    L.append("")
    conditions = list(getattr(result, "open_conditions", None) or [])
    if conditions:
        for condition in conditions:
            L.append(f"- [{condition.get('kind')}] {_md_cell(str(condition.get('statement')))}")
    else:
        L.append("_No quotient denominator, positivity or identification condition was "
                 "found in the target, the derivation or the checked candidate._")
    L.append("")
    return L


def target_derivative_certificate_obtained(scope: ProofScope) -> bool:
    """Was a target-derivative certificate (Lean proof of Ψ → DΨ) obtained?

    The same rule as :meth:`ProofScope.headline`: a Ψ → DΨ proof counts only
    when it is ``PROVED_DECLARED_MODEL`` or its headline was independently
    statement-bound. A ``PROVED_NAMED_PATH_CLASS`` bridge that is not
    statement-bound is informational and does not count."""
    return (scope.functional_derivative_lean == "PROVED_DECLARED_MODEL"
            or bool(scope.functional_derivative_statement_bound))


def target_derivative_certificate_sentence(scope: ProofScope) -> str:
    """One sentence saying whether a target-derivative certificate was obtained,
    derived from the scope so that it agrees with the headline."""
    if target_derivative_certificate_obtained(scope):
        return "A target-derivative certificate was obtained on this run."
    if scope.functional_derivative_lean == "NONE":
        return "No target-derivative certificate was obtained on this run."
    return ("No target-derivative certificate was obtained on this run: this Lean "
            "result is not independently statement-bound, so it is informational.")


def _scope_markdown(scope: ProofScope) -> List[str]:
    """The dimension-by-dimension breakdown, including what was NOT established."""
    L: List[str] = []
    L.append("## Proof scope — what this certificate does and does not establish")
    L.append("")
    L.append(f"> {scope.headline()}")
    L.append("")
    L.append(f"- **Proof-scope contract version**: `{SCOPE_CONTRACT_VERSION}`")
    L.append(
        f"- **Certified EIF relative to the compiled derivative**: "
        f"**{'yes' if scope.certified_eif_relative_to_compiled_derivative else 'no'}**"
    )
    if scope.retained_derivative_binding == "ESTIMAND_TEMPLATE_BY_DESIGN":
        L.append(
            f"- **Certified EIF relative to the estimand-template derivative** (no "
            f"compiled derivative exists on this route; a separate interpretation): "
            f"**{'yes' if scope.certified_eif_relative_to_estimand_template else 'no'}**")
    L.append(
        f"- **Lean evidence for Ψ → DΨ** (`functional_derivative_lean`; the "
        f"target-derivative proof is requested by default in the CLI and not "
        f"required for the verdict): `{scope.functional_derivative_lean}`. "
        f"{target_derivative_certificate_sentence(scope)}"
    )
    L.append("")
    L.append("| Dimension | State | What that means |")
    L.append("| --- | --- | --- |")
    # `lean_typechecked` and `axiom_audit` are rendered in the same table as
    # the semiparametric rows, not in a footnote, because they are the
    # precondition for reading any of them: with no kernel-checked typed
    # witness, every other row is at its weakest value and the table says so on
    # its own.
    for name, value, prose in scope.explain():
        L.append(f"| `{name}` | `{value}` | {_md_cell(prose)} |")
    L.append("")
    L.append(f"### {LIMITS_HEADING}")
    L.append("")
    undischarged = scope.undischarged()
    if undischarged:
        for item in undischarged:
            L.append(f"- {item}")
        L.append("")
        L.append(
            "_A gap in the FORMAL argument is not a gap in the numerical "
            "evidence: an item listed here may still be supported by the "
            "numerical layers above, which can refute but never prove. And a "
            "target-derivative certificate that was not obtained is not a gap in "
            "the core certificate — see `docs/trust-model.md`._"
        )
    else:
        L.append(
            f"_{NO_LIMITS_TEXT} The headline theorem is bound to its declared "
            "statement by a kernel-checked witness, the axiom audit passed, "
            "the independent numerical check failed to refute, Lean proved "
            "both the representation on T and φ ∈ T against a tangent space "
            "connected to the model by a theorem, and Lean additionally proved "
            "the Ψ → DΨ step over the declared model._"
        )
    L.append("")
    if scope.notes:
        L.append("### Route notes")
        L.append("")
        for note in scope.notes:
            L.append(f"- {note}")
        L.append("")
        L.append(
            "_Notes are explanatory only. Nothing reads them to decide "
            "anything, so no wording here can upgrade a claim._"
        )
        L.append("")
    L.append(
        "_The dimensions are independent and are not combined into a single "
        "score. Two "
        "of them are not links in the argument at all: `symbolic_derivative` "
        "states how DΨ was produced (Ψ → DΨ is compiled, not proved in the core "
        "certificate; `functional_derivative_lean` records an end-to-end proof "
        "where one was obtained — `docs/trust-model.md`), and `lean_typechecked` is the precondition for "
        "every Lean row, since without a kernel-checked typed witness the "
        "artifact merely compiled and nothing says which proposition it proved._"
    )
    return L


def lean_error_summary(result: PipelineResult) -> Optional[Dict[str, Any]]:
    """What Lean said, for a result whose generated proof did not check.

    ``None`` for any other result, for a run whose Lean output is not published
    (a withheld candidate: the view blanks it) and for output without an error
    message. Reads the run's own output; it decides nothing.
    """
    formal = getattr(result, "formal", None)
    if (formal is None or getattr(formal, "status", None) != "PROOF_FAILED"
            or getattr(result, "candidate_withheld", None)):
        return None
    return _lean_error_summary(getattr(formal, "stdout", "") or "")


def to_json(result: PipelineResult, *, indent: int = 2) -> str:
    # The gate runs before anything is serialised: an unscoped certificate must
    # not produce a payload at all.
    scope = resolve_scope(result)
    payload: Dict[str, Any] = result.to_dict()
    payload["report_schema_version"] = REPORT_SCHEMA_VERSION
    payload["verdict_meaning"] = _verdict_gloss(result)
    payload["next_steps"] = next_steps_record(result)
    lean_errors = lean_error_summary(result)
    if lean_errors is not None:
        payload["lean_error_summary"] = lean_errors
    if scope is not None:
        # Top level (matching PipelineResult.to_dict) and nested next to the
        # certificate it scopes. The same dict in both places, so a consumer
        # reading either one cannot get a different answer.
        scope_dict = scope.to_dict()
        payload["proof_scope"] = scope_dict
        formal = payload.get("formal_verification")
        if isinstance(formal, dict):
            formal["proof_scope"] = scope_dict
    return json.dumps(payload, indent=indent, sort_keys=True)


def _fmt_dependency_contract(contract) -> str:
    """What the derivation depended on, and the first obligation left unmet.

    A report that shows a formula and its assumptions still does not say what
    the formula is a function of. Worse, an absent record is easy to read as
    "nothing depends on P", so an unavailable contract is printed as
    unavailable **with its reason** rather than omitted.

    Nothing here is a claim: declared provenance is visible bookkeeping, not
    proved exogeneity, and says nothing about path admissibility,
    integrability or model efficiency.
    """
    L = ["### Dependency and measure contract", ""]
    if not contract:
        L.append("_Not recorded for this run._")
        return "\n".join(L)
    if not contract.get("available"):
        reason = contract.get("reason") or "no reason recorded"
        L.append(f"**Unavailable.** {reason}")
        L.append("")
        L.append("_This is a statement about the record, not about the "
                 "mathematics: it does not mean the target is independent of "
                 "P._")
        return "\n".join(L)

    L.append(f"- **Varies with P**: {contract.get('varies_with_P')}")
    sources = contract.get("sources") or []
    L.append(f"- **Sources**: {', '.join(sources) if sources else 'none recorded'}")
    by_head = contract.get("by_head") or []
    if by_head:
        heads = ", ".join(f"`{h}`→{k}" for h, k in by_head)
        L.append(f"- **Contributing heads**: {heads}")
    bindings = contract.get("density_bindings") or {}
    if bindings:
        L.append(f"- **Density bindings**: {len(bindings)} recorded")
        for name, meaning in sorted(bindings.items()):
            L.append(f"    - `{name}`: {meaning}")
    unmet = contract.get("unresolved_obligations") or []
    if unmet:
        # The first unmet obligation is the one a reader must act on, so it is
        # named rather than buried in a count.
        L.append(f"- **Unresolved obligations**: {len(unmet)}; first is "
                 f"_{unmet[0]}_")
        for extra in unmet[1:]:
            L.append(f"    - {extra}")
    else:
        L.append("- **Unresolved obligations**: none recorded")
    return "\n".join(L)


def _fmt_assumptions(assumptions) -> str:
    """Group assumptions by HOW they are discharged.

    An undifferentiated list invites the reader to treat a proved fact and an
    unchecked one as equally solid. They are not.
    """
    from .assumptions import group_by_kind

    if not assumptions:
        return "_none recorded_"
    blocks = []
    for kind, gloss, texts in group_by_kind(assumptions):
        blocks.append(f"**{gloss}** (`{kind}`)")
        blocks.append("")
        blocks.extend(f"- {t}" for t in texts)
        blocks.append("")
    return "\n".join(blocks).rstrip()


def _typed_assumptions(result) -> list:
    """The result's assumption texts, with each one that renders a typed
    structured assumption carrying its declared kind instead of a kind guessed
    from the wording (so unconfoundedness is never filed as regularity)."""
    from .assumptions import Assumption

    structured = getattr(getattr(result, "spec", None), "model", None)
    kinds = {a.describe(): a.discharge
             for a in getattr(structured, "structured_assumptions", ())}
    return [Assumption(t, kinds[t]) if isinstance(t, str) and t in kinds else t
            for t in (result.assumptions or ())]


def to_markdown(result: PipelineResult) -> str:
    s = result.spec
    # Resolved first: if a certificate exists without a scope this must fail
    # before a single line of verdict prose is produced.
    scope = resolve_scope(result)
    L = []
    L.append("# AutoEIF verification report")
    L.append("")
    L.append(f"**Overall verdict: `{result.verdict}`**")
    L.append("")
    L.append(f"> {_verdict_gloss(result)}")
    L.append("")
    sampling_scope = result.sampling_design_scope
    declarations = sampling_scope["declarations"]
    design_kind = declarations.get("sampling_design", {}).get("kind", "NOT_DECLARED")
    inference_mode = declarations.get("inference_request", {}).get("mode", "NOT_REQUESTED")
    L.append("### Sampling and inference scope")
    L.append("")
    L.append(f"Design: `{design_kind}`; inference request: `{inference_mode}`.")
    L.append("The verdict concerns the population target only; this report does not "
             "establish sampling-design validity, sequential efficiency or confidence "
             "intervals.")
    if sampling_scope["unsupported_design"] or sampling_scope["unsupported_inference"]:
        L.append("The declared design or requested inference is unsupported; no iid fallback is used.")
    L.append("")
    # Named at the top, next to the verdict, because a reader who stops after
    # the first screen must not leave believing the kernel ruled on anything.
    nc = getattr(result, "formal_not_completed_reason", "")
    if nc:
        L.append(f"**Why the run did not finish:** `{nc}`")
        L.append("")
        detail = (getattr(result, "formal_not_completed_detail", "") or "").strip()
        if detail:
            L.append(f"> {_md_cell(detail)}")
            L.append("")
    if scope is not None:
        # The strongest sentence the certificate supports — sourced from the
        # scope, never from the verdict, so the two cannot disagree.
        L.append(f"**What the certificate establishes:** {scope.headline()}")
        L.append("")
        L.append(
            "_See “Proof scope” below for the link-by-link breakdown, including "
            "what this certificate does not establish._"
        )
        L.append("")
    from .target_derivative_request import markdown_lines, rendered_record

    request = rendered_record(result)
    if request:
        # Only for a run that requested the target-derivative proof (on by
        # default in the CLI; `--no-prove-target-derivative` turns it off), and
        # not for a verdict decided before any candidate existed. On the
        # first screen, next to the verdict: a
        # fallback must not be read as an end-to-end result, and an obtained
        # proof must not be read without its path class.
        L.extend(markdown_lines(request))

    L.append("## Input")
    L.append("")
    L.append(f"- **Estimand**: {s.estimand.describe()}")
    L.append(f"- **Model**: {s.model.describe()}")
    L.append("")
    L.append("### Assumptions")
    L.append("")
    L.append(_fmt_assumptions(_typed_assumptions(result)))
    L.append("")
    L.append(_fmt_dependency_contract(result.dependency_contract))
    L.append("")
    L.extend(_adjudication_markdown(result))

    L.append("## Derived candidate EIF")
    L.append("")
    if result.candidate_sympy is not None:
        L.append("```")
        L.append(str(result.candidate_sympy))
        L.append("```")
        L.append("")
        L.append("LaTeX:")
        L.append("")
        L.append("```latex")
        L.append(result.candidate_latex)
        L.append("```")
    elif result.candidate_withheld:
        L.append("_Candidate withheld because required checks did not establish an answer._")
    else:
        L.append("_no candidate derived_")
    L.append("")
    L.append("### Canonical representation and provenance")
    L.append("")
    L.append("```")
    L.append(result.candidate_ir or "(none)")
    L.append("```")
    L.append("")
    L.append(f"- **Candidate SHA-256**: `{result.candidate_sha or '(none)'}`")
    L.append("")
    # A run with no generated certificate (`--no-formal`, no proof route, Lean
    # unavailable before code generation) has no comment, no binding and no
    # scope table to describe; every sentence below is about a certificate.
    formal = getattr(result, "formal", None)
    has_certificate = bool(formal is not None and (getattr(formal, "artifact_path", "")
                                                   or getattr(formal, "certificate_sha", "")))
    if result.candidate_withheld:
        L.append("The hash identifies the withheld candidate for diagnosis. "
                 "No candidate formula or executable replay is released here.")
    elif has_certificate:
        L.append(
            "The expression shown above, the one stress-tested numerically, and the "
            "one inside the Lean theorem are all rendered from this single canonical "
            "node in one run, and the hash names it."
        )
    else:
        L.append(
            "The expression shown above and the one stress-tested numerically are "
            "both rendered from this single canonical node in one run, and the hash "
            "names it. No certificate was produced on this run."
        )
    L.append("")
    # Where the "Proof scope" section is, if this report has one: it is printed
    # only for a kernel-accepted certificate.
    scope_ref = ("the candidate rows of the “Proof scope” table below are not "
                 "claimed for this run" if scope is not None else
                 "no candidate-specific claim is made for this run")
    # Conditional on what actually happened: the caveat "nothing in the audit
    # compares it against the term" holds only for routes without a structural
    # candidate binding, and a caveat that understates the evidence is still a
    # wrong report.
    bound = bool(getattr(getattr(result, "formal", None), "candidate_bound", False))
    # Reported separately because the certification rule reads them separately:
    # a run may pin its candidate and leave the derivative the headline is
    # stated relative to defined by the artifact alone.
    deriv_bound = bool(
        getattr(getattr(result, "formal", None), "derivative_bound", False))
    if bound:
        L.append(
            "**The hash is provenance; the binding is what ties the term.** The "
            "hash is emitted into the certificate as a comment, so Lean never "
            "reads it — on its own it says only that this file was emitted for "
            "this candidate. For this route the audit went further: outside the "
            "artifact, in an environment rebuilt from the pinned imports, it "
            "elaborated `(candidate …).raw = <the term shown above>` and proved "
            "it by `rfl`. A code-generation fault that emitted a different "
            "definition while keeping the comment would fail that elaboration."
        )
        L.append("")
        # Each route pins its derivative by its own equation -- `hRepr` on the
        # representer families, a type-ascribed `derivative_is_zero` on the
        # constant one -- so this paragraph says WHETHER it happened and not
        # HOW.
        from .formal.routes import derivative_binding_of

        if deriv_bound and derivative_binding_of(result.route) == "estimand_template":
            L.append(
                "**The derivative is bound too.** This route has no "
                "computer-algebra representer: the derivative the theorem is "
                "stated relative to is the coordinate the route's template "
                "specifies on the model's generators, and the generators it is "
                "specified on are the estimand's own declarations, rendered from "
                "the canonical IR. The same audit elaborated those equations "
                "outside the artifact and proved them by `rfl`, so the "
                "coordinate is keyed to what the estimand declares and not to "
                "whatever the certificate defines under those names. The report "
                "records it as `derivative_bound`, and the certification rule "
                "requires both bindings."
            )
        elif deriv_bound:
            L.append(
                "**The derivative is bound too.** The same audit elaborated a "
                "second equation, outside the artifact and by `rfl`, pinning "
                "the derivative this theorem is stated relative to — so "
                "`deriv` is the one AutoEIF compiled and not merely whatever "
                "the certificate defines under that name. The report records "
                "it separately as `derivative_bound`, and the certification "
                "rule requires both: a candidate binding alone does not buy "
                "the words *relative to the compiled derivative*."
            )
        else:
            L.append(
                "**The derivative is NOT bound.** The candidate is pinned, but "
                "nothing in this run ties the artifact's `deriv` to the "
                "derivative AutoEIF compiled, so the phrase *relative to the "
                "compiled derivative* would have no established subject; "
                + scope_ref + " (`derivative_bound: false` in report.json)."
            )
    elif has_certificate:
        L.append(
            "**The hash is provenance, not a binding of the checked term, and "
            "this route supplied no binding.** It is emitted into the "
            "certificate as a comment, so Lean never reads it, and nothing in "
            "this run compared it against the term the kernel accepted. Its "
            "absence would be conclusive — a certificate carrying no provenance "
            "block is refused — but its presence says only that this file was "
            "emitted for this candidate. A code-generation fault that emitted a "
            "different definition while keeping the comment would pass every "
            "hash check here. That is why " + scope_ref
            + " (`candidate_bound: false` in report.json)."
        )
    if has_certificate:
        L.append("")
        L.append(
            f"- **Structural candidate binding elaborated outside the artifact**: "
            f"**{'YES' if bound else 'NO'}**"
        )
    L.append("")

    L.append("## Compiled tangent structure")
    L.append("")
    t = getattr(result, "tangent", None)
    if t is None:
        L.append("_not run_")
    else:
        L.append(f"- **Tangent space**: {t.describe}")
        L.append(f"- Is all of L²₀(P)?: {'yes' if t.is_full else '**no — a proper subspace**'}")
        L.append(f"- Established: `{t.status}`")
        L.append(f"- Lean entry point: `{t.formal_entry_point}`")
        L.append(f"- Projection laws (idempotent, self-adjoint, mean-zero "
                 f"range, orthogonal blocks): `{t.projection_laws}`")
        L.append(f"- Candidate membership φ ∈ T: `{t.membership}`")
        if t.membership in ("IN_TANGENT", "NOT_IN_TANGENT"):
            L.append(f"- max ‖φ − Π_T φ‖²: `{t.max_membership_residual}` (exact)")
        if t.excluded_directions_checked:
            L.append(f"- Excluded directions checked: {t.excluded_directions_checked} "
                     f"(each must be wholly orthogonal to T, or the block was "
                     f"described as removed without the space actually shrinking)")
        if t.obligations:
            L.append("- Obligations this tangent space imposes:")
            for ob in t.obligations:
                L.append(f"  - {ob}")
        for w in t.warnings:
            L.append(f"  - warning: {w}")
        for f_ in t.failures[:6]:
            L.append(f"  - **contradiction**: {f_}")
        L.append("")
        L.append(
            "_Restricting the model ENLARGES the set of influence functions and "
            "lowers the efficiency bound, so only the influence function lying "
            "inside T is the efficient one. These are exact computations on "
            "finitely supported laws, not proofs: they are evidence that the "
            "model compiler is correct, not a theorem about the model._"
        )
    L.append("")

    L.append("## Numerical verification 1 — discrete, exact "
             "(independent falsification attempt)")
    L.append("")
    n = result.numerical
    if n is None:
        L.append("_not run_")
    else:
        L.append(f"- **Status**: `{n.status}`")
        # A layer that did not apply checked nothing: its path, law and error
        # fields are empty or zero and are not printed (the reason is).
        if n.status != "UNSUPPORTED":
            L.append(f"- Paths: {', '.join(n.paths)}")
            L.append(f"- Laws: {', '.join(n.laws)}")
            L.append(f"- Step sizes: {', '.join(n.step_sizes)}")
            L.append(f"- Directions checked: {n.n_directions}")
            L.append(f"- Exact rational arithmetic: {n.exact_arithmetic}")
            L.append(f"- max |E_P[phi]|: {n.max_mean_zero_error:.3e}")
            L.append(f"- max |dPsi/dt − phi|: {n.max_derivative_error:.3e}")
            L.append(f"- max relative error: {n.max_relative_error:.3e}")
            L.append(f"- Finite-difference convergence: "
                     f"{'ok' if n.converged else 'NOT CONVERGENT'}")
        if n.warnings:
            L.append("- Warnings:")
            for w in n.warnings:
                L.append(f"  - {w}")
        if n.failures:
            L.append("- Contradictions:")
            for failure in n.failures[:10]:
                L.append(f"  - {failure}")
        if n.reason:
            L.append(f"- Reason: {n.reason}")
        L.append("")
        L.append(
            "_This layer can only refute, never prove. It is written "
            "against the typed spec and shares no code with the symbolic derivation._"
        )
    L.append("")

    L.append("## Numerical verification 2 — continuous, floating-point")
    L.append("")
    c = getattr(result, "numerical_continuous", None)
    if c is None:
        L.append("_not run_")
    else:
        L.append(f"- **Status**: `{c.status}`")
        if c.status == "UNSUPPORTED":
            L.append(f"- Reason: {c.reason}")
        else:
            L.append(f"- Paths: {', '.join(c.paths)}")
            L.append(f"- Reference laws: {', '.join(c.laws)}")
            L.append(f"- Step sizes: {', '.join(c.step_sizes)}")
            L.append(f"- Score directions × paths checked: {c.n_directions}")
            L.append("- Quadrature: tensor Gauss–Legendre, "
                     f"{' / '.join(str(n) for n in c.quadrature_nodes)} nodes per axis")
            L.append(f"- max |mass − 1|: {c.max_mass_error:.3e}")
            L.append(f"- max Ψ drift between node counts: "
                     f"{c.max_quadrature_drift:.3e}")
            L.append(f"- max |E_P[phi]|: {c.max_mean_zero_error:.3e}")
            L.append(f"- max |dPsi/dt − ∫phi·s dP|: {c.max_derivative_error:.3e}")
            L.append(f"- max relative error: {c.max_relative_error:.3e}")
            L.append(f"- Inadmissible (off-model) perturbations skipped: "
                     f"{c.n_invalid_paths}")
            L.append(f"- Exact arithmetic: {c.exact_arithmetic}")
            if c.roundoff_limited:
                L.append("- Some directions reached the floating-point noise "
                         "floor; their errors are small, not zero.")
        for w in c.warnings:
            L.append(f"  - warning: {w}")
        for f_ in c.failures[:10]:
            L.append(f"  - contradiction: {f_}")
        if c.reason and c.status != "UNSUPPORTED":
            L.append(f"- Reason: {c.reason}")
        L.append("")
        L.append(
            "_On a model dominated by Lebesgue measure the point-mass path used "
            "above leaves the model, so this layer perturbs along model-valid "
            "density paths instead — `dP_t/dP = 1 + t·s` and "
            "`dP_t/dP = e^{t·s}/E[e^{t·s}]` — and tests the inner-product form "
            "`dΨ/dt|₀ = ∫ φ·s dP`. It is floating-point, so it reports "
            "diagnostics rather than exact zeros, and it refuses to say PASS "
            "when the quadrature itself cannot be shown to have converged._"
        )
    L.append("")

    L.append("## Formal verification (Lean / StatLean)")
    L.append("")
    f = result.formal
    if f is None:
        L.append("- **Status**: `NOT ATTEMPTED`")
        if result.route_unsupported_reason:
            L.append(f"- Reason: {result.route_unsupported_reason}")
            if result.route_unsupported_reason == _SKIPPED_BY_CALLER:
                L.append("- **No certificate was produced**: formal verification was "
                         "explicitly skipped (`--no-formal`), so this run is numerical "
                         "evidence only.")
            elif _no_proof_route(result):
                L.append("- **No certificate was produced**: formal verification was on, "
                         "but no proof route exists for this specification (the reason "
                         "is on the line above), so this run is numerical evidence only.")
    else:
        if nc:
            # The raw status is still printed, with what it actually means
            # here. `runner` fails closed, so an
            # unfinished run is labelled with the same token as a refusal, and
            # only this line separates them.
            L.append(
                f"- **Status**: `{f.status}` — the runner's FAIL-CLOSED default "
                f"for a run it could not finish. Nothing was established in "
                f"either direction; see the next line."
            )
            L.append(f"- **The run did not complete**: `{nc}`")
        else:
            L.append(f"- **Status**: `{f.status}`")
        L.append(f"- Proof route: `{result.route or '(none)'}`")
        L.append(f"- Theorem: `{f.theorem}`")
        # RECORDED, not authenticated. See the paragraph below the axiom list:
        # the toolchain version is checked against this string before the
        # compiler is used, the library revisions are not checked against
        # anything, and the wording here must not blur the two.
        L.append(f"- StatLean revision recorded for this run: `{f.statlean_rev}`")
        # Phrased as pipeline behaviour, not as an event in THIS run: this
        # branch also renders UNAVAILABLE and REJECTED results, where no
        # certificate was compiled.
        L.append(
            f"- Lean toolchain: `{f.lean_toolchain}` — the runner compares "
            f"`lean --version` against this and refuses to certify on a "
            f"mismatch"
        )
        # Output gate: a withheld candidate's certificate renders it; its path
        # is not published (the hash below still identifies it).
        L.append(f"- Generated artifact: `{'[withheld]' if result.candidate_withheld else f.artifact_path}`")
        L.append(f"- Certificate SHA-256: `{getattr(f, 'certificate_sha', '') or '(none)'}`")
        # Which proposition was proved is a separate question from whether the
        # proof is valid, and the answer is an elaboration the AUDIT performs
        # outside the artifact rather than anything this process asserts, or
        # anything the file certifies about itself. Printed beside the status
        # because a reader who stops at `VERIFIED` must not stop before this
        # line.
        #
        # The named declaration is the witness the artifact carries. It is
        # generated by the same code as the theorem, so on its own it is
        # provenance; what `type_checked` records is the audit re-stating that
        # type in an environment rebuilt from the pinned imports, where the
        # certificate cannot supply its own verdict.
        # Compiling a certificate executes it. Say, per result, whether that
        # execution was boxed -- and if not, WHY not.
        #
        # There are two reasons `contained` can be false and they are not the
        # same statement. Either a compile ran outside the box because the
        # operator opted out, or no compile was attempted at all, in which case
        # nothing was executed and there was nothing to contain. Asserting the
        # opt-out unconditionally would tell the reader that the operator had set
        # an environment variable they had not set for a run that never reached
        # the compiler (UNAVAILABLE for a missing dependency, REJECTED for an
        # unverified toolchain). A report that invents an operator action is
        # worse than one that says less.
        contained = bool(getattr(f, "contained", False))
        mech = getattr(f, "containment", "none") or "none"
        # THREE CASES, not two. `contained` is False both when the operator
        # opted out of the box AND when nothing was ever elaborated -- an
        # absent toolchain, a refused host, a run that stopped before the
        # compiler was invoked. Reporting the opt-out sentence in the second
        # case would assert an operator action for a compile that never
        # happened.
        # A compile that timed out has no return code, but did execute.
        elaborated = (getattr(f, "returncode", None) is not None
                      or COMPILE_TIMEOUT_MARK in (getattr(f, "reason", "") or ""))
        if contained:
            note = ""
        elif elaborated:
            note = (" — the operator set AUTOEIF_ALLOW_UNCONTAINED=1; the "
                    "compile ran with the invoking user's full filesystem "
                    "rights")
        else:
            note = (" — no compile was attempted, so nothing was executed and "
                    "there was nothing to contain. This is not an opt-out")
        L.append(
            f"- Elaboration containment: "
            f"**{'yes' if contained else ('NO' if elaborated else 'n/a')}** "
            f"({mech}){note}")
        bound = bool(getattr(f, "type_checked", False))
        L.append(
            f"- Headline theorem bound to a declared statement "
            f"(re-elaborated OUTSIDE the artifact, in an environment rebuilt "
            f"from the pinned imports; the artifact's own copy of the witness "
            f"is `{f.theorem}_binds_declared_statement`): "
            f"**{'yes' if bound else 'NO'}**"
        )
        if bound:
            L.append(f"- Declared statement: `{getattr(f, 'expected_type', '')}`")
        else:
            L.append(
                "  - This route declares no `expected_type`, so the artifact "
                "carries no witness tying its headline theorem to a statement. "
                "Compilation and a clean axiom print establish that *something* "
                "was proved; nothing here establishes *what*. No "
                "candidate-specific claim may be read out of this certificate."
            )
        if f.axioms is not None:
            # The KERNEL's answer for this one declaration, read out of the
            # compiled module by `AuditDriver.lean` and required to agree with
            # the certificate's own transcript. The scope of the collection is
            # stated below.
            L.append(
                f"- Axioms the kernel attributes to `{f.theorem}`: "
                f"`{', '.join(f.axioms) if f.axioms else '(none)'}`"
            )
            L.append(
                f"- Contains `sorryAx`: "
                f"**{'YES' if any('sorryAx' in a for a in f.axioms) else 'no'}**"
            )
            L.append(
                "  - Scope of that collection: the kernel reports axioms for "
                "every declaration the module introduces and the allow-list is "
                "applied to all of them; every declaration is also replayed "
                "through `addDeclCore` with `doCheck := true`. The headline "
                "and the typed witness are the two whose reports are "
                "*required* — an audit missing either is a rejection — and a "
                "failure to compute an axiom set for any other declaration is "
                "an error and a non-zero exit, never a silent omission. The "
                "certificate's own "
                "`#print axioms` lines are held to the same allow-list, but "
                "they are the artifact's own output, usable only because a "
                "disagreement with the kernel on the headline is itself a "
                "rejection."
            )
        if nc:
            # The runner's own `reason` is its FAIL-CLOSED text: on any non-zero
            # exit it is one fixed sentence about the proof not checking,
            # emitted whether the kernel objected or the OOM killer did. Printed
            # here it would assert exactly what this verdict exists to deny. The
            # verbatim string is preserved in `formal_verification.reason` in
            # report.json; this line says what actually stopped the run.
            detail = (getattr(result, "formal_not_completed_detail", "")
                      or "").strip()
            L.append(f"- What stopped it: {detail or '(not recorded)'}")
            if f.returncode is not None:
                L.append(f"- Process exit status: `{f.returncode}`")
            if detail != (f.reason or "").strip():
                # Only when the two differ, i.e. when the runner's text was the
                # boilerplate rather than a description of the real cause. The
                # timeout messages ARE accurate and are printed verbatim above.
                L.append(
                    "- The runner's own text for this result is its fixed "
                    "non-zero-exit sentence, which is boilerplate rather than a "
                    "diagnostic and would assert what this verdict denies; it "
                    "is not printed here, and is kept verbatim under "
                    "`formal_verification.reason` in report.json."
                )
        elif f.reason:
            L.append(f"- Reason: {f.reason}")
        L.append("")
        L.append(
            "The Lean file is generated from the canonical candidate and can be "
            "re-checked independently with `lean` and a StatLean checkout at the "
            "revision recorded above."
        )
        L.append("")
        L.append(
            "What \"recorded\" means here, precisely. AutoEIF asks the compiler "
            "its version and refuses to certify when it disagrees with the "
            "toolchain above, so that line is a checked fact. The StatLean and "
            "Mathlib revisions are not: nothing in this run authenticates the "
            "`.olean` bytes on the search path. The auditor admits a "
            "certificate's imports by module-name prefix (`StatLean`, "
            "`Mathlib`, `Init`), which constrains *which modules* may be "
            "loaded, not *which bytes* answered to those names. Read the "
            "revisions as provenance — what this run was configured against — "
            "and not as a property this run authenticated about the library "
            "that was loaded. "
            "`verify_bundle.sh` (shipped in every bundle) narrows the gap on "
            "another machine: it "
            "compares a StatLean *source* checkout against the recorded "
            "revision when `AUTOEIF_STATLEAN_SRC` points at one, and prints "
            "that the revision was not audited when it does not. It does not "
            "compare the Mathlib revision at all."
        )
    L.append("")

    if scope is not None:
        L.extend(_scope_markdown(scope))
        L.append("")

    L.extend(lean_error_lines(lean_error_summary(result)))

    if result.warnings:
        L.append("## Warnings")
        L.append("")
        for w in result.warnings:
            L.append(f"- {w}")
        L.append("")
    if result.error:
        L.append("## Error")
        L.append("")
        L.append(f"```\n{result.error}\n```")
        L.append("")

    L.extend(next_steps_lines(result))
    return "\n".join(L)
