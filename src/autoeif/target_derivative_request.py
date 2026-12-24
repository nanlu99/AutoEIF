"""The target-derivative request (``--prove-target-derivative``; on by default in
the CLI, ``--no-prove-target-derivative`` turns it off).

A default certificate proves that the candidate φ represents, on the tangent
space T, the functional s ↦ ⟨h, s⟩ the symbolic step compiled. That certificate
does not prove that this functional is the derivative of the target Ψ
(``docs/trust-model.md``); this request is how the end-to-end certificate, which
does, is asked for.

``pipeline.run(..., prove_target_derivative=True)`` asks for more: one joined
theorem that also proves, in Lean, that Ψ has that derivative along every
bounded-score affine path ``dP_t = (1 + t g) dP``. It is strict. Where the
joined route does not apply, it refuses and no weaker certificate is produced,
which is why the Python API leaves it off by default.

This module is the REQUEST form of the same option, for a user who wants the
joined theorem where it exists and the ordinary result everywhere else:

* the joined route is tried first, with certificate publication deferred;
* if it is obtained, that result is returned, and it names the path class;
* otherwise the default pipeline is run with exactly the caller's options and
  its result is returned unchanged, plus one record saying the proof was
  requested and not obtained, with the route's reason;
* with formal verification off (``skip_formal``) nothing is attempted: the
  record says so (``attempted: false``) and no rendering shows it, because a
  Lean proof cannot be asked for on a run that runs no Lean.

The record (``PipelineResult.target_derivative_request``) is reporting only.
Nothing reads it to decide a verdict, a proof scope or an exit code, so a
fallback cannot look stronger than the default result it is.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from .formal.scope import ProofScope, ScopeError
from .formal.scope import require as require_scope
from .pipeline import (
    PipelineResult,
    Verdict,
    _certificate_publication_deferred,
    _discard_or_publish_certificate,
    _drop_staged_certificate,
    run,
)
from .spec import ProblemSpec

SCHEMA = "autoeif_target_derivative_request_v1"
OBTAINED = "OBTAINED"
NOT_OBTAINED = "NOT_OBTAINED"
OPTION = "--prove-target-derivative"

#: The path class each value of the scope dimension ``functional_derivative_lean``
#: stands for, in the words a report must use. A value with no entry here is
#: still reported: its path class is then quoted from the scope's own prose for
#: that value (``ProofScope.explain``), so no value of the vocabulary needs a
#: change in this module.
PATH_CLASS: Dict[str, str] = {
    "PROVED_BOUNDED_SCORE_PATH_CLASS":
        "the bounded-score affine paths dP_t = (1 + t g) dP, whose scores are "
        "dense in L2_0(P), under the certificate's regularity hypotheses "
        "(listed in words under Assumptions and Proof scope)",
    "PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL":
        "the bounded-score AFFINE paths dP_t = (1 + t g) dP that are proved to stay inside the "
        "declared (restricted) model, under the certificate's regularity hypotheses; maximality "
        "of that path class is not proved",
    "PROVED_NAMED_PATH_CLASS":
        "bounded-score affine paths dP_t = (1 + t g) dP "
        "(s bounded, measurable, E_P[s] = 0)",
    "PROVED_DECLARED_MODEL": "every path the declared model admits",
}

_SKIPPED = ("formal verification is off (--no-formal), so no target-derivative proof "
            "was attempted")

#: The words every rendering uses for the option. It is on by default in the CLI,
#: so a record exists whether or not the flag was typed.
_LABEL = f"Target-derivative proof (`{OPTION}`, on by default in the CLI)"

#: Scope values with which the default certificate already proves Ψ → DΨ in Lean
#: over the declared model, so the joined theorem would add nothing.
_ALREADY_PROVED = frozenset({"PROVED_DECLARED_MODEL"})


def joined_route_name() -> str:
    """The name of the joined route, read from its class."""
    from .formal.routes import ExpressionTargetDerivativeFullTangent

    return ExpressionTargetDerivativeFullTangent.name


def _scope_of(result: PipelineResult) -> Optional[ProofScope]:
    try:
        return require_scope(getattr(result, "proof_scope", None))
    except ScopeError:
        return None


def _scope_row(scope: ProofScope) -> tuple[str, str]:
    """``(value, prose)`` of the ``functional_derivative_lean`` row."""
    for name, value, prose in scope.explain():
        if name == "functional_derivative_lean":
            return value, prose
    raise ScopeError("proof scope has no functional_derivative_lean row")


def obtained(result: PipelineResult) -> bool:
    """Did a run made with ``prove_target_derivative=True`` deliver the joined theorem?

    All of: the verdict is ``FORMALLY_VERIFIED``; the candidate is released;
    the kernel accepted the certificate; the scope certifies the candidate
    relative to the compiled derivative; and the scope says Lean proved the
    target's derivative (any value but ``NONE``). For the value
    ``PROVED_NAMED_PATH_CLASS`` the statement must also be the externally bound
    headline (``functional_derivative_statement_bound``), because a default
    route can report that value for a bridge its headline does not quote.
    """
    if result.verdict != Verdict.FORMALLY_VERIFIED or result.candidate_withheld:
        return False
    if getattr(result.formal, "status", None) != "VERIFIED":
        return False
    scope = _scope_of(result)
    if scope is None or not scope.certified_eif_relative_to_compiled_derivative:
        return False
    value = scope.functional_derivative_lean
    if value == "NONE":
        return False
    return value != "PROVED_NAMED_PATH_CLASS" or scope.functional_derivative_statement_bound


def _attempt_summary(attempt: PipelineResult) -> Dict[str, Any]:
    return {
        "verdict": attempt.verdict,
        "proof_route": attempt.route or "",
        "formal_status": getattr(attempt.formal, "status", None),
    }


def _reason(attempt: PipelineResult) -> str:
    """Why the joined theorem was not obtained, from the attempt's own record.

    Only fields a result already publishes are read. For a withheld attempt the
    Lean process text is not quoted (it can render the candidate); the reason
    codes are.
    """
    if attempt.route_unsupported_reason:
        return attempt.route_unsupported_reason
    if attempt.candidate_withheld:
        codes = ", ".join(attempt.candidate_withheld.get("reason_codes", ()))
        return (f"the attempt released no candidate (verdict {attempt.verdict}"
                + (f"; {codes}" if codes else "") + ")")
    if attempt.formal_not_completed_reason:
        return ("the Lean run of the joined theorem did not complete: "
                + attempt.formal_not_completed_reason)
    formal = attempt.formal
    if formal is not None and getattr(formal, "status", None) != "VERIFIED":
        detail = " ".join((getattr(formal, "reason", "") or "").split())
        return (f"the joined theorem was not accepted (Lean status {formal.status})"
                + (f": {detail[:600]}" if detail else ""))
    if attempt.error:
        return " ".join(attempt.error.split())[:600]
    return f"the attempt ended with verdict {attempt.verdict}, without the joined theorem"


def not_obtained_record(reason: str, *, attempt: Optional[Dict[str, Any]] = None,
                        reported: Optional[PipelineResult] = None,
                        attempted: bool = True) -> Dict[str, Any]:
    """The record of a request that fell back to the default result.

    ``reported_functional_derivative_lean`` copies the scope value of the
    default result that is reported (``None`` when it carries no certificate
    scope), so the rendering can say what that result establishes on its own
    without claiming more or less than its scope does.

    ``attempted=False`` (formal verification off) adds ``"attempted": false``;
    such a record is kept in the JSON report and manifest and is not rendered.
    """
    scope = _scope_of(reported) if reported is not None else None
    return {
        **({} if attempted else {"attempted": False}),
        "schema": SCHEMA,
        "option": OPTION,
        "requested": True,
        "status": NOT_OBTAINED,
        "route": joined_route_name(),
        "reason": reason,
        "attempt": attempt,
        "fallback": True,
        "reported_result": "DEFAULT_PIPELINE",
        "reported_functional_derivative_lean": (
            scope.functional_derivative_lean if scope is not None else None),
    }


def carried_record(record: Dict[str, Any], result: PipelineResult) -> Dict[str, Any]:
    """A fallback ``record`` restated for another result of the same request.

    The executor may select a later result of the DEFAULT pipeline over the
    baseline the record was written for (a fixed proof retry that certified).
    That result is still a fallback of the same request; only the scope value
    it reports on its own is read again.
    """
    scope = _scope_of(result)
    return {**record, "reported_functional_derivative_lean": (
        scope.functional_derivative_lean if scope is not None else None)}


def obtained_record(result: PipelineResult) -> Dict[str, Any]:
    """The record of a request the joined route delivered; names the path class."""
    scope = require_scope(result.proof_scope)
    value, prose = _scope_row(scope)
    return {
        "schema": SCHEMA,
        "option": OPTION,
        "requested": True,
        "status": OBTAINED,
        "route": result.route,
        "functional_derivative_lean": value,
        "path_class": PATH_CLASS.get(value) or f"the path class of the scope value {value}: {prose}",
        "fallback": False,
        "reported_result": "JOINED_THEOREM",
    }


def run_requesting_target_derivative(spec: ProblemSpec, *, artifact_dir: Path | str = "artifacts",
                                     **options: Any) -> PipelineResult:
    """:func:`autoeif.pipeline.run`, requesting the joined theorem with fallback.

    ``options`` are the options of :func:`autoeif.pipeline.run` other than
    ``prove_target_derivative``. The returned result is either the joined one
    (exactly what ``run(..., prove_target_derivative=True)`` returns) or the
    default one (exactly what ``run(...)`` returns with the same options). In
    both cases ``target_derivative_request`` says which, and why.

    A failed attempt publishes nothing: its certificate stays in a private
    directory and is removed before the default pipeline runs, so the published
    ``artifact_dir`` of a fallback holds only the default run's files. An
    exception raised by the attempt is a reason for the fallback, not an error;
    an input the default pipeline also refuses raises from the default run.
    """
    if "prove_target_derivative" in options:
        raise ValueError("run_requesting_target_derivative sets prove_target_derivative itself; "
                         "call pipeline.run for the strict form")
    if options.get("skip_formal"):
        default = run(spec, artifact_dir=artifact_dir, **options)
        default.target_derivative_request = not_obtained_record(_SKIPPED, reported=default,
                                                                attempted=False)
        return default
    attempt: Optional[PipelineResult] = None
    try:
        with _certificate_publication_deferred():
            attempt = run(spec, artifact_dir=artifact_dir, prove_target_derivative=True, **options)
        if obtained(attempt):
            record = obtained_record(attempt)
            _discard_or_publish_certificate(attempt, deferred=True)
            attempt.target_derivative_request = record
            return attempt
        reason, summary = _reason(attempt), _attempt_summary(attempt)
    except Exception as exc:  # noqa: BLE001 -- the request never blocks the default result
        text = " ".join(str(exc).split())[:400]
        reason = (f"the target-derivative attempt raised {type(exc).__name__}"
                  + (f": {text}" if text else ""))
        summary = None
    finally:
        if attempt is not None:
            # No-op after a publication; otherwise removes the private directory.
            _drop_staged_certificate(attempt)
    default = run(spec, artifact_dir=artifact_dir, **options)
    default.target_derivative_request = not_obtained_record(reason, attempt=summary,
                                                            reported=default)
    return default


# ---------------------------------------------------------------------------
# Rendering. One place, so the report, the terminal and the bundle agree.
# ---------------------------------------------------------------------------
#: Verdicts that can be decided before any candidate exists.
_DECIDED_WITHOUT_CANDIDATE = frozenset({
    Verdict.NOT_IDENTIFIED, Verdict.WITNESS_REPLAY_FAILED, Verdict.DERIVATION_FAILED})


def rendered_record(result: PipelineResult) -> Dict[str, Any]:
    """The request record to render for ``result``, or ``{}`` when there is none to show.

    Not rendered: a request on a run with formal verification off (nothing was
    attempted, see :func:`not_obtained_record`), and a request that was not
    obtained for a verdict decided before any candidate existed (not identified,
    a witness that did not replay, or no candidate derived): there was nothing
    for a target-derivative proof to be about. The record itself is kept
    unchanged in the JSON report and manifest.
    """
    record = getattr(result, "target_derivative_request", None) or {}
    if not _attempted(record):
        return {}
    if (record and record.get("status") != OBTAINED
            and result.verdict in _DECIDED_WITHOUT_CANDIDATE
            and getattr(result, "candidate_sympy", None) is None
            and not getattr(result, "candidate_withheld", None)
            and not getattr(result, "candidate_sha", None)):
        return {}
    return record


def _attempted(record: Dict[str, Any]) -> bool:
    """False only for a record of a run that attempted no proof (formal verification off)."""
    return record.get("attempted", True) is not False


def _assist_round_lines(record: Dict[str, Any]) -> List[str]:
    """The rounds of the automated proof loop (``--target-derivative-proof-assist``), one line each."""
    assist = record.get("assist")
    if not isinstance(assist, dict):
        return []
    rows = [f"- round {r.get('round')}: {r.get('outcome')}"
            + (f"; {_cell(str(r['headline']))}" if r.get("headline") else "")
            for r in assist.get("rounds", [])]
    head = (f"Proof loop: {assist.get('rounds_used')} round(s) used of at most {assist.get('max_rounds')}, "
            f"{assist.get('provider_calls')} model call(s), asked of {assist.get('provider')}; the Lean check of "
            "each round is the unchanged `proof-task check`.")
    return [head, "", *rows, ""]


def _proof_task_lines(record: Dict[str, Any]) -> List[str]:
    """The paragraph for a record made by ``--target-derivative-proof`` (the proof task)."""
    opt = record.get("option", "--target-derivative-proof")
    assist = record.get("assist") if isinstance(record.get("assist"), dict) else None
    if record.get("status") == OBTAINED:
        by = (f" (requested with `{opt}`, written by {assist.get('provider')} through the automated proof loop in "
              f"round {assist.get('rounds_used')} of at most {assist.get('max_rounds')})"
              if assist else f" (supplied with `{opt}`)")
        lines = [
            f"**Target-derivative proof{by}: obtained, `proof_body: proposal`.** "
            "The theorem below is the system's fixed statement template for this estimand kind, "
            "instantiated for this spec; its PROOF was written by an external prover (an LLM or "
            "any other) and is accepted only because the Lean kernel accepted it under the same audit "
            "as the default certificate. It proves that the declared target Ψ has the derivative the "
            "default certificate is about, so that φ is the efficient influence function of Ψ relative "
            f"to {record['path_class']}. Scope: `functional_derivative_lean = "
            f"{record['functional_derivative_lean']}`, task `{str(record.get('task_sha256', ''))[:16]}`. "
            "The claim is about that path class and no other: not all smooth or QMD paths, not "
            "unbounded-score paths, not an efficiency bound.",
            "",
            "Statement (in words): " + str(record.get("statement_in_words", "")), "",
            "Regularity hypotheses of the certificate (listed, none added):", "",
            *[f"- {h}" for h in record.get("hypotheses", [])], "",
            "Caveats:", "",
            *[f"- {c}" for c in record.get("caveats", [])], "",
        ]
        for n in record.get("notes", []):
            lines += [f"Note: {n}", ""]
        return lines + _assist_round_lines(record)
    reason = str(record.get("reason") or "(not recorded)")
    if assist:
        return [
            f"**Target-derivative proof (requested with `{opt}`): requested, NOT obtained.** "
            f"{_cell(reason)}. Everything in this report is the result of the default pipeline, exactly as without "
            "the option, and the request adds no claim to it. " + _reported_scope_sentence(record),
            "", *_assist_round_lines(record)]
    reason = reason.removeprefix("target-derivative proof submitted, not accepted: ")
    return [
        f"**Target-derivative proof (supplied with `{opt}`): submitted, NOT accepted.** "
        f"Reason: {_cell(reason)}. "
        "Everything in this report is the result of the default pipeline, exactly as without the "
        "option, and the proof adds no claim to it. " + _reported_scope_sentence(record),
        "",
    ]


def markdown_lines(record: Dict[str, Any]) -> List[str]:
    """The report paragraph for a request record (empty for no record, or for a
    record of a run that attempted no proof)."""
    if not record or not _attempted(record):
        return []
    if record.get("origin") == "proof_task":
        return _proof_task_lines(record)
    if (record.get("status") == OBTAINED
            and record.get("functional_derivative_lean") == "PROVED_BOUNDED_SCORE_PATH_CLASS"):
        return [
            f"**{_LABEL}: obtained.** "
            "The headline theorem of this certificate proves in Lean, from the "
            "declared target Ψ itself, that φ is the efficient influence function of Ψ "
            f"relative to {record['path_class']}. Scope: `functional_derivative_lean = "
            f"{record['functional_derivative_lean']}`, proof route `{record['route']}`. "
            "The claim is about that path class and no other (not other paths with the "
            "same score, not unbounded-score paths, not general QMD paths, not an "
            "efficiency bound); the proof scope (row `functional_derivative_lean`) "
            "states what it does not cover. `--require-end-to-end` accepts this scope "
            "for a nonparametric model.",
            "",
        ]
    if record.get("status") == OBTAINED:
        return [
            f"**{_LABEL}: obtained.** "
            "The headline theorem of this certificate additionally proves, in Lean, "
            "that the declared target Ψ has the compiled derivative along "
            f"{record['path_class']}. Scope: `functional_derivative_lean = "
            f"{record['functional_derivative_lean']}`, proof route `{record['route']}`. "
            "The claim is about that path class and no other; the proof scope (row "
            "`functional_derivative_lean`) states what it does not cover. "
            "`--require-end-to-end` is a separate and stricter gate.",
            "",
        ]
    value = record.get("reported_functional_derivative_lean")
    if value in _ALREADY_PROVED:
        return [
            f"**{_LABEL}: not needed.** The default certificate already proves Ψ → DΨ "
            "in Lean along every path the declared model admits "
            f"(`functional_derivative_lean = {value}`). The joined theorem itself was not "
            f"produced ({_cell(str(record.get('reason') or 'reason not recorded'))}).",
            "",
        ]
    return [
        f"**{_LABEL}: requested, NOT obtained.** The joined theorem, whose headline "
        "also proves in Lean that the declared target Ψ has the compiled derivative, "
        "was not produced on this run. "
        f"Reason: {_cell(str(record.get('reason') or '(not recorded)'))}. "
        "Everything in this report is the result of the default pipeline, exactly as "
        "without the request, and the request adds no claim to it. "
        + _reported_scope_sentence(record),
        "",
    ]


def _reported_scope_sentence(record: Dict[str, Any]) -> str:
    """What the reported default result establishes about Ψ → DΨ on its own."""
    value = record.get("reported_functional_derivative_lean")
    if value in (None, "NONE"):
        return ("This is not an end-to-end result: the Ψ → DΨ step is not proved in Lean on "
                "this run; the compiled derivative is checked by numerical falsification where "
                "that ran, and the Lean certificate starts from it (`docs/trust-model.md`).")
    return ("What the default certificate records on its own is unchanged: "
            f"`functional_derivative_lean = {value}`, explained in the proof scope.")


def plain_text(record: Dict[str, Any]) -> str:
    """:func:`markdown_lines` as one plain sentence group, for the PDF renderers."""
    text = " ".join(line for line in markdown_lines(record) if line)
    for mark in ("**", "`", "“", "”"):
        text = text.replace(mark, "")
    return text


def tex_text(record: Dict[str, Any], escape: Any) -> str:
    """:func:`plain_text` through a renderer's own ``escape``, as one TeX paragraph.

    ``-{}-`` keeps the two hyphens of an option name from becoming a dash.
    """
    return r"\par\noindent " + escape(plain_text(record)).replace("--", "-{}-")


def _cell(text: str) -> str:
    return " ".join(text.replace("`", "'").split()).rstrip(".")


def terminal_line(record: Dict[str, Any]) -> str:
    """One stderr line for a request record (``""`` for no record, or for a record
    of a run that attempted no proof)."""
    if not record or not _attempted(record):
        return ""
    if record.get("origin") == "proof_task":
        if record.get("status") == OBTAINED:
            assist = record.get("assist") if isinstance(record.get("assist"), dict) else None
            who = (f"; written by {assist.get('provider')} in round {assist.get('rounds_used')} of "
                   f"{assist.get('max_rounds')}" if assist else "")
            return (f"[target-derivative proof: ACCEPTED (proof_body: proposal{who}) along {record['path_class']}; "
                    f"functional_derivative_lean={record['functional_derivative_lean']}]")
        return (f"[{_cell(str(record.get('reason') or 'target-derivative proof submitted, not accepted'))}; "
                "the result reported is the default pipeline's, unchanged]")
    if record.get("status") == OBTAINED:
        return (f"[target-derivative proof: obtained along {record['path_class']}; "
                f"functional_derivative_lean={record['functional_derivative_lean']}]")
    value = record.get("reported_functional_derivative_lean")
    if value in _ALREADY_PROVED:
        return ("[target-derivative proof: not needed; the default certificate already "
                f"records functional_derivative_lean={value}]")
    return ("[target-derivative proof: requested, NOT obtained "
            f"({_cell(str(record.get('reason') or 'reason not recorded'))}); the result "
            "reported is the default pipeline's, unchanged"
            + (", and is not end-to-end]" if value in (None, "NONE") else
               f"; its own scope records functional_derivative_lean={value}]"))
