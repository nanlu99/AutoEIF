"""Measurement labels for runtime attempt rows.

Every attempt row written by ``execution.execute`` and
``request_execution.execute_request`` (and the NL result of
``execution.translate_and_execute``) carries three label fields:

* ``failure_category`` -- one value of :data:`FAILURE_CATEGORIES`;
* ``failure_stage`` -- where the attempt stopped (:data:`FAILURE_STAGES`);
* ``failure_detail_code`` -- a bounded upper-case slug naming the exact path.

These labels are measurement only. They never select, accept or reject a
result: selection reads the ``_certified`` scope contract (or the native
``accepted`` gates), and every ``status`` label keeps its meaning. ``CERTIFIED`` is a category value, not a certificate.

Category meanings:

``NOT_ELIGIBLE``                no provider task was offered for this item/stage
``NOT_DISPATCHED_CAP``          a call/byte/token/attempt budget refused dispatch
``INFRA_TRANSPORT``             transport or preflight infrastructure failed
``INFRA_SERVER_REJECT``         the model server answered with a non-200 status
``INFRA_OUTPUT_LIMIT``          the reply hit an output byte/token limit
``MODEL_MALFORMED``             the reply broke the closed proposal contract
``MODEL_BINDING_ERROR``         the reply named a different frozen task/binding
``ADAPTER_NONSEMANTIC_REJECT``  rejected, but a diagnostic-only lenient re-parse
                                shows the content was there (never accepted)
``MODEL_INCORRECT``             a checker answered no (numerical/kernel/audit)
``VERIFIER_INCOMPLETE``         checking did not finish or could not run
``UNVERIFIED_AGREEMENT``        well-formed and not refuted, but not certified
``CERTIFIED``                   the certification contract holds

A ``CERTIFIED`` row also carries what the certificate is relative to, so that
counts never merge different kinds of certificate into one number:

* ``certification_basis`` -- ``COMPILED_DERIVATIVE`` or ``ESTIMAND_TEMPLATE``
  (the scalar proof scope's own ``certification_basis``, exactly the values
  ``execution._certified`` accepts), or ``CONDITIONAL_DECLARED_TANGENT`` (a
  native ``CONDITIONAL_CERTIFICATE``: relative to the DECLARED score tangent,
  not shown to be the full statistical-model tangent);
* ``certification_scope`` -- ``FULL_MODEL_ROUTE``, or ``CONDITIONAL`` when the
  claim is relative to a user-DECLARED tangent (every native certificate, and a
  scalar certificate whose proof scope records ``tangent_connection ==
  "DECLARED"``).

Both fields are labels read from the already decided record; neither selects.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, is_dataclass
from typing import Any, Callable, Mapping

FAILURE_CATEGORIES = (
    "NOT_ELIGIBLE", "NOT_DISPATCHED_CAP", "INFRA_TRANSPORT", "INFRA_SERVER_REJECT",
    "INFRA_OUTPUT_LIMIT", "MODEL_MALFORMED", "MODEL_BINDING_ERROR", "ADAPTER_NONSEMANTIC_REJECT",
    "MODEL_INCORRECT", "VERIFIER_INCOMPLETE", "UNVERIFIED_AGREEMENT", "CERTIFIED",
)
FAILURE_STAGES = (
    "eligibility", "task_freeze", "dispatch", "transport", "parse", "binding", "decode",
    "deterministic_check", "formal_check", "translation", "translation_validation",
)
FAILURE_FIELDS = ("failure_category", "failure_stage", "failure_detail_code")
CERTIFICATION_BASES = ("COMPILED_DERIVATIVE", "ESTIMAND_TEMPLATE", "CONDITIONAL_DECLARED_TANGENT")
CERTIFICATION_SCOPES = ("FULL_MODEL_ROUTE", "CONDITIONAL")
CERTIFICATION_FIELDS = ("certification_basis", "certification_scope")
# The scalar proof-scope bases ``execution._certified`` accepts.
_CERTIFICATION_BASES = ("COMPILED_DERIVATIVE", "ESTIMAND_TEMPLATE")


def detail_code(text: Any, *, prefix: str = "") -> str:
    """A bounded ``[A-Z0-9_]`` slug; never free text."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").upper()
    if prefix:
        slug = prefix + ("_" + slug if slug else "")
    return slug[:120] or "UNSPECIFIED"


def failure(category: str, stage: str, detail: str) -> dict[str, str]:
    if category not in FAILURE_CATEGORIES:
        raise ValueError(f"unknown failure category {category!r}")
    if stage not in FAILURE_STAGES:
        raise ValueError(f"unknown failure stage {stage!r}")
    return {"failure_category": category, "failure_stage": stage, "failure_detail_code": detail_code(detail)}


def certified(basis: str, scope: str, detail: str) -> dict[str, str]:
    """A ``CERTIFIED`` label that also names its certification basis and scope."""
    if basis not in CERTIFICATION_BASES:
        raise ValueError(f"unknown certification basis {basis!r}")
    if scope not in CERTIFICATION_SCOPES:
        raise ValueError(f"unknown certification scope {scope!r}")
    return {**failure("CERTIFIED", "formal_check", detail),
            "certification_basis": basis, "certification_scope": scope}


def scalar_certification_scope(scope: Mapping[str, Any]) -> str:
    """``CONDITIONAL`` when a scalar certificate is relative to a DECLARED tangent."""
    return "CONDITIONAL" if scope.get("tangent_connection") == "DECLARED" else "FULL_MODEL_ROUTE"


def copy_failure(row: Mapping[str, Any]) -> dict[str, Any]:
    return {key: row[key] for key in FAILURE_FIELDS + CERTIFICATION_FIELDS if key in row}


# Transport ---------------------------------------------------------------

_OUTPUT_LIMIT_BLOCKERS = frozenset({
    "local_reply_byte_limit", "api_reply_byte_limit", "final_answer_byte_limit", "transport_output_byte_limit",
    "artifact_byte_limit", "artifact_nonregular_or_byte_limit", "claude_reply_truncated_max_tokens",
})
# Replies that reached the client but violated the proposal-only protocol.
_MODEL_PROTOCOL_BLOCKERS = frozenset({
    "local_tool_call_refused", "api_tool_call_refused", "unexpected_tool_event_in_proposal_only_session",
    "unclosed_private_reasoning_channel", "claude_tool_use_refused", "claude_permission_denials_present",
    "claude_server_tool_use_refused", "claude_multi_turn_session_refused", "claude_subagent_refused",
})


def classify_provider_exception(exc: BaseException) -> dict[str, Any]:
    """An exception raised by ``provider.request`` before a receipt existed.

    A request refused for its size also names the prompt's bytes and the limit
    (``prompt_bytes``, ``max_prompt_bytes``).
    """
    from .runtime_providers import ProviderLimit, ProviderNotRun, ProviderTokenOverflow

    if isinstance(exc, ProviderTokenOverflow):
        return failure("NOT_DISPATCHED_CAP", "dispatch", ProviderTokenOverflow.blocker)
    if isinstance(exc, ProviderLimit):
        label: dict[str, Any] = failure("NOT_DISPATCHED_CAP", "dispatch", str(exc))
        if exc.prompt_bytes is not None and exc.max_prompt_bytes is not None:
            label.update(prompt_bytes=exc.prompt_bytes, max_prompt_bytes=exc.max_prompt_bytes)
        return label
    if isinstance(exc, ProviderNotRun):
        return failure("INFRA_TRANSPORT", "dispatch", str(exc))
    return failure("INFRA_TRANSPORT", "transport", str(exc) or type(exc).__name__)


def classify_provider_reply(reply: Any) -> dict[str, str] | None:
    """A receipt that is not PROPOSAL_RETURNED; ``None`` for a returned proposal."""
    data = asdict(reply) if is_dataclass(reply) and not isinstance(reply, type) else dict(reply)
    status, blocker = data.get("status"), str(data.get("blocker") or "")
    diagnostics = data.get("failure_diagnostics") or {}
    if status == "PROPOSAL_RETURNED":
        return None
    if status == "NOT_RUN":
        return failure("INFRA_TRANSPORT", "dispatch", blocker or "NOT_RUN")
    # local_llama and openai_compatible_api share one chat-completions transport.
    match = re.fullmatch(r"(local|api)_http_([0-9]{3})", blocker)
    if match:
        classification = diagnostics.get("classification") if isinstance(diagnostics, dict) else None
        suffix = "_" + classification if isinstance(classification, str) and classification != "UNCLASSIFIED" else ""
        return failure("INFRA_SERVER_REJECT", "transport", f"{match[1].upper()}_HTTP_{match[2]}{suffix}")
    if blocker in _OUTPUT_LIMIT_BLOCKERS:
        return failure("INFRA_OUTPUT_LIMIT", "transport", blocker)
    if blocker in ("local_reply_incomplete_or_tool_call", "api_reply_incomplete_or_tool_call"):
        prefix = blocker.split("_", 1)[0].upper()
        finish = diagnostics.get("finish_reason") if isinstance(diagnostics, dict) else None
        if finish == "length":
            return failure("INFRA_OUTPUT_LIMIT", "transport", f"{prefix}_FINISH_REASON_LENGTH")
        if finish in ("tool_calls", "function_call"):
            return failure("MODEL_MALFORMED", "transport", f"{prefix}_FINISH_REASON_TOOL_CALL")
        return failure("INFRA_TRANSPORT", "transport", f"{prefix}_FINISH_REASON_{finish}")
    if blocker in _MODEL_PROTOCOL_BLOCKERS:
        return failure("MODEL_MALFORMED", "transport", blocker)
    return failure("INFRA_TRANSPORT", "transport", blocker or str(status or "UNKNOWN"))


# Rejected provider requests ------------------------------------------------

_HTTP_DETAIL = re.compile(r"(?:LOCAL|API)_HTTP_([0-9]{3})")
_SECRET_TEXT = re.compile(
    r"(?i)(?:bearer\s+\S+|\bsk-[A-Za-z0-9_\-]{6,}|\b(?:x-api-key|authorization|api[_-]?key)\b\s*[:=]?\s*\S+)")
REJECTION_MESSAGE_LIMIT = 200


def sanitise_provider_message(text: Any, limit: int = REJECTION_MESSAGE_LIMIT) -> str:
    """The first ``limit`` characters of a provider's error message, safe to print.

    Whitespace and control characters are collapsed, and anything shaped like a
    key or an authorisation header is replaced before the text is cut. Only the
    provider's own message goes in: never a header, the request or the key.
    """
    cleaned = " ".join("".join(ch if ch.isprintable() else " " for ch in str(text)).split())
    return _SECRET_TEXT.sub("[REDACTED]", cleaned)[:limit]


def provider_rejection(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """The rejected-request summary of one attempt row, or ``None``.

    A row qualifies when its provider answered HTTP 4xx/5xx
    (``INFRA_SERVER_REJECT``, detail ``API_HTTP_<status>`` or
    ``LOCAL_HTTP_<status>``). The row's own labels are reported unchanged; this
    only reads them.
    """
    if row.get("failure_category") != "INFRA_SERVER_REJECT":
        return None
    match = _HTTP_DETAIL.match(str(row.get("failure_detail_code") or ""))
    if match is None:
        return None
    provider = row.get("provider")
    diagnostics = provider.get("failure_diagnostics") if isinstance(provider, Mapping) else None
    if not isinstance(diagnostics, Mapping):
        diagnostics = {}
    message = sanitise_provider_message(diagnostics.get("error_message") or "no message in the provider reply")
    out: dict[str, Any] = {"stage": row.get("stage"), "http_status": int(match[1]),
                           "failure_category": row["failure_category"],
                           "failure_detail_code": row["failure_detail_code"], "message": message}
    if diagnostics.get("config_hint"):
        out["hint"] = sanitise_provider_message(diagnostics["config_hint"])
    return out


def provider_rejections(attempts: Any) -> list[dict[str, Any]]:
    """Every rejected provider request among an execution record's ``attempts``."""
    return [item for item in (provider_rejection(row) for row in attempts or () if isinstance(row, Mapping))
            if item is not None]


#: The request a stage sends, when it is not a proposal request.
_REQUEST_KIND = {"translation": "translation request"}


def rejection_text(rejection: Mapping[str, Any]) -> str:
    """One line: what the provider refused, with the configuration hint when there is one."""
    kind = _REQUEST_KIND.get(str(rejection.get("stage") or ""), "proposal request")
    text = (f"{kind} rejected by the provider (HTTP {rejection['http_status']}): "
            f"{rejection['message']}")
    return text + (f"; hint: {rejection['hint']}" if rejection.get("hint") else "")


# Proposals that were not accepted for their form --------------------------

#: What each refusal code of the strict proposal parser means, in one line.
_PARSE_MEANINGS = {
    "MARKDOWN_FENCED_JSON": "the reply is a JSON object inside a Markdown code fence; the reply must be the "
                            "JSON object only",
    "JSON_EMBEDDED_IN_TEXT": "the reply has text before or after the JSON object; the reply must be the "
                             "JSON object only",
    "PROPOSAL_NOT_JSON": "the reply is not valid JSON",
    "PROPOSAL_BYTE_LIMIT": "the reply exceeds the size limit of a proposal",
    "PROPOSAL_NOT_OBJECT": "the reply is JSON but not an object",
    "PROPOSAL_NONFINITE_CONSTANT": "the reply contains NaN or Infinity",
    "PROPOSAL_DUPLICATE_KEY": "the reply repeats a key of the JSON object",
    "PROPOSAL_NESTING_LIMIT": "the reply nests deeper than the parser allows",
    "PROPOSAL_JSON_CONTRACT": "the reply breaks the closed JSON contract of a proposal",
}
#: The refusals of the stage after the parse, when the JSON object was read but its
#: ``candidate_ir`` is not a closed raw replay record.
_DECODE_MEANINGS = {
    "RAW_REPLAY_DECODE": "the JSON object was read but its candidate_ir is not a valid raw replay record",
    "CANDIDATE_IR_JSON_STRING": "candidate_ir is a JSON string; it must be the JSON object itself",
    "RAW_REPLAY_VERSION_TAG": "candidate_ir lacks the \"version\": 1 tag of a raw replay record",
    "RAW_REPLAY_ENVELOPE_MISSING": "candidate_ir is a bare node; it must be {\"version\": 1, \"node\": ...}",
}
_DETAIL_CHARS = 120
#: Parse refusals whose parser message says something the code does not (a fence or text
#: around the object is fully described by its code).
_DETAIL_PARSE_CODES = frozenset({"PROPOSAL_NOT_JSON", "PROPOSAL_JSON_CONTRACT", "PROPOSAL_DUPLICATE_KEY",
                                 "PROPOSAL_NESTING_LIMIT", "PROPOSAL_NOT_OBJECT"})
_PROMPT_LIMIT_CODE = "PROMPT_MUST_BE_NONEMPTY_AND_WITHIN_MAX_PROMPT_BYTES"
_PROPOSAL_ROW_STATUSES = ("MALFORMED_OR_REJECTED_PROPOSAL", "MALFORMED")


def proposal_refusal(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """The not-accepted summary of one attempt row, or ``None``.

    A row qualifies when the reply broke the proposal contract at the parse
    stage (``MODEL_MALFORMED`` or ``ADAPTER_NONSEMANTIC_REJECT``), when the
    reply was cut at an output limit, or when the request was refused locally
    because the prompt exceeds ``max_prompt_bytes``. The row's own labels are
    reported unchanged; this only reads them and adds the one-line meaning.
    """
    category, code = row.get("failure_category"), str(row.get("failure_detail_code") or "")
    if category == "NOT_DISPATCHED_CAP" and code == _PROMPT_LIMIT_CODE:
        size, limit = row.get("prompt_bytes"), row.get("max_prompt_bytes")
        meaning = ("request not sent: prompt " + (f"{size} bytes " if size is not None else "")
                   + "exceeds max_prompt_bytes" + (f" {limit}" if limit is not None else ""))
        out: dict[str, Any] = {"stage": row.get("stage"), "failure_category": category,
                               "failure_detail_code": code, "meaning": meaning, "sent": False}
        for key in ("prompt_bytes", "max_prompt_bytes"):
            if row.get(key) is not None:
                out[key] = row[key]
        return out
    stage = row.get("failure_stage")
    detail = ""
    if row.get("status") in _PROPOSAL_ROW_STATUSES and stage in ("parse", "decode") \
            and category in ("MODEL_MALFORMED", "ADAPTER_NONSEMANTIC_REJECT"):
        meaning = (_PARSE_MEANINGS if stage == "parse" else _DECODE_MEANINGS).get(
            code, "the reply broke the closed JSON contract of a proposal")
        # The parser's own short message (a position, a key name): one line, bounded.
        if stage == "decode" or code in _DETAIL_PARSE_CODES:
            detail = " ".join(str(row.get("reason") or "").split())[:_DETAIL_CHARS]
    elif category == "INFRA_OUTPUT_LIMIT" and "provider" in row:
        meaning = "the reply was cut at the output limit; raise max_output_tokens in the provider file"
    else:
        return None
    if detail and detail not in meaning:
        meaning = f"{meaning}: {detail}"
    return {"stage": row.get("stage"), "failure_category": category, "failure_detail_code": code,
            "meaning": meaning, "sent": True}


def proposal_refusals(attempts: Any) -> list[dict[str, Any]]:
    """Every proposal not accepted for its form or size among an execution record's ``attempts``."""
    return [item for item in (proposal_refusal(row) for row in attempts or () if isinstance(row, Mapping))
            if item is not None]


def refusal_text(item: Mapping[str, Any]) -> str:
    """One line: ``proposal not accepted: <code> (<meaning>)``, or the request-not-sent form."""
    if not item.get("sent", True):
        return str(item["meaning"])
    return f"proposal not accepted: {item['failure_detail_code']} ({item['meaning']})"


# Parsing -----------------------------------------------------------------

_FENCE = re.compile(r"\A```(?:json|JSON)?[ \t]*\n?(.*?)\n?```\Z", re.S)


def nonsemantic_wrapper(text: Any, parse: Callable[[str], Any]) -> str | None:
    """Diagnostic-only lenient re-parse; the result is NEVER used as a proposal.

    Returns a detail code when the strict contract rejected the reply but the
    same ``parse`` accepts it after removing a Markdown fence or the text around
    one outermost JSON object; otherwise ``None``.
    """
    if type(text) is not str:
        return None
    stripped = text.strip()
    candidates = []
    fenced = _FENCE.match(stripped)
    if fenced:
        candidates.append(("MARKDOWN_FENCED_JSON", fenced.group(1)))
    start, end = stripped.find("{"), stripped.rfind("}")
    if 0 <= start < end and (start, end) != (0, len(stripped) - 1):
        candidates.append(("JSON_EMBEDDED_IN_TEXT", stripped[start:end + 1]))
    for code, inner in candidates:
        try:
            parse(inner)
        except (ValueError, TypeError, RecursionError):
            continue
        return code
    return None


def classify_proposal_parse_failure(text: Any, exc: BaseException,
                                    parse: Callable[[str], Any]) -> dict[str, str]:
    """``_closed_json`` refused the reply text."""
    lenient = nonsemantic_wrapper(text, parse)
    if lenient is not None:
        return failure("ADAPTER_NONSEMANTIC_REJECT", "parse", lenient)
    message = str(exc)
    if isinstance(exc, json.JSONDecodeError):
        code = "PROPOSAL_NOT_JSON"
    elif message in ("NaN", "Infinity", "-Infinity"):
        code = "PROPOSAL_NONFINITE_CONSTANT"
    elif message.startswith("duplicate proposal key"):
        code = "PROPOSAL_DUPLICATE_KEY"
    elif message.startswith("JSON nesting"):
        code = "PROPOSAL_NESTING_LIMIT"
    elif message.startswith("proposal exceeds"):
        code = "PROPOSAL_BYTE_LIMIT"
    elif message.startswith("proposal must be a JSON object"):
        code = "PROPOSAL_NOT_OBJECT"
    else:
        code = "PROPOSAL_JSON_CONTRACT"
    return failure("MODEL_MALFORMED", "parse", code)


def classify_proof_proposal_binding(proposal: Any, task_sha256: str) -> dict[str, str] | None:
    """Read-only mirror of ``ProofTask.apply``'s admission checks, for labels only."""
    if type(proposal) is not dict or set(proposal) != {"task_sha256", "proof_body"}:
        return failure("MODEL_MALFORMED", "binding", "PROOF_PROPOSAL_KEYS")
    if proposal["task_sha256"] != task_sha256:
        return failure("MODEL_BINDING_ERROR", "binding", "TASK_SHA256_MISMATCH")
    body = proposal["proof_body"]
    try:
        invalid = type(body) is not str or not body.strip() or len(body.encode()) > 65536 or "\x00" in body
    except UnicodeError:
        invalid = True
    if invalid:
        return failure("MODEL_MALFORMED", "binding", "PROOF_BODY_INVALID")
    return None


# Checked results -----------------------------------------------------------

_TIMEOUT_MARKS: tuple[str, ...] | None = None


def _timeout_marks() -> tuple[str, ...]:
    global _TIMEOUT_MARKS
    if _TIMEOUT_MARKS is None:
        from .formal.runner import AUDIT_TIMEOUT_MARK, COMPILE_TIMEOUT_MARK

        _TIMEOUT_MARKS = (COMPILE_TIMEOUT_MARK, AUDIT_TIMEOUT_MARK)
    return _TIMEOUT_MARKS


def _lean_failure(runner: Mapping[str, Any] | None) -> dict[str, str]:
    runner = runner or {}
    status = str(runner.get("status") or "NOT_RUN")
    reason = str(runner.get("reason") or "")
    if status == "UNAVAILABLE" or any(mark in reason for mark in _timeout_marks()):
        return failure("VERIFIER_INCOMPLETE", "formal_check", "LEAN_" + status + "_NOT_COMPLETED")
    if status in ("PROOF_FAILED", "REJECTED"):
        return failure("MODEL_INCORRECT", "formal_check", "LEAN_" + status)
    return failure("VERIFIER_INCOMPLETE", "formal_check", "LEAN_" + status)


#: Output-gate reason codes that REFUTE the candidate (they mirror
#: ``pipeline._REFUTING_REASONS``; kept literal so this module stays import-light).
_REFUTING_WITHHELD_CODES = frozenset({"NUMERICAL_FAIL", "CONTINUOUS_REFUTATION",
                                      "TANGENT_NOT_IN_TANGENT", "PROJECTION_LAWS_VIOLATED"})
#: Verdicts that already carry their own class under a withheld candidate and are
#: classified by the ordinary rules below (refutations and faults keep theirs).
_WITHHELD_KEEPS_VERDICT_CLASS = frozenset({
    "NUMERICAL_VERIFICATION_FAILED", "CANDIDATE_NOT_EFFICIENT_FOR_MODEL",
    "INCONSISTENT_VERIFICATION_RESULTS", "DERIVATION_FAILED", "REQUIRED_CHECKS_INCOMPLETE",
})


def _classify_withheld(verdict: str, withheld: Mapping[str, Any]) -> dict[str, str] | None:
    """Class of a result whose candidate was WITHHELD by the output gate, else ``None``.

    A withheld run released no answer, so whatever its verdict says about the
    formal stage (``FORMAL_VERIFICATION_UNSUPPORTED``, ``NOT_COMPLETED``, a Lean
    ``PROOF_FAILED``, even ``NUMERICALLY_VERIFIED_ONLY``) it is not agreement and
    not a refutation of the candidate: ``VERIFIER_INCOMPLETE``. Reason codes that
    refute the candidate keep the refutation class (``MODEL_INCORRECT``); the
    verdicts in :data:`_WITHHELD_KEEPS_VERDICT_CLASS` are left to the ordinary
    rules (which already do the right thing for them).
    """
    if verdict in _WITHHELD_KEEPS_VERDICT_CLASS:
        return None
    codes = [str(c) for c in (withheld.get("reason_codes") or ())]
    refuting = [c for c in codes if c in _REFUTING_WITHHELD_CODES]
    if refuting:
        return failure("MODEL_INCORRECT", "deterministic_check", "WITHHELD_" + "_".join(refuting))
    return failure("VERIFIER_INCOMPLETE", "deterministic_check",
                   "WITHHELD_" + "_".join(codes or ["UNSPECIFIED"]))


def classify_pipeline_result(report: Mapping[str, Any]) -> dict[str, str]:
    """A scalar ``PipelineResult.to_dict()``; mirrors ``execution._certified``."""
    verdict = str(report.get("verdict") or "")
    scope = report.get("proof_scope")
    formal = report.get("formal_verification")
    withheld = report.get("candidate_withheld")
    if isinstance(withheld, Mapping) and withheld:
        labelled = _classify_withheld(verdict, withheld)
        if labelled is not None:
            return labelled
    if verdict == "FORMALLY_VERIFIED":
        basis = scope.get("certification_basis") if isinstance(scope, dict) else None
        if isinstance(scope, dict) and basis in _CERTIFICATION_BASES:
            return certified(str(basis), scalar_certification_scope(scope), str(basis))
        return failure("UNVERIFIED_AGREEMENT", "formal_check", "FORMAL_WITHOUT_CERTIFICATION_BASIS")
    if verdict in ("NUMERICAL_VERIFICATION_FAILED", "CANDIDATE_NOT_EFFICIENT_FOR_MODEL"):
        return failure("MODEL_INCORRECT", "deterministic_check", verdict)
    if verdict == "FORMAL_VERIFICATION_NOT_COMPLETED":
        return failure("VERIFIER_INCOMPLETE", "formal_check",
                       "NOT_COMPLETED_" + str(report.get("formal_not_completed_reason") or "UNKNOWN"))
    if verdict == "FORMAL_PROOF_FAILED":
        proposal = report.get("proof_proposal")
        if isinstance(proposal, dict) and proposal.get("status") == "UNSUPPORTED" and isinstance(formal, dict) \
                and formal.get("status") == "REJECTED" and formal.get("reason") == proposal.get("reason"):
            # The pipeline refused the proposal before any compile. The caller
            # refines this with classify_proof_proposal_binding when it has it.
            return failure("VERIFIER_INCOMPLETE", "binding", "PROOF_PROPOSAL_CONTRACT_REFUSED")
        return _lean_failure(formal if isinstance(formal, dict) else None)
    if verdict == "NUMERICALLY_VERIFIED_ONLY":
        if isinstance(formal, dict) and formal.get("status") == "UNAVAILABLE":
            return failure("VERIFIER_INCOMPLETE", "formal_check", "LEAN_UNAVAILABLE")
        return failure("UNVERIFIED_AGREEMENT", "formal_check",
                       "NUMERIC_ONLY_NO_FORMAL_RESULT" if formal is None else "NUMERIC_ONLY_FORMAL_UNSUPPORTED")
    if verdict == "REQUIRED_CHECKS_INCOMPLETE":
        # Output gate: a required check did not complete; nothing was released.
        return failure("VERIFIER_INCOMPLETE", "deterministic_check", verdict)
    if verdict in ("FORMAL_VERIFICATION_UNSUPPORTED", "INCONSISTENT_VERIFICATION_RESULTS", "DERIVATION_FAILED"):
        return failure("VERIFIER_INCOMPLETE", "deterministic_check", verdict)
    return failure("VERIFIER_INCOMPLETE", "deterministic_check", "UNCLASSIFIED_VERDICT_" + verdict)


def classify_native_formal(formal: Mapping[str, Any]) -> dict[str, str]:
    """A native ``system_request._conditional_formal`` record.

    An accepted native record is a CONDITIONAL certificate: relative to the
    DECLARED score tangent, never shown to be the full model tangent. It is
    labelled ``CERTIFIED`` with that basis and scope, never merged with a
    scalar certificate relative to a compiled derivative or estimand template.
    """
    if formal.get("accepted") is True:
        return certified("CONDITIONAL_DECLARED_TANGENT", "CONDITIONAL",
                         str(formal.get("status") or "ACCEPTED"))
    if formal.get("status") == "REJECTED_AUDIT_GATES":
        checks = formal.get("checks") or {}
        failed = sorted(name for name, passed in checks.items() if not passed)
        if "contained" in failed:
            return failure("VERIFIER_INCOMPLETE", "formal_check", "AUDIT_GATE_UNCONTAINED")
        return failure("MODEL_INCORRECT", "formal_check", "AUDIT_GATES_" + "_".join(failed))
    runner = formal.get("runner")
    return _lean_failure(runner if isinstance(runner, dict) else {"status": formal.get("status")})


def envelope_certification(envelope: Mapping[str, Any]) -> dict[str, str]:
    """``certification_basis``/``certification_scope`` of a certified envelope.

    Reads an ``execute_request`` envelope as recorded: a scalar
    ``FORMALLY_VERIFIED`` (reported only when ``execution._certified`` holds)
    is labelled from its selected result's proof scope; a native
    ``CONDITIONAL_CERTIFICATE`` (set only when the checker accepted) from its
    selected formal record. ``{}`` for any other status. Never re-decides.
    """
    status = envelope.get("status")
    label: Mapping[str, Any] = {}
    if envelope.get("family") == "scalar":
        if status != "FORMALLY_VERIFIED":
            return {}
        execution = envelope.get("result")
        selected = execution.get("result") if isinstance(execution, Mapping) else None
        if isinstance(selected, Mapping):
            label = classify_pipeline_result(selected)
    elif status == "CONDITIONAL_CERTIFICATE":
        selection = envelope.get("selection")
        formal = selection.get("formal") if isinstance(selection, Mapping) else None
        label = (classify_native_formal(formal) if isinstance(formal, Mapping) and formal.get("accepted") is True
                 else certified("CONDITIONAL_DECLARED_TANGENT", "CONDITIONAL", "CONDITIONAL_CERTIFICATE"))
    else:
        return {}
    return {key: str(label[key]) for key in CERTIFICATION_FIELDS if key in label}


# Restricted-model efficiency (report-only) ---------------------------

#: ``restricted_efficiency_status`` values under which a
#: ``NUMERICALLY_VERIFIED_ONLY`` verdict may be counted as a success: the
#: tangent is all of L²₀(P) (every influence function is efficient, nothing
#: beyond the sampled falsifier to check), or the complete-basis record
#: (``numeric.restricted_model_efficiency``) PASSED. Any other status --
#: ``FAIL``, ``ERROR``, ``NOT_CHECKED``, ``NOT_RECORDED``, ``TANGENT_UNKNOWN`` --
#: means the verdict on a restricted model rests on sampled directions only.
RESTRICTED_EFFICIENCY_COUNTABLE = ("NOT_APPLICABLE_FULL_TANGENT", "PASS")


def restricted_efficiency_status(report: Mapping[str, Any] | None) -> str:
    """The complete-basis status of a scalar ``PipelineResult.to_dict()``.

    ``NOT_APPLICABLE_FULL_TANGENT`` when the tangent is all of L²₀(P); the
    attached record's own ``status`` (``PASS``/``FAIL``/``ERROR``/
    ``NOT_CHECKED``) on a restricted tangent; ``NOT_RECORDED`` for a restricted
    tangent without a record; ``TANGENT_UNKNOWN`` when no tangent was recorded.
    A label for counting only; no verdict reads it.
    """
    if not isinstance(report, Mapping):
        return "TANGENT_UNKNOWN"
    numerical = report.get("numerical_verification")
    record = numerical.get("restricted_model_efficiency") if isinstance(numerical, Mapping) else None
    if isinstance(record, Mapping) and record:
        return str(record.get("status") or "UNKNOWN")
    tangent = report.get("tangent_verification")
    if isinstance(tangent, Mapping) and type(tangent.get("is_full")) is bool:
        return "NOT_APPLICABLE_FULL_TANGENT" if tangent["is_full"] else "NOT_RECORDED"
    return "TANGENT_UNKNOWN"


def numeric_only_success(verdict: Any, restricted_status: Any) -> bool:
    """May a ``NUMERICALLY_VERIFIED_ONLY`` verdict be counted as a success?

    Only when the restricted-model record PASSED or the tangent is full.
    """
    return verdict == "NUMERICALLY_VERIFIED_ONLY" and restricted_status in RESTRICTED_EFFICIENCY_COUNTABLE
