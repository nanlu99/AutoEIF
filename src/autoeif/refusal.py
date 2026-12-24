"""One small, uniform record for every "cannot handle" outcome.

AutoEIF says "cannot handle" in several forms: a ``SpecError``, an
adjudication verdict, a ``DERIVATION_FAILED`` with free text, a free-text
``formal_unsupported_reason``, ``candidate_withheld.reason_codes``, a
numerical ``status`` and a Lean ``status``. This module maps each of them to::

    {"module": "M1".."M5", "reason_code": <bounded slug>, "detail": <text, <= 400 chars>}

``module`` is the AutoEIF module that stopped (M1 specification, M2 symbolic
differentiation, M3 model-aware construction, M4 numerical and formal
verification, M5 reporting and the output gate). ``reason_code`` is a
:func:`autoeif.failure_taxonomy.detail_code` slug. A certified result has no
refusal (``None``).

This is reporting only. It reads a finished result and never changes a
verdict, a selection or an exit code. It is attached to the execution
envelope and the assist record, never to ``PipelineResult.to_dict()``.
When the candidate was withheld by the output gate, ``detail`` names reason
codes only and never quotes text that could contain the candidate.
"""
from __future__ import annotations

from typing import Any, Mapping

from .failure_taxonomy import detail_code

MODULES = ("M1", "M2", "M3", "M4", "M5")
DETAIL_LIMIT = 400
#: Codes recorded by ``pipeline._refused`` at its early ``DERIVATION_FAILED``
#: returns: FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED, CANDIDATE_OUTSIDE_IR,
#: DERIVATIVE_OUTSIDE_IR and the open-ended DERIVATION_EXCEPTION_<type>.
FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED = "FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED"
_CERTIFICATION_BASES = ("COMPILED_DERIVATIVE", "ESTIMAND_TEMPLATE")
_SKIPPED_FORMAL = "formal verification skipped by caller"


def refusal(module: str, reason_code: str, detail: Any = "") -> dict[str, str]:
    """The record itself; ``reason_code`` is slugged, ``detail`` truncated."""
    if module not in MODULES:
        raise ValueError(f"unknown module {module!r}")
    return {"module": module, "reason_code": detail_code(reason_code),
            "detail": str(detail or "")[:DETAIL_LIMIT]}


def from_spec_error(exc: BaseException) -> dict[str, str]:
    """A ``SpecError`` (or other parser refusal) of the typed problem."""
    return refusal("M1", "SPEC_INVALID", str(exc) or type(exc).__name__)


def raw_replay_unsupported(detail: Any = "") -> dict[str, str]:
    """AutoEIF's candidate has no closed raw-replay encoding (no proposal task)."""
    return refusal("M2", "RAW_REPLAY_UNSUPPORTED", detail)


def from_result(result: Any) -> dict[str, str] | None:
    """The refusal of a ``PipelineResult`` (``None`` when it is certified)."""
    from .pipeline import refusal_code

    return from_report(result.to_dict(), derivation_code=refusal_code(result))


def from_report(report: Mapping[str, Any], *, derivation_code: str = "") -> dict[str, str] | None:
    """The refusal of a ``PipelineResult.to_dict()`` (``None`` when certified).

    ``derivation_code`` is the code ``pipeline._refused`` recorded on the
    result object; a serialised report alone does not carry it, and a
    ``DERIVATION_FAILED`` without it maps to ``M2`` / ``DERIVATION_FAILED``.
    """
    verdict = str(report.get("verdict") or "")
    withheld = report.get("candidate_withheld")
    codes = [str(code) for code in ((withheld or {}).get("reason_codes") or ())] \
        if isinstance(withheld, Mapping) else []

    def detail(text: Any) -> str:
        # Output gate: a withheld run's free text can quote the candidate.
        if withheld:
            return "candidate withheld by the output gate; reason codes: " + (", ".join(codes) or "none")
        return str(text or "")

    if verdict in ("NOT_IDENTIFIED", "WITNESS_REPLAY_FAILED"):
        adjudication = report.get("adjudication")
        reason = (adjudication.get("structural_reason") if isinstance(adjudication, Mapping) else "") \
            or report.get("error")
        return refusal("M1", verdict, detail(reason))
    if verdict == "DERIVATION_FAILED":
        code = derivation_code or "DERIVATION_FAILED"
        module = "M1" if code == FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED else "M2"
        return refusal(module, code, detail(report.get("error")))
    if verdict in ("NUMERICAL_VERIFICATION_FAILED", "INCONSISTENT_VERIFICATION_RESULTS"):
        # A refutation or a contradiction keeps its class, withheld or not.
        return refusal("M4", verdict, detail(_first_warning(report)))
    tangent = [code for code in codes if code.startswith("TANGENT_")]
    if tangent:
        return refusal("M3", tangent[0], detail(""))
    if verdict == "CANDIDATE_NOT_EFFICIENT_FOR_MODEL":
        return refusal("M3", verdict, detail(_first_warning(report)))
    if verdict == "REQUIRED_CHECKS_INCOMPLETE":
        return refusal("M5", "WITHHELD_" + "_".join(codes or ["UNSPECIFIED"]), detail(""))
    formal = report.get("formal_verification")
    formal = formal if isinstance(formal, Mapping) else {}
    if verdict == "FORMALLY_VERIFIED":
        scope = report.get("proof_scope")
        if isinstance(scope, Mapping) and scope.get("certification_basis") in _CERTIFICATION_BASES:
            return None
        return refusal("M5", "FORMAL_WITHOUT_CERTIFICATION_BASIS",
                       detail("the kernel accepted a theorem without a certification basis"))
    # AutoEIF's symbolic bound refused to bind the derivative (comparison timed
    # out / too large): whatever Lean said about the unbound statement is not the
    # reason the run is refused.
    binding = report.get("retained_derivative_binding")
    binding = binding if isinstance(binding, Mapping) else {}
    bound_code = str(binding.get("reason_code") or "")
    if bound_code and verdict in ("FORMAL_VERIFICATION_NOT_COMPLETED", "FORMAL_PROOF_FAILED"):
        return refusal("M4", bound_code, detail(binding.get("reason")))
    if verdict == "FORMAL_VERIFICATION_NOT_COMPLETED":
        return refusal("M4", "LEAN_NOT_COMPLETED_" + str(report.get("formal_not_completed_reason") or "UNKNOWN"),
                       detail(report.get("formal_not_completed_detail")))
    if verdict == "FORMAL_PROOF_FAILED":
        return refusal("M4", "LEAN_" + str(formal.get("status") or "PROOF_FAILED"), detail(formal.get("reason")))
    if verdict in ("NUMERICALLY_VERIFIED_ONLY", "FORMAL_VERIFICATION_UNSUPPORTED"):
        numerical = report.get("numerical_verification")
        numerical = numerical if isinstance(numerical, Mapping) else {}
        status = str(numerical.get("status") or "NOT_RUN")
        if verdict == "FORMAL_VERIFICATION_UNSUPPORTED" and (
                numerical.get("incomplete_check") or status in ("ERROR", "UNSUPPORTED", "NOT_RUN")):
            code = "NUMERICAL_INCOMPLETE_CHECK" if numerical.get("incomplete_check") else "NUMERICAL_" + status
            return refusal("M4", code, detail(numerical.get("reason")))
        if bound_code:
            return refusal("M4", bound_code, detail(binding.get("reason")))
        if formal.get("status") == "UNAVAILABLE":
            return refusal("M4", "LEAN_UNAVAILABLE", detail(formal.get("reason")))
        reason = str(report.get("formal_unsupported_reason") or "")
        if reason == _SKIPPED_FORMAL:
            return refusal("M4", "FORMAL_CHECKING_DISABLED", detail(reason))
        # A route was selected but declined to render THIS candidate: the pipeline
        # recorded the specific slug (a candidate-free reason, see RouteRefusal).
        specific = str(report.get("formal_unsupported_code") or "")
        if specific:
            return refusal("M4", specific, detail(reason))
        return refusal("M4", "NO_PROOF_ROUTE", detail(reason))
    return refusal("M5", "UNCLASSIFIED_VERDICT_" + verdict, detail(report.get("error")))


def from_native(report: Mapping[str, Any]) -> dict[str, str] | None:
    """The refusal of a native (matrix/predictable) ``solve_request`` report.

    ``None`` for a ``CONDITIONAL_CERTIFICATE`` (the native acceptance).
    """
    status = str(report.get("status") or "")
    if status == "CONDITIONAL_CERTIFICATE":
        return None
    formal = report.get("formal")
    formal = formal if isinstance(formal, Mapping) else {}
    if status == "NUMERICALLY_VERIFIED_ONLY":
        return refusal("M4", "FORMAL_" + str(formal.get("status") or "NOT_RUN"), formal.get("reason"))
    if status in ("NUMERICAL_VERIFICATION_FAILED", "RESOURCE_LIMIT", "INFRASTRUCTURE_FAILURE"):
        return refusal("M4", status, report.get("reason") or formal.get("reason"))
    if status in ("UNSUPPORTED", "UNSUPPORTED_CAPABILITY"):
        return refusal("M1", "NATIVE_REQUEST_UNSUPPORTED", report.get("reason"))
    return refusal("M5", "UNCLASSIFIED_STATUS_" + status, report.get("reason"))


def _first_warning(report: Mapping[str, Any]) -> str:
    warnings = report.get("warnings")
    return str(warnings[0]) if isinstance(warnings, list) and warnings else ""
