"""End-to-end pipeline: spec → derive → canonicalise → falsify → certify → report.

One invocation walks the whole deterministic path::

    typed estimand/model
      → deterministic AutoEIF derivation
      → canonical IR + provenance hash
      → independent numerical falsification
      → deterministic Lean generation
      → Lean/StatLean kernel verification
      → deterministic report

No LLM is involved anywhere in this path.

Verdicts are strict. ``FORMALLY_VERIFIED`` requires a
completed Lean certificate — a numerical PASS can never produce it. And a
disagreement between the two layers is escalated to
``INCONSISTENT_VERIFICATION_RESULTS`` rather than resolved in favour of
whichever looks better.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import sympy as sp

from . import derive as _derive_base
from .assumptions import check_not_circular
from .density_binding import JOINT
from .dsl import RV, E, Estimand, Nuisance, Prob
from .formal.config import DEFAULT_CONFIG, LeanConfig
from .formal.routes import Route, select_route, unsupported_reason
from .formal.runner import AUDIT_KILLED_MARK, check_artifact, classify_lean_failure
from .ir import (
    IRNode,
    UnsupportedConstruct,
    candidate_hash,
    from_sympy,
    raw_from_json,
    raw_to_json,
    serialize,
    to_sympy,
)
from .numeric import NumericalResult, verify_candidate
from .numeric_continuous import (
    ContinuousResult,
    verify_candidate_continuous,
)
from .project_symbolic import SymbolicProjection, project_symbolic
from .spec import ProblemSpec
from .symbols import reset_registry
from .tangent_verify import TangentResult, verify_tangent

_automatic_model: ContextVar[Any] = ContextVar("autoeif_pipeline_automatic_model", default=None)


def _derive(*args, **kwargs):
    """Route the named adapters through their ordinary DSL derivations."""
    model = _automatic_model.get()
    if model is not None:
        kwargs.setdefault("path", "auto")
        kwargs.setdefault("model", model)
    return _derive_base(*args, **kwargs)


def _auto_model(spec: ProblemSpec):
    """Translate the *declared* public geometry, not an inferred ambient model."""
    from .dsl_report import (
        NONPARAMETRIC_JOINT,
        RESTRICTED,
        DSLModelDeclaration,
        DSLVariable,
    )

    return DSLModelDeclaration(
        observation=tuple(DSLVariable(name, name not in spec.model.discrete_coordinates)
                          for name in spec.model.observation),
        description=f"typed {spec.model.kind} model",
        tangent=(NONPARAMETRIC_JOINT if spec.model.kind == "nonparametric" else RESTRICTED),
    )

__all__ = ["Verdict", "NotCompletedReason", "PipelineResult",
           "classify_incomplete_formal_run", "replay_raw_report", "run"]


def _source_spec_sha256(source: dict) -> str:
    """Hash the full typed input with the TargetProgram's canonical JSON rule."""
    encoded = json.dumps(source, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class Verdict:
    FORMALLY_VERIFIED = "FORMALLY_VERIFIED"
    NUMERICALLY_VERIFIED_ONLY = "NUMERICALLY_VERIFIED_ONLY"
    NUMERICAL_VERIFICATION_FAILED = "NUMERICAL_VERIFICATION_FAILED"
    FORMAL_VERIFICATION_UNSUPPORTED = "FORMAL_VERIFICATION_UNSUPPORTED"
    #: A proof route applied, Lean was invoked, and the KERNEL ANSWERED NO --
    #: or the trusted audit did. Strictly a rejection carrying a non-empty
    #: diagnostic. A run that was stopped by a wall clock or killed by the
    #: operating system never reaches this verdict; see
    #: FORMAL_VERIFICATION_NOT_COMPLETED.
    FORMAL_PROOF_FAILED = "FORMAL_PROOF_FAILED"
    #: The Lean run DID NOT FINISH, so neither the candidate nor its negation
    #: was established. A resource outcome, not a mathematical one.
    #:
    #: This exists because the two budgets in `formal.runner` -- one on the
    #: compile, one on the trusted audit; 900 s each by default, set by
    #: AUTOEIF_LEAN_TIMEOUT_SECONDS (`formal.config.LeanConfig.timeout_s`) --
    #: can fire on CORRECT proofs when the host is busy. Reporting those runs as FORMAL_PROOF_FAILED would tell
    #: the reader the mathematics was wrong.
    #:
    #: It is NOT a pass. It is below every verdict that reports evidence, it
    #: never renders as "verified", and `PipelineResult.formal_not_completed_
    #: reason` says which clock or which killer stopped the run.
    FORMAL_VERIFICATION_NOT_COMPLETED = "FORMAL_VERIFICATION_NOT_COMPLETED"
    DERIVATION_FAILED = "DERIVATION_FAILED"
    #: The candidate satisfies the derivative identity, so it IS an influence
    #: function -- but it does not lie in the declared tangent space, so it is
    #: not the EFFICIENT one for this model. Distinct from
    #: NUMERICAL_VERIFICATION_FAILED, which means the candidate is wrong.
    CANDIDATE_NOT_EFFICIENT_FOR_MODEL = "CANDIDATE_NOT_EFFICIENT_FOR_MODEL"
    INCONSISTENT_VERIFICATION_RESULTS = "INCONSISTENT_VERIFICATION_RESULTS"
    #: The adjudication of the target (:mod:`autoeif.adjudication`), decided BEFORE any
    #: candidate exists: the declared full-data model contains two laws with
    #: the same observed law and different target values, and that witness
    #: replayed exactly. A verdict about the TARGET, not about a candidate; no
    #: candidate is built. Only a declared ``model.full_data`` can produce it.
    NOT_IDENTIFIED = "NOT_IDENTIFIED"
    #: An identification witness was produced but did not replay. Fail-closed:
    #: neither a refusal nor a positive result, and no candidate is built.
    WITNESS_REPLAY_FAILED = "WITNESS_REPLAY_FAILED"
    #: OUTPUT GATE (OUTPUT_GATE). A
    #: REQUIRED check did not complete -- the target evaluation (work or
    #: precision limit, malformed law), the numerical derivative check, a root's
    #: validity, or, on a restricted model, the candidate's membership in the
    #: declared tangent space (with no closed-form projection applied) -- so no
    #: answer is established and none is released: ``candidate_withheld`` carries
    #: the machine-readable ``reason_codes`` and the candidate's hash, and every
    #: answer-usable payload (formula, LaTeX, IR, replay, presentation) is empty.
    #: The ONE non-pass status for incomplete checks. It is NOT a refutation, a
    #: non-identification or a claim that no EIF exists, and it never replaces a
    #: refutation (NUMERICAL_VERIFICATION_FAILED, CANDIDATE_NOT_EFFICIENT_FOR_MODEL)
    #: or a contradiction (INCONSISTENT_VERIFICATION_RESULTS); those keep
    #: their verdict and are withheld under it. Lack of a Lean proof alone never
    #: produces it.
    REQUIRED_CHECKS_INCOMPLETE = "REQUIRED_CHECKS_INCOMPLETE"


class NotCompletedReason:
    """Why a Lean run produced no answer. Each is a fact about the HOST.

    None of these says anything about the candidate, the theorem, or the
    kernel's opinion of either, and no consumer may read one as evidence in
    any direction.
    """

    #: `lean` was still elaborating the certificate when its budget expired.
    COMPILE_TIMEOUT = "compile_timeout"
    #: The trusted axiom audit -- a second Lean process that re-imports the
    #: compiled module -- was still running when ITS budget expired.
    AUDIT_TIMEOUT = "audit_timeout"
    #: The run ended without a diagnostic anyone can read: killed by a signal
    #: (which does not identify why the signal was sent), or an audit that
    #: came back with literally nothing to say. The tag ``resource_starved`` is
    #: a name only; it is not evidence of memory exhaustion.
    RESOURCE_STARVED = "resource_starved"

    ALL = (COMPILE_TIMEOUT, AUDIT_TIMEOUT, RESOURCE_STARVED)


#: Exit statuses a signal-killed child reports. `subprocess` negates the signal
#: number; a shell in between adds 128 instead. The signal identifies an
#: interrupted process, not its cause: SIGKILL alone does not establish OOM.
_SIGNAL_RETURNCODES = frozenset({-6, -7, -9, -11, -15, 134, 135, 137, 139, 143})

#: The audit's own words when it had none. `runner.audit_built_module` returns
#: `None` on several paths and the caller joins its diagnostic buffer; when the
#: buffer is empty the text is the literal string below. A timed-out audit
#: appends its own marker instead, so what lands here is a run that stopped
#: with nothing recorded.
_EMPTY_AUDIT_MARK = "The auditor said: nothing"


def classify_incomplete_formal_run(formal) -> tuple[str, str]:
    """Return the reason/detail for an interrupted Lean run, never a verdict.

    Runners report timeouts and audit signal kills as UNAVAILABLE, PROOF_FAILED
    or REJECTED. Explicit interruption diagnostics have the same meaning in
    every shape. Ordinary UNAVAILABLE
    results (missing toolchain, containment or modules) are not interrupted
    runs and keep their ordinary adjudication path.
    """
    if formal is None:
        return ("", "")
    status = getattr(formal, "status", "")
    if status not in ("PROOF_FAILED", "REJECTED", "UNAVAILABLE"):
        # In particular, diagnostic text cannot reclassify a completed pass.
        return ("", "")

    kind = classify_lean_failure(formal)
    reason = getattr(formal, "reason", "") or ""
    if kind == "TIMEOUT_COMPILE":
        return (NotCompletedReason.COMPILE_TIMEOUT, reason)
    if kind == "TIMEOUT_AUDIT":
        return (NotCompletedReason.AUDIT_TIMEOUT, reason)
    if AUDIT_KILLED_MARK in reason:
        # returncode belongs to the successful COMPILE and can be zero here;
        # the separate audit process reports its interruption in this marker.
        return (NotCompletedReason.RESOURCE_STARVED,
                "the trusted audit was interrupted by a signal before it "
                "completed; the signal does not establish why it was sent. "
                + reason)

    rc = getattr(formal, "returncode", None)
    if rc in _SIGNAL_RETURNCODES:
        # Preserve the runner's generic proof-failure sentence in the formal
        # result, but report only what this exit status establishes here.
        return (NotCompletedReason.RESOURCE_STARVED,
                f"the Lean process was interrupted by a signal (exit {rc}); "
                "the run did not complete. The exit status alone does not "
                "establish the cause; inspect process or scheduler diagnostics.")
    if status == "UNAVAILABLE":
        # No interruption evidence: dependency failures keep their own path.
        return ("", "")
    if not reason.strip():
        return (NotCompletedReason.RESOURCE_STARVED,
                "the run came back rejection-shaped with no diagnostic at all; "
                "a rejection nobody can read is not a rejection this pipeline "
                "will report as one.")
    if _EMPTY_AUDIT_MARK in reason:
        return (NotCompletedReason.RESOURCE_STARVED,
                "the trusted audit returned with nothing recorded: " + reason)
    return ("", "")


def _candidate_replay_record(node: IRNode | None) -> dict[str, Any]:
    """Optional closed transport; its narrower grammar cannot break reports."""
    if node is None:
        return {}
    try:
        return {"replay_json": raw_to_json(node, version="auto")}
    except (ValueError, RecursionError) as exc:
        # Named nuisances and some other valid compact nodes do not have a
        # closed raw replay encoding. Preserve their verdict and
        # bindings; independent consumers must leave this transport ungraded.
        return {"replay_status": "UNSUPPORTED_CAPABILITY",
                "replay_reason": str(exc)[:400] or type(exc).__name__}


#: Output gate: private per-result state of WITHHELD runs (see
#: ``PipelineResult._withheld_check_payload``), keyed by ``id(result)`` and
#: dropped when the result is garbage-collected. Guarded by a lock, so
#: concurrent runs in one process cannot interleave registry updates.
_PRIVATE: Dict[int, Dict[str, Any]] = {}
_PRIVATE_LOCK = threading.Lock()
#: Private certificate directories staged by runs still in progress on this
#: thread: removed even when the run raises.
_STAGING = threading.local()


def _private_get(result: Any, key: str) -> Any:
    with _PRIVATE_LOCK:
        return _PRIVATE.get(id(result), {}).get(key)


def _private_drop(key: int) -> None:
    with _PRIVATE_LOCK:
        _PRIVATE.pop(key, None)


def _private_set(result: Any, key: str, value: Any) -> None:
    import weakref

    with _PRIVATE_LOCK:
        slot = _PRIVATE.get(id(result))
        if slot is None:
            slot = _PRIVATE[id(result)] = {}
            weakref.finalize(result, _private_drop, id(result))
        slot[key] = value


def _refused(result: Any, code: str) -> Any:
    """Tag an early ``DERIVATION_FAILED`` return with its refusal code; returns ``result``.

    Reporting only (:mod:`autoeif.refusal`): the code lives in the private
    registry, is never serialised and is read by no verdict or gate.
    """
    if code:
        _private_set(result, "refusal_code", code)
    return result


def refusal_code(result: Any) -> str:
    """The code :func:`_refused` recorded on ``result``, or ``""``."""
    return _private_get(result, "refusal_code") or ""


def _staged_dirs() -> list:
    dirs = getattr(_STAGING, "dirs", None)
    if dirs is None:
        dirs = _STAGING.dirs = []
    return dirs


def _remove_private_dir(private: Path) -> None:
    """Remove a private certificate directory; never silently.

    On a network filesystem a just-closed file can briefly keep its directory
    busy, so removal is retried; anything left is LOGGED (it is never
    published either way)."""
    import logging
    import shutil
    import sys
    import time

    errors: list = []
    for attempt in range(5):
        if not private.exists():
            break
        if sys.version_info >= (3, 12):
            shutil.rmtree(private, onexc=lambda _f, path, exc: errors.append(f"{path}: {exc}"))
        else:
            shutil.rmtree(private, onerror=lambda _f, path, info: errors.append(f"{path}: {info[1]}"))
        if private.exists():
            time.sleep(0.1 * (attempt + 1))
    if private.exists():
        logging.getLogger(__name__).warning(
            "output gate: could not remove the private certificate directory %s: %s",
            private, "; ".join(errors)[:500] or "unknown error")
    dirs = _staged_dirs()
    if private in dirs:
        dirs.remove(private)


@dataclass
class PipelineResult:
    spec: ProblemSpec
    verdict: str
    candidate_sympy: Optional[sp.Expr] = None
    # The canonical IR node itself. Exposed because re-deriving it with
    # `from_sympy(result.candidate_sympy)` silently loses the nuisance and
    # parameter names the pipeline knew, and then raises UnsupportedConstruct on
    # any estimand with nuisances. Mutation testing needs the real node.
    candidate_node: Optional[Any] = None
    candidate_latex: str = ""
    candidate_ir: str = ""
    candidate_sha: str = ""
    #: Nonempty only for a raw encoding path. This is the checked IR's
    #: closed, self-contained replay format, not executable SymPy text.
    raw_candidate_replay: str = ""
    raw_symbolic_form: str = ""
    #: Structural compact-representation limitation, identified before checks.
    #: This is not a retry on a failed numerical or formal result.
    representation_fallback: Dict[str, Any] = field(default_factory=dict)
    #: The full typed source identifies raw replay and source-derivative proofs.
    source_spec: Dict[str, Any] = field(default_factory=dict)
    source_spec_sha256: str = ""
    #: Optional display of definition-backed statistical names. This never
    #: replaces the checked candidate or contributes to a verification status.
    statistical_presentation: Dict[str, Any] = field(default_factory=dict)
    numerical: Optional[NumericalResult] = None
    numerical_continuous: Optional[ContinuousResult] = None
    tangent: Optional[TangentResult] = None
    #: Set when the derived influence function was not in the model's tangent
    #: space and a closed-form projection replaced it. Records what was derived,
    #: so the substitution is inspectable rather than silent.
    projected_from_ir: str = ""
    projection: Optional[SymbolicProjection] = None
    formal: Optional[Any] = None
    #: What the formal certificate establishes, link by link. `None` when no
    #: certificate was produced (nothing to scope). When a certificate EXISTS
    #: this must be set: reporting refuses to print a verdict without it.
    proof_scope: Optional[Any] = None
    route: str = ""
    route_plan: Dict[str, Any] = field(default_factory=dict)
    proof_task: Optional[Any] = None
    proof_proposal: Dict[str, Any] = field(default_factory=dict)
    route_unsupported_reason: str = ""
    #: A stable upper-case slug, set only when a selected proof route refused to
    #: render THIS candidate (:class:`autoeif.formal.lean_codegen.RouteRefusal`):
    #: ``route_unsupported_reason`` then says so, without quoting the candidate.
    #: Empty otherwise, and then absent from ``to_dict()``.
    route_unsupported_code: str = ""
    #: Set exactly when the verdict is FORMAL_VERIFICATION_NOT_COMPLETED: one
    #: of `NotCompletedReason.ALL`. Empty otherwise, including on a
    #: rejection -- a consumer can therefore test this field instead of
    #: pattern-matching prose.
    formal_not_completed_reason: str = ""
    #: What stopped the run, in words. The runner's own text verbatim where
    #: that text is accurate (the two timeout messages say what happened and
    #: say not to read them as a rejection); this module's description where it
    #: is not (a signal kill still carries the runner's fixed non-zero-exit
    #: sentence about the proof not checking). The runner's string is never
    #: lost either way: `formal_verification.reason` in the JSON has it.
    formal_not_completed_detail: str = ""
    assumptions: tuple = ()
    #: What the derivation depended on and under which measures, as produced by
    #: :meth:`autoeif.result.EIFResult.dependency_contract`. Empty when the
    #: derivation did not get far enough to have one. Declared provenance is
    #: visible bookkeeping, not proved exogeneity, and a contract here says
    #: nothing about path admissibility, integrability or model efficiency.
    dependency_contract: Dict[str, Any] = field(default_factory=dict)
    #: Links the candidate actually checked to the derivation's dependency
    #: record: the record's fingerprint, the fingerprint of the expression the
    #: derivation returned, and the canonical-IR hashes of the derived candidate
    #: and of the candidate the verifiers and Lean saw, compared in that one
    #: hash space. They differ when the candidate was replaced -- by a
    #: ``candidate_override`` or by the closed-form tangent-space projection --
    #: and ``projected`` says whether the projection fired.
    contract_binding: Dict[str, Any] = field(default_factory=dict)
    #: The exceptional-law statement (``autoeif.exceptional_law``) about the
    #: TARGET in the declared model, when the estimand is a recognised
    #: selector and no declared hypothesis excludes the exhibited law. A
    #: separate axis: it never moves the verdict, and it is not a proof.
    target_obstruction: Dict[str, Any] = field(default_factory=dict)
    #: The COMPILED DERIVATIVE (representer) in canonical IR, where the derivation
    #: keeps one apart from the candidate (the fixed-point route's derivative
    #: before the definitional rewriting into Kallus and Uehara's named objects). The Lean route
    #: renders its ``hRepr`` from THIS node, so the certificate is about the
    #: derivative the derivation produced, not a template. ``None`` otherwise.
    derivative_node: Optional[Any] = None
    derivative_ir: str = ""
    derivative_sha: str = ""
    #: Immutable source declarations from the same derivation. This local proof
    #: input is not a certificate, a global registry, or executable report data.
    formal_source_bindings: Optional[Any] = field(default=None, repr=False)
    #: Provenance of the symbolic (not Lean-proved) raw-to-selected normalization used to render a
    #: raw counting candidate/derivative for a selected Lean route. Never Lean
    #: evidence; empty unless that normalization was applied.
    formal_normalization: Dict[str, Any] = field(default_factory=dict)
    #: How the certificate's derivative relates to the retained compiled one
    #: (`formal.retained_template_bridge`): LEAN_RENDERED when the route renders
    #: hRepr from the retained node, EQUAL / EQUAL_MOD_CONSTANT when a symbolic
    #: (not Lean-proved) check showed the route's template equals it, REFUSED otherwise.
    #: Empty when no route was selected. Never Lean evidence.
    retained_derivative_binding: Dict[str, Any] = field(default_factory=dict)
    #: For a derivative obtained on a point-mass path that is not legal for the
    #: target (a fixed-measure justification gap): whether it agrees with the
    #: derivative along legal affine density paths (`autoeif.legal_path_agreement`).
    #: Empty when no such gap was recorded.
    path_legality: Dict[str, Any] = field(default_factory=dict)
    #: The :class:`autoeif.adjudication.AdjudicationRecord` of
    #: the TARGET (as a plain record), decided by :func:`run` before any
    #: candidate existed. Empty only for a result not produced by :func:`run`.
    adjudication: Dict[str, Any] = field(default_factory=dict)
    #: Every open condition this run used and did not discharge: the
    #: adjudicator's (prose-only identification, undecided identification), and
    #: each quotient denominator / positivity / domain condition of the target
    #: program, of every derivation and of the checked candidate. Recorded
    #: unconditionally; it never moves the verdict.
    open_conditions: list = field(default_factory=list)
    #: OUTPUT_GATE: whether this run RELEASES the checked candidate as the EIF:
    #: a candidate exists, the output gate did not withhold it and no verdict
    #: refutes it. True is NOT a verification claim beyond what the verdict says.
    eif_established: bool = False
    #: OUTPUT GATE: set when a required check is incomplete or
    #: refutes the candidate -- ``{"status": "WITHHELD", "reason_codes": [...],
    #: "candidate_sha256": ..., "reason": ...}``. The candidate's identity and every
    #: check record stay; its formula, IR, LaTeX, replay and presentation do not.
    candidate_withheld: Dict[str, Any] = field(default_factory=dict)
    # Internal-only state of a WITHHELD run (output gate). Not
    # dataclass fields and not instance attributes either: it lives in the
    # module-level registry `_PRIVATE` keyed by this object's identity, so it is
    # absent from repr, ``fields``/``asdict``, ``vars()``, equality, pickling and
    # ``copy.copy`` (a copy is a different object). Read with ``getattr``:
    #   ``_withheld_check_payload``: ``(node, raw replay)`` of the withheld
    #     candidate, so an independent checker (the matrix joint check) can
    #     still refute it;
    #   ``_withheld_derivative``: ``(node, canonical IR)`` of the compiled
    #     derivative, whose representer IS the candidate's formula on a
    #     nonparametric model;
    #   ``_withheld_candidate_sympy``: the derivation's SymPy form;
    #   ``_withheld_projection``: the unredacted closed-form projection.
    _withheld_check_payload = property(lambda self: _private_get(self, "check_payload"))
    _withheld_derivative = property(lambda self: _private_get(self, "derivative"))
    _withheld_candidate_sympy = property(lambda self: _private_get(self, "candidate_sympy"))
    _withheld_projection = property(lambda self: _private_get(self, "projection"))
    #   ``_withheld_certificate_source``: the text of a withheld run's Lean
    #     certificate (deleted from disk, never published), for diagnosis.
    _withheld_certificate_source = property(lambda self: _private_get(self, "certificate_source"))
    #: OUTPUT_GATE monitor: ``{"events": [...], "counters": {event: n}, "details":
    #: [...]}``, one greppable ``OUTPUT_GATE: <event>`` per guard that fired. Empty
    #: when none did, and then omitted from the serialised record.
    output_gate: Dict[str, Any] = field(default_factory=dict)
    #: Set only by :func:`autoeif.target_derivative_request.run_requesting_target_derivative`
    #: (CLI ``--prove-target-derivative``, on by default): whether the Lean proof of
    #: the target's derivative was requested and whether it was obtained, with
    #: the path class it covers or the reason it was not obtained. Reporting
    #: only: nothing reads it to decide a verdict, a scope or an exit code.
    #: Empty for every run that did not make the request, and then omitted from
    #: the serialised record.
    target_derivative_request: Dict[str, Any] = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def __post_init__(self) -> None:
        # Declarations accepted-but-dropped at parse time (spec.py
        # DISCRETE_IGNORED_KINDS) are reported on every result, every route.
        for note in getattr(self.spec, "ignored_declarations", ()):
            if note not in self.warnings:
                self.warnings.append(note)

    error: str = ""
    #: Wall seconds of the formal route's sub-phases, for attributing a budget
    #: overrun: ``codegen`` (the route's certificate generation), ``formal``
    #: (``check_artifact`` as a whole) and, from the Lean runner, the
    #: ``lean_*`` keys it records on ``LeanResult.phase_seconds``. Measurement
    #: only: not serialised by :meth:`to_dict`, never read by a verdict.
    phase_seconds: Dict[str, float] = field(default_factory=dict, compare=False,
                                            repr=False)

    @property
    def source_domain_requirements(self) -> list[dict[str, Any]]:
        """Source-derived open domains, retained even if algebra cancels them."""
        return _source_domain_requirements(self.spec)

    @property
    def sampling_design_scope(self) -> Dict[str, Any]:
        """Separate declaration scope from population mathematical evidence."""
        from .bundle import spec_record
        from .sampling_design import assess_design, parse_inference_request, parse_sampling_design

        design = self.spec.sampling_design or parse_sampling_design(None)
        request = self.spec.inference_request or parse_inference_request(None)
        scope = assess_design(design, request).to_dict()
        scope["declarations"] = self.spec.sampling_record()
        scope["source_spec_sha256"] = _source_spec_sha256(spec_record(self.spec))
        return scope

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "estimand": self.spec.estimand.describe(),
            "model": self.spec.model.describe(),
            "sampling_design_scope": self.sampling_design_scope,
            **({"source_domain_requirements": self.source_domain_requirements}
               if self.source_domain_requirements else {}),
            "assumptions": list(self.assumptions),
            **({"source_spec": self.source_spec,
                "source_spec_sha256": self.source_spec_sha256}
               if self.source_spec else {}),
            **({"statistical_presentation": self.statistical_presentation}
               if self.statistical_presentation else {}),
            "dependency_contract": (_redact_withheld_contract(self.dependency_contract)
                                    if self.candidate_withheld else self.dependency_contract),
            "contract_binding": self.contract_binding,
            **({"candidate_withheld": self.candidate_withheld}
               if self.candidate_withheld else {}),
            "candidate": {
                "sympy": ((sp.sstr(self.candidate_sympy, order="none")
                           if self.raw_candidate_replay else str(self.candidate_sympy))
                          if self.candidate_sympy is not None else None),
                "latex": self.candidate_latex,
                "canonical_ir": self.candidate_ir,
                "sha256": self.candidate_sha,
                # Transport the node actually checked, including compact
                # candidates. This does not change representation or proof scope.
                **_candidate_replay_record(self.candidate_node),
                **({"representation": "raw", "raw_replay": self.raw_candidate_replay}
                   if self.raw_candidate_replay else {}),
                **({"symbolic_form": self.raw_symbolic_form} if self.raw_symbolic_form else {}),
                **({"representation_fallback": self.representation_fallback}
                   if self.representation_fallback else {}),
            },
            "numerical_verification": self.numerical.to_dict() if self.numerical else None,
            "numerical_verification_continuous": (
                self.numerical_continuous.to_dict()
                if self.numerical_continuous else None
            ),
            "tangent_verification": (
                self.tangent.to_dict() if self.tangent else None
            ),
            "projection": (self.projection.to_dict() if self.projection
                           else None),
            "projected_from_canonical_ir": self.projected_from_ir,
            **({"compiled_derivative": {"canonical_ir": self.derivative_ir,
                                        "sha256": self.derivative_sha}}
               if self.derivative_ir else
               # Withheld run: the identity only (see `_withheld_derivative`).
               {"compiled_derivative": {"sha256": self.derivative_sha, "withheld": True}}
               if self.derivative_sha and self.candidate_withheld else {}),
            "formal_verification": (
                _redact_withheld_formal(self.formal.to_dict()) if self.formal and self.candidate_withheld
                else self.formal.to_dict() if self.formal else None),
            **({"formal_normalization": self.formal_normalization}
               if self.formal_normalization else {}),
            **({"retained_derivative_binding": self.retained_derivative_binding}
               if self.retained_derivative_binding else {}),
            **({"path_legality": self.path_legality} if self.path_legality else {}),
            "proof_scope": (self.proof_scope.to_dict()
                            if self.proof_scope is not None else None),
            "proof_route": self.route,
            **({"route_plan": self.route_plan} if self.route_plan else {}),
            **({"proof_task": self.proof_task.to_dict()} if self.proof_task else {}),
            **({"proof_proposal": self.proof_proposal} if self.proof_proposal else {}),
            "formal_unsupported_reason": self.route_unsupported_reason,
            **({"formal_unsupported_code": self.route_unsupported_code}
               if self.route_unsupported_code else {}),
            "formal_not_completed_reason": self.formal_not_completed_reason,
            "formal_not_completed_detail": self.formal_not_completed_detail,
            "target_obstruction": self.target_obstruction,
            # Present on every result `run` produces (the open
            # conditions even when the list is empty: recorded, not omitted).
            **({"adjudication": self.adjudication,
                "open_conditions": list(self.open_conditions)}
               if self.adjudication else {}),
            # OUTPUT_GATE / output gate: whether the candidate is released as the
            # EIF; when withheld, `candidate_withheld` says why (no payload).
            # Serialised only when FALSE, so an established result's record does
            # not carry it.
            **({} if self.eif_established else {"eif_established": False}),
            **({"output_gate": self.output_gate} if self.output_gate else {}),
            # Present only when the target-derivative proof was requested (on
            # by default in the CLI; `--no-prove-target-derivative` turns it
            # off); otherwise omitted.
            **({"target_derivative_request": self.target_derivative_request}
               if self.target_derivative_request else {}),
            "warnings": self.warnings,
            "error": self.error,
        }


#: Dependency-contract entries that carry a derivation-stage EXPRESSION or replay
#: rather than an identity: on a withheld run each would re-publish the candidate
#: (a root stage's implicit derivative, a compositional representer's replay).
_CONTRACT_EXPRESSION_KEYS = frozenset({"raw_replay", "replay_json", "baseline_mean_srepr"})
_CONTRACT_WITHHELD_SECTIONS = frozenset({"compiled_derivative_stages", "tangent_projection",
                                         "fixed_point_bindings"})


def _redact_withheld_contract(contract: Dict[str, Any]) -> Dict[str, Any]:
    """The dependency contract of a WITHHELD candidate, without its expressions.

    Output gate: every identity (each ``*_sha256``, ``contract_sha256``), the
    sources, bindings, conditions and assumptions stay; a value that has its own
    ``<key>_sha256`` beside it, an executable replay, and the stage sections that
    render the derivative are replaced by ``"[withheld]"``. ``contract_sha256`` is
    the fingerprint of the UNREDACTED record (as ``contract_binding`` says).
    """
    def walk(value):
        if isinstance(value, dict):
            out = {}
            for key, item in value.items():
                if (key in _CONTRACT_EXPRESSION_KEYS
                        or (isinstance(item, str) and f"{key}_sha256" in value)):
                    out[key] = "[withheld]"
                else:
                    out[key] = walk(item)
            return out
        if isinstance(value, list):
            return [walk(item) for item in value]
        return value

    redacted = {key: ("[withheld]" if key in _CONTRACT_WITHHELD_SECTIONS else walk(value))
                for key, value in (contract or {}).items()}
    if contract:
        redacted["redacted_for_withheld_candidate"] = True
    return redacted


def _redact_withheld_formal(record: Dict[str, Any]) -> Dict[str, Any]:
    """The formal record of a WITHHELD candidate: status and identities only.

    The generated certificate renders the candidate (``noncomputable def
    candidate ...``), so neither its path, the compiler's output tail (which can
    echo candidate terms) nor the declared statement is published;
    ``certificate_sha256`` and every status/binding flag stay. The file itself was
    generated in a private directory and is deleted for a withheld run
    (:func:`_discard_or_publish_certificate`).
    """
    out = dict(record)
    # the declared statement can render the candidate's denominators (the
    # positivity binders of some routes), like the redacted open conditions.
    for key in ("artifact_path", "stderr_tail", "expected_type"):
        if out.get(key):
            out[key] = "[withheld]"
    return out


def _source_domain_requirements(spec: ProblemSpec) -> list[dict[str, Any]]:
    if spec.estimand.kind != "expression":
        return []
    from .target import solve_requirements

    return [requirement.to_dict() for requirement in
            solve_requirements(spec.estimand.params["program"])]


def replay_raw_report(report: dict) -> tuple[ProblemSpec, IRNode]:
    """Recover a raw scalar-root spec and candidate from a saved JSON report.

    This checks the report's internal provenance and typed measure declarations.
    Hashes detect accidental alteration; they do not authenticate who produced
    a report or prove its candidate mathematically. Callers compute every root
    again under each new law with ``psi_evaluator`` / ``law_scalars``.
    """
    if not isinstance(report, dict):
        raise ValueError("raw replay requires a report object")
    source = report.get("source_spec")
    source_sha = report.get("source_spec_sha256")
    candidate = report.get("candidate")
    contract = report.get("dependency_contract")
    binding = report.get("contract_binding")
    if (not isinstance(source, dict) or not isinstance(candidate, dict)
            or not isinstance(contract, dict) or not isinstance(binding, dict)):
        raise ValueError("raw replay report lacks typed source, candidate or binding")
    if (not isinstance(source_sha, str)
            or _source_spec_sha256(source) != source_sha
            or binding.get("source_spec_sha256") != source_sha):
        raise ValueError("raw replay source specification hash mismatch")
    if candidate.get("representation") != "raw" or not isinstance(
            candidate.get("raw_replay"), str):
        raise ValueError("raw replay report lacks a raw candidate")

    # Parse only the closed typed input grammar. The report's prose fields are
    # never parsed as expressions, and neither a registry nor eval is used.
    spec = ProblemSpec.from_dict(source)
    spec.validate()
    from .result import STRUCTURAL_STAGE_ENCODING

    if ("stage_fingerprint_encoding" in contract
            and contract["stage_fingerprint_encoding"] != STRUCTURAL_STAGE_ENCODING):
        raise ValueError("raw replay stage fingerprint encoding is unsupported")
    domains = _source_domain_requirements(spec)
    for recorded in (report.get("source_domain_requirements", []),
                     contract.get("source_domain_requirements", [])):
        if json.dumps(recorded, sort_keys=True, allow_nan=False) != json.dumps(
                domains, sort_keys=True, allow_nan=False):
            raise ValueError("raw replay source domain requirements mismatch")
    if spec.estimand.kind != "expression" or spec.model.kind != "nonparametric":
        raise ValueError("raw replay requires an expression/nonparametric specification")
    from .bundle import spec_record

    if spec_record(spec) != source:
        raise ValueError("raw replay source is not a canonical typed specification")
    program = spec.estimand.params["program"]
    target_json = json.dumps(program.to_dict(), sort_keys=True,
                             separators=(",", ":"), ensure_ascii=False)
    target_sha = hashlib.sha256(target_json.encode("utf-8")).hexdigest()
    target = contract.get("target")
    if (not isinstance(target, dict) or target.get("kind") != "TargetProgram"
            or target.get("sha256") != target_sha):
        raise ValueError("raw replay target program disagrees with the dependency contract")

    roots = {}
    definitions = dict(program.definitions)
    visited_definitions = set()
    # Lowering executes only the body and definitions reached through `ref`.
    # Unused declarations remain in the complete source hash, but have no
    # implicit equation, scalar value or root stage in this candidate.
    stack = [program.body]
    while stack:
        target_node = stack.pop()
        if target_node.op == "ref":
            if target_node.name not in visited_definitions:
                visited_definitions.add(target_node.name)
                stack.append(definitions[target_node.name])
            continue
        if target_node.op == "root":
            roots[target_node.name] = [str(value) for value in target_node.bracket]
        stack.extend(target_node.args)
    stages = contract.get("root_stages")
    if roots:
        if (not isinstance(stages, list)
                or any(not isinstance(stage, dict) for stage in stages)
                or {stage.get("name"): stage.get("bracket") for stage in stages} != roots
                or len(stages) != len(roots)):
            raise ValueError("raw replay root selections disagree with the source")
    elif stages not in (None, []):
        raise ValueError("raw replay root stages have no source declaration")

    semantics = contract.get("raw_semantics")
    if not isinstance(semantics, dict):
        raise ValueError("raw replay lacks captured coordinate semantics")
    order = list(spec.model.observation)
    measures = {name: ("counting" if name in spec.model.discrete_coordinates
                       else "Lebesgue") for name in order}
    coordinates = semantics.get("coordinates")

    def coordinate_matches(entry: object) -> bool:
        if not isinstance(entry, dict):
            return False
        name = entry.get("coordinate")
        return (isinstance(name, str) and name in measures
                and entry.get("reference_measure") == measures[name])

    if (semantics.get("held_observations") != order
            or not isinstance(coordinates, list)
            or {entry.get("coordinate") for entry in coordinates
                if isinstance(entry, dict)} != set(order)
            or any(not coordinate_matches(entry) for entry in coordinates)):
        raise ValueError("raw replay coordinate order or measure disagrees with the source")
    density_table = semantics.get("density_bindings")
    joints = ([record for record in density_table.values()
               if isinstance(record, dict) and record.get("role") == "joint_density"]
              if isinstance(density_table, dict) else [])
    if (len(joints) != 1 or joints[0].get("coordinates") != order
            or joints[0].get("modality") != [
                "discrete" if name in spec.model.discrete_coordinates else "continuous"
                for name in order]):
        raise ValueError("raw replay joint density disagrees with the source model")

    recorded_contract_sha = contract.get("contract_sha256")
    contract_body = {key: value for key, value in contract.items()
                     if key != "contract_sha256"}
    actual_contract_sha = hashlib.sha256(json.dumps(
        contract_body, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    if (recorded_contract_sha != actual_contract_sha
            or binding.get("contract_sha256") != recorded_contract_sha):
        raise ValueError("raw replay dependency contract hash mismatch")

    node = raw_from_json(candidate["raw_replay"])
    node_sha = candidate_hash(node)
    trace = contract.get("trace")
    returned_sha = trace[-1].get("sha256") if isinstance(trace, list) and trace else None
    derived_sha = binding.get("derived_candidate_ir_sha256")
    if (candidate.get("sha256") != node_sha
            or candidate.get("canonical_ir") != serialize(node)
            or binding.get("candidate_ir_sha256") != node_sha
            or binding.get("returned_expression_sha256") != returned_sha
            or not isinstance(derived_sha, str)
            or binding.get("candidate_is_derived") is not (derived_sha == node_sha)
            or binding.get("projected") is not bool(report.get("projected_from_canonical_ir"))):
        raise ValueError("raw replay candidate or contract binding mismatch")
    return spec, node


# ---------------------------------------------------------------------------
# Spec → AutoEIF DSL → candidate
# ---------------------------------------------------------------------------
def _compact_raw_limitation(expression: sp.Expr, density_bindings) -> str:
    """Recognized compact information gaps, not a test of candidate correctness.

    Holding a coordinate is not conditioning. Likewise, compact Density has
    Lebesgue semantics and cannot retain a counting marginal's binding. The
    raw representation can retain these distinctions. Unknown heads,
    missing/conflicting bindings and other unsupported constructs are NOT
    authorized here; actual source lowering and raw IR conversion still gate
    any replacement. Never infer a reference measure from numerical fixtures.
    """
    from .density_binding import RV_MARGINAL, DensityBinding
    from .ir import _cond_coord, _pinned_by
    from .symbols import (
        JOINT_DENSITY,
        MARGINAL_DENSITY,
        Expectation,
        Held,
        all_rvs,
        get_star,
        is_continuous,
        same_head,
    )

    if any(isinstance(condition, Held)
           for atom in expression.atoms(Expectation) for condition in atom.args[1:]):
        return "compact expectations cannot retain held-coordinate marginal redraw scopes"
    registered = all_rvs()
    def needs_observation_scope(node, *, bound=False, pinned=None):
        if isinstance(node, Expectation):
            for condition in node.args[1:]:
                try:
                    _cond_coord(condition, node, bound=bound, pinned=pinned)
                except UnsupportedConstruct as exc:
                    if "ENCLOSING observation" in exc.reason:
                        return True
            return needs_observation_scope(
                node.args[0], bound=True,
                pinned=_pinned_by(node.args[1:], pinned if bound else None))
        if isinstance(node, sp.Integral):
            # Modified-measure scopes have separate admission rules. Do not
            # infer their redrawn coordinates in this compact-only detector.
            return False
        return any(needs_observation_scope(child, bound=bound, pinned=pinned)
                   for child in node.args)

    if needs_observation_scope(expression):
        # Reuse the actual compact scope guard, including inherited pins.
        # This is only a representation choice: re-lower the original source
        # with full lexical context, never reinterpret its detached condition.
        return "nested compact conditioning requires explicit observation scopes"
    coordinates = {coordinate.name: coordinate for coordinate in registered}
    for call in expression.atoms(sp.Function):
        binding = density_bindings.get(call.func.__name__)
        if (not isinstance(binding, DensityBinding)
                or binding.name != call.func.__name__
                or binding.role != RV_MARGINAL or binding.base != JOINT_DENSITY.__name__
                or binding.perturbed is not True
                or binding.modality != ("discrete",)
                or len(binding.coordinates) != 1 or len(call.args) != 1):
            continue
        coordinate = coordinates.get(binding.coordinates[0])
        if coordinate is None or is_continuous(coordinate):
            continue
        if not same_head(call.func, MARGINAL_DENSITY.get(coordinate)):
            continue
        integrated = tuple(rv for rv in registered if rv != coordinate)
        # Reuse the source-definition contract used by conditional-density
        # pullout. Compare inert definition evidence; never execute its text.
        definition = (sp.Integral(JOINT_DENSITY(*registered),
                                  *((rv, -sp.oo, sp.oo) for rv in integrated))
                      if integrated else JOINT_DENSITY(*registered))
        if (binding.integrated_out != tuple(rv.name for rv in integrated)
                or binding.definition_srepr != sp.srepr(definition)
                or binding.definition_str != str(definition)):
            continue
        if call.args[0] in (coordinate, get_star(coordinate)):
            return "compact Density cannot retain the recorded counting reference measure"
    return ""


def _registered_atom_names(res: Any, spec: ProblemSpec) -> Tuple[str, ...]:
    """Every named atom the derivation itself registered, for the retained-derivative
    bridge's name identification: its nuisances, its density bindings and the
    declared externally fixed objects (a reference density such as p_0)."""
    from . import provenance

    names = {n.name for n in (getattr(res, "nuisances", None) or ()) if getattr(n, "name", None)}
    names |= {str(k) for k in (getattr(res, "density_bindings", None) or {})}
    lowered = getattr(res, "lowered", None)
    if lowered is not None and hasattr(lowered, "has"):
        # Only the fixed objects this derivation's target actually contains,
        # never every object declared fixed elsewhere in the process.
        names |= {meta.name for head, meta in provenance.fixed_atoms().items() if lowered.has(head)}
    return tuple(sorted(names))


def _build_and_derive(spec: ProblemSpec, *, refold: bool = True,
                      partial_candidate: bool = False, derivation_path: str = "point_mass",
                      automatic_model=None):
    """Derive and retain the compiler output before public candidate changes.

    Capture ordinary explicit derivatives at this creation boundary, not later
    from the candidate accepted by ``run``. If that record is subsequently
    absent, downstream formal routes must refuse rather than recreate it.
    Internally projected and score-only results need their own separate record.
    """
    if derivation_path == "point_mass":
        raw, nuisances, params, result = _build_and_derive_impl(
            spec, refold=refold, partial_candidate=partial_candidate)
    else:
        raw, nuisances, params, result = _build_and_derive_impl(
            spec, refold=refold, partial_candidate=partial_candidate,
            derivation_path=derivation_path, automatic_model=automatic_model)
    if refold:
        from ._pipeline.refolder import restore_declared_nuisance_heads
        from .provenance import fixed_atoms

        local_nuisances = tuple(getattr(result, "nuisances", ()) or ())
        lowered = getattr(result, "lowered", None)
        protected = set(getattr(result, "density_bindings", {}) or {})
        if lowered is not None and hasattr(lowered, "has"):
            protected.update(meta.name for head, meta in fixed_atoms().items() if lowered.has(head))
            protected.update(call.func.__name__ for call in lowered.atoms(sp.Function))
        raw = restore_declared_nuisance_heads(raw, local_nuisances, nuisances,
                                              protected_names=protected)
        result.raw = restore_declared_nuisance_heads(result.raw, local_nuisances, nuisances,
                                                     protected_names=protected)
        if result.compiled_derivative is not None:
            result.compiled_derivative = restore_declared_nuisance_heads(
                result.compiled_derivative, local_nuisances, nuisances,
                protected_names=protected)

    from .dsl import ImplicitEstimand

    # An implicit estimand's result carries no separate Gateaux derivative: the
    # IFT output (-EIF_U / A, the compiler's implicit differentiation)
    # IS its compiled representer, so it is frozen under the same rule.
    implicit = isinstance(getattr(result, "estimand", None), ImplicitEstimand)
    if (result.compiled_derivative is None
            and (result.derivative is not None or implicit)
            and result.tangent_projection is None):
        result.compiled_derivative = raw
    return raw, nuisances, params, result


def _build_and_derive_impl(spec: ProblemSpec, *, refold: bool = True,
                           partial_candidate: bool = False,
                           derivation_path: str = "point_mass", automatic_model=None):
    """Construct the AutoEIF DSL problem from the typed spec and derive.

    Returns ``(raw_sympy, nuisance_names, param_names, result)``.
    """
    reset_registry()
    kind = spec.estimand.kind
    p = spec.estimand.params
    if (not refold or partial_candidate) and kind != "expression":
        raise NotImplementedError(
            "raw no-refold execution requires an expression TargetProgram; "
            "named (non-expression) adapters are not silently rewritten")

    if kind == "expression":
        from .density_binding import raw_binding_scope
        from .target import TargetError
        from .target_lower import lower_target_with_roots

        # Start after reset_registry, before lowering creates alpha aliases.
        # The nested derive call shares this creation-time semantic collector.
        with (nullcontext() if derivation_path == "point_mass" and refold
              and not partial_candidate else raw_binding_scope()):
            lowered = lower_target_with_roots(
                p["program"], spec.model.observation,
                discrete_coordinates=spec.model.discrete_coordinates)
            if any(root.name == spec.estimand.parameter_name for root in lowered.roots):
                raise TargetError("a root parameter cannot shadow the outer target parameter name")
            if derivation_path == "auto":
                from .density_binding import raw_context
                from .path_semantics import AutomaticPathUnsupported, assess

                if lowered.roots:
                    raise NotImplementedError(
                        "automatic path for typed root compositions is unsupported; "
                        "the explicit point-mass root adapter remains available")
                source_context = raw_context()
                assessment = assess(Estimand(lowered.expression), model=automatic_model,
                                    source_context=source_context)
                if assessment.selected_path is None:
                    raise AutomaticPathUnsupported(assessment)
                if assessment.selected_path not in ("point_mass", "compositional_dominated"):
                    raise NotImplementedError(
                        f"automatic expression path {assessment.selected_path!r} is unsupported "
                        "by the typed pipeline")
                if assessment.selected_path == "compositional_dominated":
                    # The helper owns source differentiation and centering. Its
                    # representer is captured before any candidate override.
                    from . import provenance
                    from ._pipeline.engine import OPEN_CONDITION, DerivationCondition
                    from .compositional_path import derive_compositional_dominated
                    from .nonregular_target import NonregularTargetError
                    from .nonregular_target import assess as assess_nonregular
                    from .result import EIFResult

                    estimand = Estimand(lowered.expression)
                    obstruction = assess_nonregular(estimand, model=automatic_model)
                    if obstruction is not None and obstruction.established:
                        raise NonregularTargetError(obstruction)
                    calculation = derive_compositional_dominated(
                        lowered.expression, context=source_context)
                    applicability = tuple(DerivationCondition(
                        origin="automatic_path_semantics", kind=OPEN_CONDITION,
                        statement=statement, target="source-to-model derivative transfer")
                        for statement in assessment.obligations)
                    conditions = calculation.conditions + applicability
                    result = EIFResult(
                        raw=calculation.centered_candidate, estimand=estimand,
                        nuisances=[], assumptions=tuple(c.tagged() for c in conditions),
                        density_bindings={binding.name: binding
                                          for _, binding in source_context.densities},
                        provenance=provenance.analyse(lowered.expression),
                        conditions=conditions, lowered=lowered.expression,
                        # Freeze from the source score action, not the final
                        # candidate (which may later be overridden/projected).
                        compiled_derivative=calculation.centered_representer,
                        compiled_derivative_stages=calculation.derivative_stages(),
                        raw_context=source_context, path_assessment=assessment,
                        target_program=p["program"],
                        nonregularity_statement=obstruction,
                    )
                    return result.raw, set(), set(), result
            if lowered.roots:
                if partial_candidate:
                    raise NotImplementedError(
                        "partial raw encoding of root compositions is not supported; "
                        "the no-refold root path is available")
                from .target_implicit import derive_target_roots

                res = derive_target_roots(p["program"], lowered, refold_result=refold)
            else:
                def derive_expression(**options):
                    if derivation_path == "auto":
                        # Applicability was assessed against the captured
                        # TargetProgram context above; retain the ordinary
                        # nonregular-target screen without a second, detached
                        # path assessment.
                        return _derive_base(Estimand(lowered.expression),
                                            path=assessment.selected_path,
                                            model=automatic_model, **options)
                    return _derive(Estimand(lowered.expression), **options)

                if partial_candidate:
                    res = derive_expression(capture_raw_context=True)
                else:
                    res = (derive_expression() if refold else
                           derive_expression(refold=False))
            if derivation_path == "auto":
                # The input assessment used the exact captured TargetProgram
                # context. The ordinary point-mass route must not re-assess a
                # detached SymPy expression with an empty raw context.
                from ._pipeline.engine import OPEN_CONDITION, DerivationCondition

                res.path_assessment = assessment
                additional = tuple(DerivationCondition(
                    origin="automatic_path_semantics", kind=OPEN_CONDITION,
                    statement=statement, target="source-to-model derivative transfer")
                    for statement in assessment.obligations)
                res.conditions = tuple(res.conditions) + additional
                res.assumptions = tuple(res.assumptions) + tuple(c.tagged() for c in additional)
        # Preserve the complete unsimplified source declaration for every
        # expression, not only roots. Lowering can erase fixed-law weights and
        # reusable definitions even when it computes the derivative.
        res.target_program = p["program"]
        if refold and not partial_candidate and not lowered.roots:
            from ._pipeline.engine import OPEN_CONDITION, DerivationCondition
            from .identities.expectation_recognition import normalise_conditional_density_ratios

            # Only creation-time current-P marginals at their conditioning
            # coordinates can leave the conditional integral. The helper also
            # checks the complete source's laws: P-a.e. equality cannot simply
            # be transported through an outer fixed-Q integral. This optional
            # compact-form step is never part of raw/no-refold execution.
            res.raw, pullouts = normalise_conditional_density_ratios(
                res.raw, bindings=res.density_bindings, source_program=p["program"])
            extra_conditions = []
            for pullout in pullouts:
                subjects = (
                    (pullout.density_call,
                     "The current-P conditioning marginal is finite and strictly "
                     "positive P-marginal-almost everywhere; no global lower "
                     "bound or fixed-law domination is inferred."),
                    (pullout.original_body,
                     "The original conditional integrand is well-defined and "
                     "integrable under P; marginal positivity alone does not "
                     "discharge this condition."),
                    (pullout.rewritten_body,
                     "The rewritten conditional integrand is well-defined and "
                     "integrable under P."),
                )
                for subject, statement in subjects:
                    extra_conditions.append(DerivationCondition(
                        origin="conditional_density_pullout", kind=OPEN_CONDITION,
                        statement=statement, target_expression=sp.Tuple(
                            subject, *pullout.given)))
            additional = tuple(dict.fromkeys(extra_conditions))
            res.conditions = tuple(res.conditions) + additional
            res.assumptions = tuple(res.assumptions) + tuple(
                f"{c.tagged()} Subject: {c.target_display}." for c in additional)
        # The compiler's post-refold representer, before the candidate
        # can be overridden or projected. SymPy expressions (and the canonical
        # IR below) are immutable. This is not a second differentiation or a
        # Lean proof of Ψ → DΨ; it fixes the input to the downstream certificate.
        res.compiled_derivative = res.raw
        return res.raw, set(), {root.name for root in lowered.roots}, res

    if kind == "constant":
        for name in spec.model.observation:
            RV(name, continuous=True)
        value = p["value"]
        body = sp.Rational(value.numerator, value.denominator)
        res = _derive(Estimand(E(body)))
        return res.raw, set(), set(), res

    if kind == "mean":
        rvs = {name: RV(name, continuous=True) for name in spec.model.observation}
        target = rvs[p["of"]].symbol()
        res = _derive(Estimand(E(target)))
        return res.raw, set(), set(), res

    if kind == "moment":
        rvs = {name: RV(name, continuous=True) for name in spec.model.observation}
        target = rvs[p["of"]].symbol()
        res = _derive(Estimand(E(target ** p["power"])))
        return res.raw, set(), set(), res

    if kind == "covariance":
        from ._pipeline.compiler import lower as _lower_expr

        rvs = {name: RV(name, continuous=True) for name in spec.model.observation}
        a, b = rvs[p["of"]].symbol(), rvs[p["other"]].symbol()
        body = (a - _lower_expr(E(a))) * (b - _lower_expr(E(b)))
        res = _derive(Estimand(E(body)))
        return res.raw, set(), set(), res

    if kind == "ratio_of_means":
        from ._pipeline.compiler import lower as _lower_expr

        rvs = {name: RV(name, continuous=True) for name in spec.model.observation}
        num = rvs[p["numerator"]].symbol()
        den = rvs[p["denominator"]].symbol()
        res = _derive(Estimand(_lower_expr(E(num)) / _lower_expr(E(den))))
        return res.raw, set(), set(), res

    if kind == "variance":
        # Var_P(Y) = E_P[(Y − E_P[Y])²]. The inner E_P[Y] is lowered first so the
        # outer expectation sees a functional of P — this is what makes
        # the estimand nonlinear in P rather than a plain mean of a fixed g(Y).
        from ._pipeline.compiler import lower as _lower_expr

        rvs = {name: RV(name, continuous=True) for name in spec.model.observation}
        target = rvs[p["of"]].symbol()
        mean_of_target = _lower_expr(E(target))
        res = _derive(Estimand(E((target - mean_of_target) ** 2)))
        return res.raw, set(), set(), res

    if kind == "mar_mean":
        out_name, ind_name, cov_name = p["outcome"], p["indicator"], p["covariate"]
        rvs = {}
        for name in spec.model.observation:
            rvs[name] = RV(name, continuous=(name != ind_name))
        Y, R, Z = rvs[out_name], rvs[ind_name], rvs[cov_name]
        Rs, Zs = R.symbol(), Z.symbol()
        res = _derive(
            Estimand(E(E(Y | (sp.Eq(Rs, 1), Zs)), over=(Z,))),
            nuisances=[
                Nuisance("mu1", E(Y | (sp.Eq(Rs, 1), Zs))),
                Nuisance("pi", Prob(sp.Eq(Rs, 1), given=(Zs,))),
                Nuisance("fZ", ("marginal", (Z,))),
            ],
        )
        psi = sp.Symbol("psi_plug", real=True)
        raw = res.raw.xreplace({it: psi for it in res.raw.atoms(sp.Integral)})
        return raw, {"mu1", "pi", "fZ"}, {"psi_plug"}, res

    if kind == "fixed_reference_selected_mean":
        # Ψ(P) = ∫ E_P[Y | R = 1, X] p_0(X) dμ(X), with p_0 the density of a
        # FIXED, KNOWN reference population G_0 and μ the declared reference
        # measure. The closest relative in this dispatch is `mar_mean`; the one
        # difference is the whole parameter. `mar_mean` averages the selected
        # outcome regression over the CURRENT covariate law, this one over a
        # law that does not move with P, and the two have different influence
        # functions. Substituting one for the other gives a different estimand.
        #
        # The DSL has no "integrate against a second, externally supplied
        # distribution" operator, so the estimand is stated as the equivalent
        # expectation under P itself,
        #
        #     Ψ(P) = E_P[ (p_0(X) / p(X)) · y_P(X) ],
        #
        # an identity (not an approximation) under the standing assumption that
        # G_0 is dominated by the X-marginal of P. Two details keep that
        # faithful, and both are load-bearing:
        #
        #   * `p_0` is declared with `Fixed`, so its independence of P is
        #     explicit under the formal provenance contract. An unregistered
        #     SymPy head would leave that dependence undeclared.
        #   * the denominator is `Density(X)`, AutoEIF's *perturbed* marginal
        #     atom, so the weight's dependence on P is declared rather than
        #     concealed. Passing `p_0/p` as one opaque known function would
        #     derive a different, easier parameter and hide the term that
        #     individuates this one.
        #
        # The target is built with explicit fixed-object provenance. The
        # canonical candidate's hash is bound by the bundled certificates.
        from .density_binding import PARTIAL_MARGINAL
        from .dsl import Density, Fixed

        out_name, ind_name, cov_name = p["outcome"], p["indicator"], p["covariate"]
        ref_name = p["reference_density"]
        sel_name = p["selected_density"]
        reg_name = p["regression"]
        # The ONLY difference between a continuous covariate (Lebesgue) and a
        # discrete covariate (counting) at this layer. It reaches the
        # derivation through the RV registration, which is where modality is
        # read from when the density bindings are recorded.
        cov_continuous = p["reference_measure"] == "lebesgue"
        rvs = {}
        for name in spec.model.observation:
            if name == ind_name:
                continuous = False
            elif name == cov_name:
                continuous = cov_continuous
            else:
                continuous = True
            rvs[name] = RV(name, continuous=continuous)
        Y, R, X = rvs[out_name], rvs[ind_name], rvs[cov_name]
        Rs, Xs = R.symbol(), X.symbol()

        y = Nuisance(reg_name, E(Y | (sp.Eq(Rs, 1), Xs)))
        p_0 = Fixed(ref_name, description="fixed reference-population density")
        weight = p_0(Xs) / Density(X).at(Xs)
        res = _derive(Estimand(E(weight * y(Xs), over=[X])))

        # The derivation synthesises a joint-density head for (covariate,
        # indicator) and records WHAT IT DENOTES in the run's density-binding
        # table. `ir.from_sympy` refuses an unrecorded density head, and
        # `ir.py` is explicit that naming one in `nuisance_names` would clear
        # that refusal while establishing nothing. So the binding is CHECKED
        # here, against the spec, before the name is admitted: the head the
        # spec calls `selected_density` must really be the (cov, ind) joint
        # marginal of the joint density, with the outcome integrated out, in
        # that coordinate order, moving with P, and carrying the modality the
        # declared reference measure implies. A mismatch is refused rather than
        # renamed.
        binding = (res.density_bindings or {}).get(sel_name)
        if binding is None:
            raise ValueError(
                f"the derivation recorded no density binding for "
                f"{sel_name!r}; the heads it did record are "
                f"{sorted(res.density_bindings or {})}. Without a recorded "
                f"binding what the head denotes is not established and it must "
                f"not be admitted as an atom")
        integrated = tuple(n for n in spec.model.observation
                           if n not in (cov_name, ind_name))
        expected = {
            "coordinates": (cov_name, ind_name),
            "integrated_out": integrated,
            "role": PARTIAL_MARGINAL,
            "base": "f",
            "perturbed": True,
            "modality": (("continuous" if cov_continuous else "discrete"),
                         "discrete"),
        }
        actual = {
            "coordinates": tuple(binding.coordinates),
            "integrated_out": tuple(binding.integrated_out),
            "role": binding.role,
            "base": binding.base,
            "perturbed": bool(binding.perturbed),
            "modality": tuple(binding.modality),
        }
        if actual != expected:
            raise ValueError(
                f"the density head {sel_name!r} the derivation generated does "
                f"not denote what this estimand declares: expected {expected}, "
                f"recorded {actual}")

        return res.raw, {reg_name, ref_name}, set(), res

    if kind == "iterated_mean":
        # E[E[Y | Z]] is specified by the user as an iterated expectation, so it
        # is derived as one. Under a nonparametric model the tower property
        # collapses it to E[Y] and the EIF is Y − Ψ; that collapse is something
        # the pipeline should *discover*, not something the input layer assumes.
        rvs = {name: RV(name, continuous=True) for name in spec.model.observation}
        target = rvs[p["of"]]
        given = tuple(rvs[c] for c in p["given"])
        inner = E(target | tuple(g.symbol() for g in given))
        res = _derive(Estimand(E(inner, over=given)))
        return res.raw, set(), set(), res

    if kind == "expected_conditional_variance":
        # Ψ(P) = E_P[(Y − E_P[Y | Z])²]. Same shape as `variance`, except the
        # centring is the CONDITIONAL mean, so the inner object is a function of
        # the observation as well as of P. Lowering it first is what makes the
        # Gateaux engine see a functional of P on both sides rather than
        # an opaque atom — freezing `m` at the baseline is one of the errors the
        # numerical layer is there to catch, so it must not be introduced here.
        #
        # This is the expected-conditional-covariance case at
        # X = Y. The engine recognises `E[X − E[X|Z] | Z] = 0` and evaluates the
        # nuisance-derivative branches to zero, leaving `(Y − m(Z))² − Ψ`.
        from ._pipeline.compiler import lower as _lower_expr

        rvs = {name: RV(name, continuous=True) for name in spec.model.observation}
        target = rvs[p["of"]].symbol()
        given = tuple(rvs[c].symbol() for c in p["given"])
        cond_mean = _lower_expr(E(rvs[p["of"]] | given))
        res = _derive(Estimand(E((target - cond_mean) ** 2)))
        return res.raw, set(), set(), res

    if kind in ("potential_outcome_mean", "ate"):
        # Psi_a = E_Z[E[Y | X = a, Z]]. This is the same object `mar_mean`
        # derives at a = 1, for a general level a; the ATE is the contrast of
        # two arms.
        #
        # Each arm is lowered before the subtraction so the Gateaux engine sees
        # a functional of P on both sides rather than an opaque atom --
        # the same reason `ratio_of_means` lowers its numerator and denominator.
        from ._pipeline.compiler import lower as _lower_expr

        out_name = p["outcome"]
        trt_name = p["treatment"]
        cov_name = p["covariate"]
        levels = (p["levels"] if kind == "ate" else (p["level"],))

        rvs = {}
        for name in spec.model.observation:
            rvs[name] = RV(name, continuous=(name != trt_name))
        Y, X, Z = rvs[out_name], rvs[trt_name], rvs[cov_name]
        Xs, Zs = X.symbol(), Z.symbol()

        nuisances = [Nuisance("fZ", ("marginal", (Z,)))]
        nuis_names = {"fZ"}
        total = None
        for sign, a in zip((1, -1), levels):
            lvl = sp.Rational(a.numerator, a.denominator)
            mu_name, pi_name = f"m{_tag(a)}", f"pi{_tag(a)}"
            nuisances.append(Nuisance(mu_name, E(Y | (sp.Eq(Xs, lvl), Zs))))
            nuisances.append(Nuisance(pi_name, Prob(sp.Eq(Xs, lvl), given=(Zs,))))
            nuis_names.update({mu_name, pi_name})
            arm = _lower_expr(E(E(Y | (sp.Eq(Xs, lvl), Zs)), over=(Z,)))
            total = arm if total is None else total + sign * arm

        res = _derive(Estimand(total), nuisances=nuisances)

        # Each point-mass-free Integral is the plug-in value of ONE arm:
        # ∫ f_Z(z)·m_a(z) dz = Ψ_a. The ATE has two of them, and collapsing
        # both onto a single scalar would be wrong -- they are different
        # numbers. Each is matched to its arm by the outcome-regression
        # nuisance it contains and becomes its own scalar parameter.
        raw = res.raw
        params: set = set()
        for a in levels:
            tag = _tag(a)
            psi_a = sp.Symbol(f"psi_{tag}", real=True)
            mu_name = f"m{tag}"
            for it in raw.atoms(sp.Integral):
                if any(sym.name.endswith("_star") for sym in it.free_symbols):
                    continue
                if any(type(f).__name__ == mu_name for f in it.atoms(sp.Function)):
                    raw = raw.xreplace({it: psi_a})
                    params.add(f"psi_{tag}")
        return raw, nuis_names, params, res

    if kind == "optimal_rule_value":
        # Psi = E_Z[max{m_a(Z), m_b(Z)}] stated through the typed
        # surface. The DSL target is exactly this: an outer expectation of a
        # Max of two arm-regression nuisance calls, so the derivation is the
        # one the exceptional-law statement is about. The arm propensities are
        # registered so the refolder can name f_{Z,X}(z, a)/f_Z(z).
        out_name, trt_name, cov_name = p["outcome"], p["treatment"], p["covariate"]
        rvs = {}
        for name in spec.model.observation:
            rvs[name] = RV(name, continuous=(name != trt_name))
        Y, X, Z = rvs[out_name], rvs[trt_name], rvs[cov_name]
        Xs, Zs = X.symbol(), Z.symbol()
        nuisances = [Nuisance("fZ", ("marginal", (Z,)))]
        nuis_names = {"fZ"}
        arms = []
        for a in p["levels"]:
            lvl = sp.Rational(a.numerator, a.denominator)
            mu = Nuisance(f"m{_tag(a)}", E(Y | (sp.Eq(Xs, lvl), Zs)))
            nuisances.append(mu)
            nuisances.append(Nuisance(f"pi{_tag(a)}", Prob(sp.Eq(Xs, lvl), given=(Zs,))))
            nuis_names.update({f"m{_tag(a)}", f"pi{_tag(a)}"})
            arms.append(mu)
        estimand = Estimand(E(sp.Max(arms[0](Zs), arms[1](Zs)), over=(Z,)))
        res = _derive(estimand, nuisances=nuisances)
        # The plug-in value Psi survives as the one point-mass-free integral or
        # recognised expectation of the selector; it becomes `psi_plug`.
        psi = sp.Symbol("psi_plug", real=True)
        plug = {node for node in sp.preorder_traversal(res.raw)
                if (isinstance(node, sp.Integral) or type(node).__name__ == "Expectation")
                and not any(sym.name.endswith("_star") for sym in node.free_symbols)}
        raw = res.raw.xreplace({node: psi for node in plug})
        # derive() assessed the target in the DSL's unrestricted model; the
        # typed surface may DECLARE the hypothesis that excludes the witness.
        from .exceptional_law import assess as _assess

        res.target_obstruction = _assess(
            estimand, declared_hypotheses=tuple(p["hypotheses"]))
        return raw, nuis_names, ({"psi_plug"} if plug else set()), res

    if kind == "incremental_propensity_mean":
        return _build_incremental_propensity(spec)
    if kind == "incremental_propensity_longitudinal":
        return _build_incremental_propensity_longitudinal(spec)

    if kind == "modified_treatment_policy_longitudinal":
        return _build_mtp_longitudinal(spec)

    if kind == "stochastic_mediation_tilt":
        return _build_stochastic_mediation(spec)

    if kind == "transported_mediation":
        return _build_transported_mediation(spec)

    if kind == "modified_treatment_policy_mean":
        # The single-time modified-treatment-policy target, from
        # autoeif.policy_targets (the builder the DSL lift compares against).
        from .policy_targets import single_time_mtp_target

        def _num(v):
            return sp.Rational(v.numerator, v.denominator)
        rvs = {}
        for name in spec.model.observation:
            rvs[name] = RV(name, continuous=(name == p["outcome"]))
        pol = {a: b for a, b in p["policy"]}
        target = single_time_mtp_target(
            rvs[p["outcome"]], rvs[p["treatment"]], rvs[p["covariate"]],
            [_num(a) for a in p["levels"]], [_num(lv) for lv in p["covariate_levels"]],
            lambda s: _num(pol[Fraction(int(s.p), int(s.q))]))
        res = _derive(Estimand(target))
        return res.raw, set(), set(), res

    if kind == "shifted_policy_mean":
        return _build_shifted_policy(spec)

    if kind == "stochastic_dose_response":
        return _build_stochastic_dose(spec)

    if kind == "trajectory_policy_value":
        return _build_policy_value(spec)

    if kind == "discounted_policy_value":
        return _build_discounted_value(spec)

    if kind == "cox_score_root":
        return _build_cox_score_root(spec)

    if kind == "cox_ph_score_operator":
        return _build_cox_ph_score_operator(spec)

    if kind == "cdf":
        # `Heaviside(x, 1)` rather than SymPy's default `Heaviside(x, 1/2)`.
        # Those are different functions -- they disagree at x = 0 -- and the
        # canonical IR refuses the half-value convention rather than quietly
        # equating them. Since the estimand is P(Y <= q), the closed threshold
        # is the one that is actually meant, so it is stated explicitly here.
        rvs = {name: RV(name, continuous=True) for name in spec.model.observation}
        target = rvs[p["of"]].symbol()
        at = sp.Rational(p["at"].numerator, p["at"].denominator)
        res = _derive(Estimand(E(sp.Heaviside(at - target, 1))))
        return res.raw, set(), set(), res

    if kind == "polynomial_moment":
        # Ψ = Σ_t c_t Π_j E[g_tj]. Each inner expectation is lowered first so the
        # outer expression is a functional of P and the Gâteaux engine
        # sees the product/chain structure rather than an opaque atom.
        from ._pipeline.compiler import lower as _lower_expr

        rvs = {name: RV(name, continuous=True) for name in spec.model.observation}
        total = sp.Integer(0)
        for coeff, moments in p["terms"]:
            term = sp.Rational(coeff.numerator, coeff.denominator)
            for mono in moments:
                g = sp.Integer(1)
                for coord, exponent in mono:
                    g = g * rvs[coord].symbol() ** exponent
                term = term * _lower_expr(E(g))
            total = total + term
        res = _derive(Estimand(total))
        return res.raw, set(), set(), res

    if kind == "ratio_of_polynomials":
        # Ψ = A(P)/B(P) with A, B polynomials in moments. Both sides are lowered
        # BEFORE the division, so the Gâteaux engine applies the quotient rule to
        # two functionals of P rather than to opaque atoms — the same
        # reason `ratio_of_means` and each ATE arm are lowered first.
        from ._pipeline.compiler import lower as _lower_expr

        rvs = {name: RV(name, continuous=True) for name in spec.model.observation}

        def _poly(terms):
            total = sp.Integer(0)
            for coeff, moments in terms:
                term = sp.Rational(coeff.numerator, coeff.denominator)
                for mono in moments:
                    g = sp.Integer(1)
                    for coord, exponent in mono:
                        g = g * rvs[coord].symbol() ** exponent
                    term = term * _lower_expr(E(g))
                total = total + term
            return total

        res = _derive(Estimand(_poly(p["numerator"]) / _poly(p["denominator"])))
        return res.raw, set(), set(), res

    if kind == "estimating_equation":
        # θ(P) solves E_P[U(O, θ)] = 0. The score is assembled from the typed
        # terms with the CLOSED threshold convention (`Heaviside(x, 1)`), the
        # same one `Step` models and the CDF path states explicitly, and the
        # derivation is the implicit-function path: the Gâteaux derivative of
        # the moment functional at fixed θ, divided by ∂_θ E_P[U]. Nothing
        # here knows which named estimand the score happens to be.
        from .dsl import ImplicitEstimand

        rvs = {name: RV(name, continuous=True) for name in spec.model.observation}
        theta = sp.Symbol(p["parameter"], real=True)
        score = _score_sympy(p["score"], rvs, theta)
        res = _derive(ImplicitEstimand(parameter=theta, equation=E(score)))
        return _name_marginal_densities(res.raw), set(), {p["parameter"]}, res

    raise NotImplementedError(f"no derivation wiring for estimand kind {kind!r}")


def _score_sympy(terms, rvs, theta: sp.Symbol) -> sp.Expr:
    """``U(O, θ)`` as SymPy, from the canonical score terms.

    Every threshold indicator is written with the closed convention
    ``Heaviside(·, 1) = 1{· ≥ 0}``: ``1{Y ≤ t}`` is ``Heaviside(t − Y, 1)``,
    ``1{Y < t}`` is ``1 − Heaviside(Y − t, 1)``, and so on. All four order
    relations are therefore exact, including on a law with an atom at the
    threshold, and each one converts to exactly one :class:`ir.Step`.
    """
    total = sp.S.Zero
    for coeff, power, mono, inds in terms:
        term = sp.Rational(coeff.numerator, coeff.denominator) * theta ** power
        for coord, e in mono:
            term = term * rvs[coord].symbol() ** e
        for coord, op, (a, b) in inds:
            y = rvs[coord].symbol()
            thr = (sp.Rational(a.numerator, a.denominator) * theta
                   + sp.Rational(b.numerator, b.denominator))
            if op == "<=":
                term = term * sp.Heaviside(thr - y, 1)
            elif op == ">=":
                term = term * sp.Heaviside(y - thr, 1)
            elif op == "<":
                term = term * (1 - sp.Heaviside(y - thr, 1))
            else:  # ">"
                term = term * (1 - sp.Heaviside(thr - y, 1))
        total = total + term
    return total


def _name_marginal_densities(raw: sp.Expr) -> sp.Expr:
    """On a one-coordinate model the joint density IS the marginal density.

    The recogniser names a partial marginal ``∫ f(θ, z) dz`` after the surviving
    coordinate (``f_Y(θ)``), but a joint density with a single argument never
    passes through an integral, so a one-coordinate model leaves ``f(θ)``
    behind. Rename it to the registered marginal so that both spellings reach
    the canonical IR as the same :class:`ir.Density` node. Only a call whose
    argument is free of every coordinate symbol is renamed — a bound
    ``f(Y)`` inside a leftover integral is an integrand, not a value.
    """
    from .symbols import JOINT_DENSITY, MARGINAL_DENSITY, all_rvs

    rvs = all_rvs()
    if len(rvs) != 1:
        return raw
    (rv,) = rvs
    marg = MARGINAL_DENSITY[rv]
    rv_syms = set(rvs)
    return raw.replace(
        lambda e: (isinstance(e, sp.Function) and e.func == JOINT_DENSITY
                   and len(e.args) == 1
                   and not (e.args[0].free_symbols & rv_syms)),
        lambda e: marg(e.args[0]),
    )


def run(
    spec: ProblemSpec,
    *,
    artifact_dir: Path | str = "artifacts",
    lean_config: LeanConfig = DEFAULT_CONFIG,
    skip_formal: bool = False,
    skip_continuous: bool = False,
    project_onto_tangent: bool = True,
    candidate_override=None,
    laws=None,
    refold: bool = True,
    statistical_naming: bool = True,
    partial_candidate: bool = False,
    derivation_path: str = "point_mass",
    prove_target_derivative: bool = False,
    structural_fingerprints: bool = False,
    prepare_proof_task: bool = False,
    proof_proposal: Optional[Dict[str, Any]] = None,
) -> PipelineResult:
    """Run the full pipeline for one specification.

    ``refold=False`` evaluates the sifted raw candidate with explicit semantic
    bindings, without cosmetic nuisance naming. The bounded route accepts
    expression programs; unsupported raw paths are not sent through a
    compact fallback. Numerical and formal statuses remain separate.

    ``partial_candidate=True`` retains refolding but expands recorded typed
    definitions into the same raw IR for evaluation. It accepts
    non-root expression programs, not unknown external heads. It requires
    ``refold=True`` and does not transfer compact-form formal certificates.

    ``statistical_naming`` controls optional, definition-backed display names
    for expression results. It never changes the checked candidate or a
    verification outcome and is always disabled when ``refold=False``.

    ``structural_fingerprints=True`` opts trace bookkeeping into the explicitly
    versioned, non-sorting SymPy structural encoding. Matrix children use it
    to avoid numerical/algebraic evaluation during fingerprint printing. It
    changes stage/contract digests, not the typed source or canonical IR hash;
    the default (False) uses the SymPy-ordered digests the certificates bind.

    ``derivation_path='auto'`` opts into bounded source/model path selection.
    The default is ``'point_mass'``. A selected
    compositional dominated source is always checked as raw IR with open
    analytic conditions; no compact formal certificate is transferred.

    For expression targets, a recognized compact held-scope or typed
    counting-density limitation selects the raw source route before
    verification. This bounded representation fallback keeps the same source,
    model and derivation path, records its reason and does not retry a failed
    numerical check or transfer compact certificates.

    ``candidate_override`` injects a candidate in place of the derived one. It
    is an untrusted proposal checked against the independently retained
    derivative. It also supports deliberate mutation tests. ``proof_proposal``
    may replace only a fixed generated theorem's proof body; all ordinary
    statement, candidate, derivative, prelude and axiom checks still apply.

    ``prove_target_derivative=True`` explicitly requests the stronger bounded
    expression route: the actual source derivative along local probability
    paths with bounded mean-zero scores, together with the candidate
    EIF-relative-to-compiled-derivative clause. It does not claim all QMD paths,
    change the core trust boundary, or fall back to a weaker formal route for
    unsupported inputs. The API default is ``False``; ``autoeif derive-report``
    requests it by default (``--no-prove-target-derivative`` turns it off).

    ``project_onto_tangent`` controls what happens when the derived influence
    function does not lie in a restricted model's tangent space. By default the
    closed-form projection replaces it, because that projection *is* the
    efficient influence function and returning the unprojected object would be
    answering a different question. Setting it to ``False`` keeps the derived
    candidate and reports the mismatch instead, which is what the tests that
    exercise the diagnosis use.

    Before anything is derived, :func:`autoeif.adjudication.adjudicate` decides
    what the declared model and target entitle this run to do, reading no
    candidate. ``NOT_IDENTIFIED`` (a replayed identification
    witness on a declared ``model.full_data``) and ``WITNESS_REPLAY_FAILED``
    (fail-closed) return at once with no candidate. Otherwise the record and
    every open condition -- quotient denominators, positivity, prose-only
    identification -- travel on the result as ``adjudication`` and
    ``open_conditions``; verdicts are otherwise unchanged.
    """
    spec.validate()
    if not skip_formal:
        from .formal.requirement import require_lean

        require_lean(lean_config)
    from .adjudication import (
        STOPPING_VERDICTS,
        adjudicate,
        candidate_route_limitation,
        expression_open_conditions,
        merge_open_conditions,
        open_condition_sink,
    )

    # Reads the declared model and the target only. Nothing below -- not a
    # candidate override, not a proof proposal -- runs when it stops the run.
    record = adjudicate(spec)
    stopped = record.verdict in STOPPING_VERDICTS
    limitation = "" if stopped else candidate_route_limitation(record, spec.model.full_data)
    if stopped or limitation:
        if record.verdict == Verdict.WITNESS_REPLAY_FAILED:
            error = record.structural_reason
        else:
            error = limitation
        return _refused(PipelineResult(
            spec=spec, verdict=record.verdict if stopped else Verdict.DERIVATION_FAILED,
            assumptions=(tuple(spec.model.assumptions)
                         + tuple(a.describe() for a in spec.model.structured_assumptions)
                         + tuple(spec.estimand.assumptions())),
            adjudication=record.to_dict(), open_conditions=list(record.open_conditions),
            error=error), "" if stopped else "FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED")
    staged_before = len(_staged_dirs())
    try:
        with open_condition_sink() as sink:
            out = _run_checked(
                spec,
                artifact_dir=artifact_dir,
                lean_config=lean_config,
                skip_formal=skip_formal,
                skip_continuous=skip_continuous,
                project_onto_tangent=project_onto_tangent,
                candidate_override=candidate_override,
                laws=laws,
                refold=refold,
                statistical_naming=statistical_naming,
                partial_candidate=partial_candidate,
                derivation_path=derivation_path,
                prove_target_derivative=prove_target_derivative,
                structural_fingerprints=structural_fingerprints,
                prepare_proof_task=prepare_proof_task,
                proof_proposal=proof_proposal)
    except BaseException:
        # A run that raises after staging a certificate leaves no private
        # directory behind (nothing was published from it).
        for private in list(_staged_dirs()[staged_before:]):
            _remove_private_dir(private)
        raise
    try:
        if (candidate_override is not None and out.candidate_sympy is None
                and out.candidate_node is not None):
            # The override could not be rendered (see warnings): its conditions
            # were not collected, and the derived candidate's are not its own.
            raise ValueError("checked candidate has no rendering")
        checked = expression_open_conditions(out.candidate_sympy, origin="checked_candidate")
    except Exception as exc:  # noqa: BLE001 -- reporting must never change a result
        checked = ({"kind": "collection_incomplete", "statement": (
            f"denominator collection on the checked candidate failed: {type(exc).__name__}"),
            "origin": "checked_candidate", "discharged": False},)
    out.adjudication = record.to_dict()
    out.open_conditions = list(merge_open_conditions(record.open_conditions, sink, checked))
    # Output gate: a candidate that never reached the gate is withheld too;
    # then every withheld payload is removed, and a staged Lean certificate is
    # published only for a released candidate.
    _guard_unreleased_candidate(out)
    _withhold_candidate(out)
    _discard_or_publish_certificate(out)
    return out


def _run_checked(
    spec: ProblemSpec,
    *,
    artifact_dir: Path | str = "artifacts",
    lean_config: LeanConfig = DEFAULT_CONFIG,
    skip_formal: bool = False,
    skip_continuous: bool = False,
    project_onto_tangent: bool = True,
    candidate_override=None,
    laws=None,
    refold: bool = True,
    statistical_naming: bool = True,
    partial_candidate: bool = False,
    derivation_path: str = "point_mass",
    prove_target_derivative: bool = False,
    structural_fingerprints: bool = False,
    prepare_proof_task: bool = False,
    proof_proposal: Optional[Dict[str, Any]] = None,
) -> PipelineResult:
    """:func:`run` after adjudication; see its documentation."""
    spec.validate()
    if type(structural_fingerprints) is not bool:
        raise TypeError("structural_fingerprints must be a boolean")
    if derivation_path not in ("point_mass", "auto"):
        raise ValueError("derivation_path must be 'point_mass' or 'auto'")
    if partial_candidate and not refold:
        raise ValueError("partial_candidate requires refold=True; use refold=False alone for raw output")
    raw_encoding = not refold or partial_candidate

    # A public parameter is part of the contract, so a wrong type is refused
    # here, by name, rather than surfacing later out of the serializer as
    # "'Add' object has no attribute 'serialize'" — a message that names an
    # internal method and not the mistake.
    if candidate_override is not None and not isinstance(candidate_override, IRNode):
        raise TypeError(
            "candidate_override must be a canonical IR node "
            f"(autoeif.ir.IRNode), not {type(candidate_override).__name__}. "
            "A SymPy expression is not one: convert it with "
            "autoeif.ir.from_sympy(expr, ...), which is also where a construct "
            "the IR has no form for is refused."
        )

    # 1. derive -----------------------------------------------------------
    # The typed pipeline produces certificates, so it runs under the FORMAL
    # provenance contract: an opaque head whose dependence on P was never
    # declared is refused here rather than silently differentiated to zero.
    # See ``autoeif.provenance``.
    from . import provenance as _prov

    representation_fallback: Dict[str, Any] = {}
    source_domains = _source_domain_requirements(spec)
    try:
        with _prov.mode(_prov.FORMAL):
            if derivation_path == "point_mass":
                if partial_candidate:
                    raw, nuis_names, param_names, _res = _build_and_derive(spec, partial_candidate=True)
                else:
                    raw, nuis_names, param_names, _res = (
                        _build_and_derive(spec) if refold else _build_and_derive(spec, refold=False))
            else:
                automatic_model = _auto_model(spec)
                token = (_automatic_model.set(automatic_model)
                         if spec.estimand.kind != "expression" else None)
                try:
                    raw, nuis_names, param_names, _res = _build_and_derive(
                        spec, refold=refold, partial_candidate=partial_candidate,
                        derivation_path="auto", automatic_model=automatic_model)
                finally:
                    if token is not None:
                        _automatic_model.reset(token)
            if (spec.estimand.kind == "expression" and refold and not partial_candidate
                    and getattr(getattr(_res, "path_assessment", None), "selected_path", None)
                    != "compositional_dominated"):
                limitation = _compact_raw_limitation(raw, _res.density_bindings)
                if limitation:
                    compact_conditions = tuple(_res.conditions)
                    compact_assumptions = tuple(_res.assumptions)
                    raw, nuis_names, param_names, _res = _build_and_derive(
                        spec, refold=False, derivation_path=derivation_path,
                        automatic_model=(_auto_model(spec) if derivation_path == "auto" else None))
                    # Retain all previously disclosed analytic/path obligations;
                    # choosing a representation never discharges them.
                    _res.conditions = tuple(dict.fromkeys((*_res.conditions, *compact_conditions)))
                    _res.assumptions = tuple(dict.fromkeys((*_res.assumptions, *compact_assumptions)))
                    raw_encoding = True
                    representation_fallback = {"requested": "compact", "effective": "raw",
                                               "reason": limitation,
                                               "derivation_path": derivation_path}
            if source_domains:
                from ._pipeline.engine import OPEN_CONDITION, DerivationCondition

                additional = tuple(DerivationCondition(
                    origin="target_linear_solve", kind=OPEN_CONDITION,
                    statement=("linear_solve requires every A/b entry to be well-defined, "
                               "det(A) != 0 in its declared evaluation scope, and the "
                               "applicable moments/integrability. This condition is open. "
                               f"Scope: {json.dumps(record['scopes'], sort_keys=True)}."),
                    target=f"original target path {json.dumps(record['source_path'])}",
                ) for record in source_domains)
                _res.conditions = tuple(dict.fromkeys((*_res.conditions, *additional)))
                _res.assumptions = tuple(dict.fromkeys(
                    (*_res.assumptions, *(condition.tagged() for condition in additional))))
    except Exception as exc:  # a derivation failure is reported as DERIVATION_FAILED
        return _refused(PipelineResult(spec=spec, verdict=Verdict.DERIVATION_FAILED,
                                       error=f"{type(exc).__name__}: {exc}"),
                        "DERIVATION_EXCEPTION_" + type(exc).__name__)

    # A compositional source path has no compact-form binding. This remains
    # raw even when the caller requested only cosmetic refolding.
    compositional = (getattr(getattr(_res, "path_assessment", None), "selected_path", None)
                     == "compositional_dominated")
    raw_encoding = raw_encoding or compositional

    # 2. canonicalise ------------------------------------------------------
    # Every declared coordinate has a registered marginal density `f_<name>`;
    # naming them here lets a derivation that produced one (a threshold that
    # moves with the parameter) reach the IR as a `Density` node, while any
    # other density-like object is still refused by name.
    density_names = {f"f_{name}": name for name in spec.model.observation}
    raw_context = _res.raw_context if raw_encoding else None
    try:
        node = from_sympy(raw, nuisance_names=nuis_names, param_names=param_names,
                          density_names=density_names,
                          density_bindings=getattr(_res, "density_bindings", None),
                          measures=_registered_measures(spec), raw_context=raw_context)
    except UnsupportedConstruct as exc:
        return _refused(PipelineResult(
            spec=spec, verdict=Verdict.DERIVATION_FAILED, candidate_sympy=raw,
            error=f"candidate contains a construct outside the canonical IR: {exc}",
        ), "CANDIDATE_OUTSIDE_IR")

    derived_ir_sha = candidate_hash(node)
    # The derivation's own candidate, kept as a node (not only as the serialised
    # `projected_from_ir`): before any override or projection it is the influence
    # function the compiler produced, IF_np, which the complete-basis
    # efficiency record compares the checked candidate against.
    derived_node = node
    # The separately retained compiler derivative, in the same canonical IR
    # and admitted by the same names. Freeze BEFORE overrides and projection;
    # a missing compiler record must not be reconstructed from the candidate.
    der_node = None
    compiled = getattr(_res, "compiled_derivative", None)
    if compiled is not None:
        try:
            der_node = from_sympy(compiled, nuisance_names=nuis_names,
                                  param_names=param_names, density_names=density_names,
                                  density_bindings=getattr(_res, "density_bindings", None),
                                  measures=_registered_measures(spec), raw_context=raw_context)
        except UnsupportedConstruct as exc:
            return _refused(PipelineResult(
                spec=spec, verdict=Verdict.DERIVATION_FAILED, candidate_sympy=raw,
                error=f"the compiled derivative contains a construct outside the "
                      f"canonical IR: {exc}"), "DERIVATIVE_OUTSIDE_IR")
    selected_bindings = None
    selected_binding_error = ""
    from .formal.selected_target_codegen import selected_source_supported

    if (spec.model.kind == "nonparametric"
            and (spec.estimand.kind == "mar_mean" or selected_source_supported(spec))):
        from .formal.selected_target_codegen import (
            SelectedSourceUnsupported,
            bind_selected_source,
            selected_source_for,
        )

        try:
            selected_bindings = bind_selected_source(
                selected_source_for(spec), tuple(_res.nuisances))
        except SelectedSourceUnsupported as exc:
            # Missing proof interpretation must not alter the symbolic
            # result or manufacture an interpretation from familiar names.
            selected_binding_error = str(exc)
    # Single candidate identity: the displayed formula renders the node that is
    # checked. Without an override that is the derived expression itself; with
    # one it is the override's own rendering. If that rendering fails, no
    # formula is shown -- never the derived one, which was not checked.
    display_expr = raw
    display_error = ""
    if candidate_override is not None:
        node = candidate_override
        try:
            display_expr = to_sympy(node)
            display_latex = (sp.latex(display_expr, order="none") if raw_encoding
                             else sp.latex(display_expr))
        except Exception as exc:  # noqa: BLE001 -- display only, never a result
            display_expr, display_latex = None, ""
            display_error = ("the checked (override) candidate could not be rendered "
                             f"for display: {type(exc).__name__}: {exc}")
    else:
        display_latex = sp.latex(raw, order="none") if raw_encoding else sp.latex(raw)

    _target_ob = getattr(_res, "target_obstruction", None)
    out = PipelineResult(
        spec=spec,
        target_obstruction=(_target_ob.to_dict() if _target_ob is not None else {}),
        verdict=Verdict.DERIVATION_FAILED,
        candidate_sympy=display_expr,
        candidate_node=node,
        candidate_latex=display_latex,
        candidate_ir=serialize(node),
        candidate_sha=candidate_hash(node),
        formal_source_bindings=selected_bindings,
        representation_fallback=representation_fallback,
        # What the user asserted about the model, then what the ESTIMAND needs
        # in order to be pathwise differentiable at all (an estimating
        # equation's identification and implicit-function conditions). Typed
        # structured assumptions are rendered in between, only when declared.
        assumptions=(tuple(spec.model.assumptions)
                     + tuple(a.describe() for a in spec.model.structured_assumptions)
                     + tuple(spec.estimand.assumptions())),
        # What the derivation actually depended on, and under which measures.
        # Carried on the public result so a consumer can ask what the candidate
        # is a function of, instead of receiving a formula with no contract.
        dependency_contract=(_res.dependency_contract(structural_order="none")
                             if structural_fingerprints else _res.dependency_contract()),
    )
    if display_error:
        out.warnings.append(display_error)
    if getattr(_res, "root_stages", ()):
        out.assumptions = tuple(dict.fromkeys((*out.assumptions, *_res.assumptions)))
    if spec.estimand.kind == "expression":
        # Compact conditional-density cancellation does not prove its analytic
        # obligations. Keep them visible as well as in the dependency contract;
        # named routes keep their assumption display.
        pullout_assumptions = tuple(f"{c.tagged()} Subject: {c.target_display}."
                                    for c in _res.conditions
                                    if c.origin in ("conditional_density_pullout", "target_linear_solve"))
        out.assumptions = tuple(dict.fromkeys((*out.assumptions, *pullout_assumptions)))
    if der_node is not None:
        out.derivative_node = der_node
        out.derivative_ir = serialize(der_node)
        out.derivative_sha = candidate_hash(der_node)
    # A derivative obtained by a point mass on a continuous coordinate under a
    # FIXED measure is not justified by that path: recompute it along legal
    # affine density paths and record whether the two agree (a symbolic step,
    # not Lean-proved). The retained-derivative binding is refused unless they do.
    from .legal_path_agreement import check as _legal_path_check
    from .legal_path_agreement import requires_legal_path

    if der_node is not None and requires_legal_path(getattr(_res, "conditions", ())):
        out.path_legality = _legal_path_check(
            getattr(_res, "estimand", None), getattr(_res, "nuisances", None),
            model_kind=spec.model.kind).to_dict()
    nuisance_impls = _nuisance_impls(spec)
    context = getattr(_res, "raw_context", None)
    joint_bindings = (() if context is None else
                      tuple(binding for _, binding in context.densities
                            if binding.role == JOINT and binding.name == "f"))
    density_source = joint_bindings[0] if len(joint_bindings) == 1 else None

    # 3. project onto the model's tangent space, if it is a proper subspace --
    # The derivation does not consult the model, so on a restricted model it
    # returns the nonparametric influence function. That object represents the
    # derivative but is generally NOT the efficient influence function; the
    # efficient one is its projection onto T. Where that projection has a closed
    # form in the IR it is returned, because otherwise the answer would be to a
    # different question from the one asked.
    if (project_onto_tangent and candidate_override is None
            and spec.estimand.kind != "discounted_policy_value"):
        # (The fixed-point derivation's candidate is checked for membership by
        # its own falsifier and is never replaced by a projection: a candidate
        # outside T is reported as such, not repaired.)
        node = _project_if_needed(spec, node, out, nuisance_impls,
                                  laws=_membership_laws(spec, laws))

    # The binding is finalised HERE, after projection and before any check, so
    # it names the candidate the numerical layers and Lean actually examine.
    # Two things can make that differ from the derivation's own output: a
    # mutation-testing override, and the closed-form tangent-space projection
    # above. Built before projection it would record the pre-projection hash as
    # "checked" while the verifiers see the projected formula.
    _trace = out.dependency_contract.get("trace") or []
    out.contract_binding = {
        "contract_sha256": out.dependency_contract.get("contract_sha256"),
        "returned_expression_sha256": (_trace[-1].get("sha256") if _trace else None),
        # Both in the canonical-IR hash space, so they are directly comparable:
        # the candidate the derivation produced (captured before any override
        # or projection), and the one actually checked.
        "derived_candidate_ir_sha256": derived_ir_sha,
        "candidate_ir_sha256": out.candidate_sha,
        "candidate_is_derived": derived_ir_sha == out.candidate_sha,
        "projected": bool(out.projected_from_ir),
    }
    if raw_encoding:
        try:
            out.raw_candidate_replay = raw_to_json(node, version="auto")
        except ValueError as exc:
            # A represented derivative/candidate can still exceed this replay
            # vocabulary, notably a compact average capturing an enclosing raw
            # binder (a projection of a CLOSED raw candidate replays).
            # Retain its identities and report the representation gap before
            # any numerical/formal claim; never discard scope safeguards.
            out.error = f"raw candidate replay representation unsupported: {exc}"
            return out
        if representation_fallback:
            out.raw_symbolic_form = "unrefolded_fallback"
        elif partial_candidate and not compositional:
            out.raw_symbolic_form = "partially_refolded"
    if raw_encoding or (prove_target_derivative and spec.estimand.kind == "expression"):
        from .bundle import spec_record

        out.source_spec = spec_record(spec)
        out.source_spec_sha256 = _source_spec_sha256(out.source_spec)
        out.contract_binding["source_spec_sha256"] = out.source_spec_sha256
    if prove_target_derivative and der_node is not None:
        # This is the immutable compiler output converted to canonical IR
        # before candidate overrides and tangent projection. The formal route
        # binds hRepr to precisely this node with an external Lean equation.
        out.contract_binding["compiled_derivative_ir_sha256"] = out.derivative_sha

    # 4. numerical falsification -------------------------------------------
    # `laws` lets a caller supply reference laws inside the estimand's own
    # domain. It is needed, not a convenience: a ratio functional is undefined
    # wherever its denominator vanishes, and the default uniform product law
    # makes every covariance exactly zero. Passing None keeps the defaults.
    family = _delta_family(spec)
    tangent_done = False
    if spec.estimand.kind == "discounted_policy_value":
        # the exact falsifier of the discounted value (autoeif.numeric_discounted):
        # full tangent basis from the declared factors, the fixed objects at a stated
        # family, γ at a family when symbolic; it also checks membership in T and the
        # compiled derivative, so the generic tangent check is not run.
        from .numeric_discounted import verify_discounted_value

        out.numerical, member = verify_discounted_value(spec, node, derivative=der_node)
        out.tangent = _discounted_tangent_result(spec, member)
        tangent_done = True
        tangent_spec = spec
    elif spec.estimand.kind == "trajectory_policy_value":
        # The evaluation policy is SYMBOLIC (fixed and
        # known but arbitrary), so the candidate is tested at every member of a
        # stated policy family, on exact finite laws, against every point-mass and
        # score direction (autoeif.numeric_policy). Every member must pass.
        from .numeric_policy import verify_policy_value

        out.numerical = verify_policy_value(spec, node, laws=laws)
        tangent_spec = spec
    elif family:
        # δ is symbolic: the candidate claims the identity for EVERY δ > 0, so
        # it is tested at each member of a stated family, as the
        # fixed-reference candidate is tested for a family of G_0. Every
        # member must pass; the first non-pass is the result.
        # The nuisances are rebuilt AT each δ: the two-stage pseudo-regressions
        # m₁(·, a) depend on δ (π and μ do not, so for one stage this is a no-op).
        runs = [(v, verify_candidate(_with_delta(spec, v), node,
                                     params={spec.estimand.params[_family_key(spec) or "delta"]: v},
                                     nuisances=_nuisance_impls(_with_delta(spec, v)),
                                     density_bindings=_res.density_bindings,
                                     density_source=density_source,
                                     laws=laws))
                for v in family]
        bad = [(v, r) for v, r in runs if r.status != "PASS"]
        v_sel, out.numerical = bad[0] if bad else runs[-1]
        sym = {"delta": "δ", "epsilon": "ε"}.get(_family_key(spec) or "delta", "δ")
        out.numerical.warnings.append(
            f"{sym} is symbolic; the identity was tested at {sym} ∈ "
            f"{[str(v) for v in family]} (every member must pass)"
            + (f"; {sym} = {v_sel} did not pass" if bad else ""))
        out.tangent = _verify_tangent_family(spec, node, family)
        tangent_done = True
    else:
        out.numerical = verify_candidate(
            spec, node,
            nuisances=nuisance_impls,
            density_bindings=_res.density_bindings,
            density_source=density_source,
            laws=laws,
        )
        tangent_spec = spec
        _attach_restricted_efficiency(
            out, spec, node, derived_node, derived_ir_sha, laws=laws or (),
            nuisances=nuisance_impls, density_bindings=_res.density_bindings,
            density_source=density_source)

    # 4a. the compiled tangent space, and the candidate's place in it -------
    # Matters most exactly where it is easiest to forget: on a restricted model
    # many functions represent the derivative and only the one inside T is the
    # efficient one.
    if not tangent_done and spec.estimand.kind == "trajectory_policy_value" \
            and spec.model.kind == "mdp":
        # The candidate reads a SYMBOLIC evaluation policy and history densities; only
        # the policy layer can bind them, at laws of the Markov model.
        from .numeric_policy import markov_tangent_result

        out.tangent = markov_tangent_result(spec, node, laws=laws)
    elif not tangent_done:
        out.tangent = verify_tangent(
            tangent_spec, node,
            nuisances=nuisance_impls,
            # A projected candidate is in T by construction, so the caller's laws
            # suffice; an unprojected one must be checked beyond them.
            laws=(((laws or ()) if spec.estimand.kind == "expression" else ())
                  if out.projected_from_ir else _membership_laws(spec, laws)),
        )

    # 4b. continuous falsification ----------------------------------------
    # A second, structurally different attempt to refute the same candidate.
    # The discrete layer perturbs by point mass and is exact; this one perturbs
    # along model-valid density paths on a continuum and is floating-point. They
    # fail in different ways, which is the point of running both.
    if not skip_continuous:
        if (spec.estimand.kind == "fixed_reference_selected_mean"
                and spec.estimand.params["reference_measure"] == "lebesgue"):
            # continuous covariate, binary indicator -- the mixed-law
            # evaluator, the only layer that can carry both.
            from .numeric_fixed_reference import verify_fixed_reference_continuous

            out.numerical_continuous = verify_fixed_reference_continuous(spec, node)
        elif spec.estimand.kind == "shifted_policy_mean":
            # a continuous treatment translated by δ -- whole-line laws
            # (a finite or boxed law moves mass off its support under a shift),
            # the only layer that can carry it.
            from .numeric_shift import verify_shift_continuous

            out.numerical_continuous = verify_shift_continuous(spec, node)
        elif spec.estimand.kind in ("trajectory_policy_value", "discounted_policy_value"):
            # The exact layer above carries these kinds (the policy family included); the generic continuous layer has no
            # implementation of the evaluation policy and is not run.
            out.numerical_continuous = None
        elif spec.estimand.kind == "stochastic_dose_response":
            # a continuous treatment redrawn from its own marginal --
            # compact-support laws satisfying Kennedy et al.'s conditions (a
            # finite law has no Lebesgue density for ϖ), the only layer that can
            # carry it.
            from .numeric_dose import verify_dose_continuous

            out.numerical_continuous = verify_dose_continuous(spec, node)
        elif spec.estimand.kind == "cox_ph_score_operator":
            # θ of van der Vaart's Cox model -- continuous-time laws OF that
            # model (an atomless baseline hazard; no finite law is one), where the
            # candidate is checked against the model's own scores by quadrature.
            from .numeric_cox import verify_cox_continuous

            out.numerical_continuous = verify_cox_continuous(spec, node)
        else:
            out.numerical_continuous = verify_candidate_continuous(spec, node)

    # 5. formal certification ---------------------------------------------
    # Compact proof templates are not certificates for a raw scoped object.
    # A raw route would have to bind the checked representation explicitly.
    strong_route_reason = ""
    # Raw counting IR of a selected-mean program may reach the selected routes
    # through the selected normalization (a symbolic step, not Lean-proved). Both the actual candidate and
    # the separately retained derivative must normalize; the records are
    # provenance, never Lean evidence. Any refusal keeps the raw boundary.
    normalization_error = ""
    raw_formal = False
    if (raw_encoding and not skip_formal and selected_bindings is not None
            and der_node is not None):
        from .formal.selected_raw_normalization import normalize_selected_raw
        from .formal.selected_target_codegen import SelectedSourceUnsupported

        try:
            normalized_candidate = normalize_selected_raw(selected_bindings, node)
            normalized_derivative = normalize_selected_raw(selected_bindings, der_node)
        except SelectedSourceUnsupported as exc:
            normalization_error = str(exc)
        else:
            out.formal_normalization = {
                "candidate": normalized_candidate.record,
                "compiled_derivative": normalized_derivative.record,
            }
            raw_formal = True
    route: Optional[Route]
    if prove_target_derivative and (not raw_encoding or raw_formal):
        from .formal.routes import ExpressionTargetDerivativeFullTangent

        route = ExpressionTargetDerivativeFullTangent(
            selected_bindings=selected_bindings,
            selected_binding_error=selected_binding_error)
        if not route.applies(spec, node):
            strong_route_reason = route.why_not(spec, node)
            route = None
    else:
        route = select_route(spec, node) if not raw_encoding else None
        if route is None and raw_encoding and not raw_formal and not prove_target_derivative:
            # the conditional DAG-block route renders raw counting IR literally
            # (counting sums and the joint pmf, bound by a hypothesis), so a raw
            # candidate on a DECLARED-DAG model reaches it without any normalization.
            # The target-derivative route keeps its own contract.
            route = _raw_dag_route(spec, node)
        if prepare_proof_task and not raw_encoding:
            from .formal.route_planner import plan_routes

            out.route_plan = plan_routes(spec, node).to_dict()
        if (route is None and not prove_target_derivative and (raw_formal or not raw_encoding)
                and spec.estimand.kind == "expression" and selected_bindings is not None):
            from .formal.routes import SelectedCompositionCore

            core = SelectedCompositionCore(selected_bindings=selected_bindings,
                                           selected_binding_error=selected_binding_error)
            if core.applies(spec, node):
                route = core
    derivative_check = getattr(route, "compiled_derivative_unsupported_reason", None)
    derivative_refusal = (derivative_check(spec, node, der_node)
                          if derivative_check is not None else "")
    formal_route: Optional[Route] = None
    if skip_formal:
        out.route_unsupported_reason = "formal verification skipped by caller"
    elif raw_encoding and not raw_formal and not getattr(route, "renders_raw_ir", False):
        out.route_unsupported_reason = (
            "raw candidate formal binding is not yet implemented; "
            "no compact-form certificate is transferred"
            + (f" (selected normalization refused: {normalization_error})"
               if normalization_error else "")
            + _raw_dag_refusal(spec, node, target_mode=prove_target_derivative))
    elif not out.dependency_contract.get("available"):
        # A certificate is stated relative to the compiled derivative. With no
        # record of what that derivative depended on, nothing says which
        # objects varied with P, so no certificate is attempted.
        out.route_unsupported_reason = (
            "no dependency record is available for this derivation, so no "
            "certificate is attempted: "
            + (out.dependency_contract.get("reason") or "reason not recorded"))
    elif route is None:
        out.route_unsupported_reason = strong_route_reason or unsupported_reason(spec, node)
    elif derivative_refusal:
        out.route_unsupported_reason = derivative_refusal
    else:
        # The route accepted the spec and the candidate's shape; what is left to
        # discover is whether it can STATE this candidate: the independent request
        # contract and the generated artifact both render it. A candidate in a form
        # the route has no rendering for is the ordinary "no proof route" outcome,
        # reported with a specific code (autoeif.formal.lean_codegen.RouteRefusal).
        # Only that exception type is caught, and only around those two steps:
        # nothing here runs Lean, a numerical layer or the output gate.
        proof_route: Route = route
        from dataclasses import replace as _replace

        from .formal.lean_codegen import RouteRefusal
        from .formal.prelude_pin import pin_source, recording
        from .formal.request_contract import request_contract
        from .formal.source_scope import source_scope_contract

        try:
            # Freeze independent checker inputs before the source proposer runs.
            frozen_request_contract = request_contract(spec, proof_route, node, der_node)
            source_scope_guard = source_scope_contract(proof_route, spec)

            # A derivative-taking route receives the immutable node frozen before
            # candidate overrides/projection; it must never reconstruct h from the
            # current candidate. Other routes retain their estimand-built representer.
            # Recorded here as well as by `Route`'s own hook, so a route whose
            # `generate` the hook does not reach (a mixin, say) is still pinned. A
            # prelude that is not pinned is not trusted: the reference check then
            # refuses every prelude declaration the statement names (fail closed).
            _t_codegen = time.perf_counter()
            with recording() as _rec:
                artifact = (getattr(proof_route, "generate_with_derivative")(spec, node,
                                                                             der_node)
                            if getattr(proof_route, "takes_compiled_derivative", False)
                            else proof_route.generate(spec, node))
            if not getattr(artifact, "prelude_pins", ()) and hasattr(artifact, "prelude_pins"):
                artifact = _replace(artifact, prelude_pins=pin_source(artifact.source, _rec))
            out.phase_seconds["codegen"] = round(time.perf_counter() - _t_codegen, 3)
            if prepare_proof_task:
                # The target-derivative proof task (`autoeif.proof_task`) builds on the DEFAULT
                # artifact exactly as generated here (bindings, prelude pins, expected type).
                # Private, like the other generation-time records: never serialised.
                _private_set(out, "generated_artifact", artifact)
            formal_route = proof_route
        except RouteRefusal as refusal:
            # The exception message may quote the candidate; the summary never does.
            out.route_unsupported_reason = (
                f"proof route {proof_route.name!r} cannot render this candidate: "
                f"{refusal.summary} [{refusal.code}]")
            out.route_unsupported_code = refusal.code
    if formal_route is not None:
        route = formal_route
        out.route = route.name
        # Bind the certificate's derivative to the retained compiled one before
        # anything is proved: rendered from it, or a symbolic (not Lean-proved) equality
        # with the route's template, or an explicit refusal. Computed from the
        # frozen node, never from the candidate.
        from .formal.retained_template_bridge import (
            bind_retained_derivative,
            definition_signature,
        )

        _definitions = {n.name: sig for n in (getattr(_res, "nuisances", None) or ())
                        if getattr(n, "name", None)
                        for sig in [definition_signature(getattr(n, "expr", None))]
                        if sig is not None}
        out.retained_derivative_binding = bind_retained_derivative(
            spec, route, der_node, derivation_definitions=_definitions,
            candidate=node, path_legality=out.path_legality or None,
            derivation_nuisances=_registered_atom_names(_res, spec) or None).to_dict()
        # The kernel's symbolic bound stopped the derivative-template comparison
        # (a wrong or unusual candidate): an ordinary refusal with its reason code,
        # reported like a route that declined the candidate. Never a certificate:
        # a refused binding already keeps the verdict off FORMALLY_VERIFIED.
        _bound_code = out.retained_derivative_binding.get("reason_code")
        if _bound_code and not out.route_unsupported_code:
            out.route_unsupported_code = str(_bound_code)
            out.route_unsupported_reason = (
                f"proof route {route.name!r}: " + str(out.retained_derivative_binding.get("reason", "")))
        # A template-defined derivative is accepted only if the artifact carries
        # exactly the template contract rebuilt from the estimand's declarations.
        if out.retained_derivative_binding.get("status") == "ESTIMAND_TEMPLATE_BY_DESIGN":
            from .formal.retained_template_bridge import template_contract_reason

            _why = template_contract_reason(spec, route, node, artifact)
            out.retained_derivative_binding = dict(
                out.retained_derivative_binding,
                **({"status": "REFUSED", "bound": False, "reason": _why} if _why else
                   {"template_contract": "tamper-checked: artifact bindings equal the "
                                         "registered contract rebuilt from the spec; the "
                                         "tie to the estimand's declarations is the "
                                         "kernel's rfl elaboration of those equations"}))
        # The stronger route cannot certify its own statement by deleting the
        # new clause or source equation from its metadata. Reconstruct all
        # runner inputs independently from the pipeline's frozen inputs, and
        # require the proposer to carry that complete contract as well.
        strong_contract = None
        strong_contract_error = ""
        if prove_target_derivative:
            from .formal.routes import target_derivative_contract

            assert der_node is not None, "the stronger route requires an independently compiled derivative"
            strong_contract = target_derivative_contract(
                spec, node, der_node, selected_bindings=selected_bindings)
        elif route.name == "selected_composition_core":
            from .formal.selected_target_codegen import selected_core_contract

            assert der_node is not None and selected_bindings is not None
            strong_contract = selected_core_contract(spec, node, der_node, selected_bindings)
        if strong_contract is not None:
            if (artifact.expected_type != strong_contract.expected_type
                    or tuple(artifact.candidate_binding) != strong_contract.bindings
                    or tuple(artifact.statement_names) != strong_contract.statement_names):
                strong_contract_error = (
                    "the target-derivative artifact omitted or changed its independently required "
                    "full target-derivative statement/source/candidate/derivative bindings"
                    if prove_target_derivative else
                    "the core artifact omitted or changed its independently required "
                    "statement/candidate/derivative bindings")
        if frozen_request_contract is not None:
            strong_contract_error = (
                strong_contract_error or frozen_request_contract.artifact_error(artifact))
            if strong_contract is None:
                strong_contract = frozen_request_contract
        if source_scope_guard is not None:
            strong_contract_error = (
                strong_contract_error
                or source_scope_guard.reason(artifact.scope, artifact.expected_type))

        proposal_contract_error = ""
        if not strong_contract_error and (prepare_proof_task or proof_proposal is not None):
            from .bundle import spec_record
            from .formal.proof_proposals import ProofTask, ProposalError

            try:
                out.proof_task = ProofTask.from_artifact(
                    artifact, derivative_sha256=out.derivative_sha,
                    source_spec_sha256=_source_spec_sha256(spec_record(spec)))
                if proof_proposal is not None:
                    artifact = out.proof_task.apply(artifact, proof_proposal)
                    out.proof_proposal = {"status": "SUBMITTED_FOR_CHECKING",
                                          "task_sha256": out.proof_task.task_sha256}
            except ProposalError as exc:
                out.proof_proposal = {"status": "UNSUPPORTED", "reason": str(exc)}
                if proof_proposal is not None:
                    proposal_contract_error = str(exc)
        # The scope travels with the artifact, so a route cannot produce a
        # certificate without saying what it covers.
        declared_scope = (source_scope_guard.reporting_scope(artifact.scope)
                          if source_scope_guard is not None else
                          frozen_request_contract.reporting_scope(artifact)
                          if frozen_request_contract is not None else artifact.scope)
        _before_route = set(out.assumptions)
        out.assumptions = tuple(out.assumptions) + tuple(artifact.assumptions)
        # Output gate: remember which lines the ROUTE stated -- some quote the
        # candidate ("For this estimand h(O) = ...") and are withheld with it.
        _private_set(out, "route_assumptions", frozenset(
            line for line in artifact.assumptions if line not in _before_route))
        # A hypothesis that asserts the conclusion would make the theorem
        # vacuous. The routes never emit one and the Lean runner scans the
        # generated source, but the metadata path is checked too — it is the
        # part a reader actually sees.
        check_not_circular(out.assumptions)
        # Output gate: generated privately, published only on release.
        path = _stage_certificate_path(
            out, Path(artifact_dir) / f"{artifact.module_name}_{out.candidate_sha[:12]}.lean")
        # `expected_type` is the full ∀-type the route says its headline theorem
        # has, rendered from the SPECIFICATION rather than from the proof
        # template. The runner appends a kernel-checked typed witness for it.
        # Without one, compilation and a clean axiom print establish only that
        # *something* was proved — the runner's docstring records a `True := by
        # trivial` source being accepted. A route that does not bind its
        # statement passes "" and the result is marked `type_checked=False`.
        if strong_contract_error or proposal_contract_error:
            from .formal.runner import LeanResult

            out.formal = LeanResult(status="REJECTED", theorem=artifact.theorem_name,
                                    reason=strong_contract_error or proposal_contract_error)
        else:
            statement_options: Dict[str, Any] = {}
            if strong_contract is not None:
                statement_options["statement_names"] = strong_contract.statement_names
            elif getattr(artifact, "statement_names", ()):
                statement_options["statement_names"] = artifact.statement_names
            _t_formal = time.perf_counter()
            out.formal = check_artifact(
                artifact.source, artifact.theorem_name, path, config=lean_config,
                expected_type=(strong_contract.expected_type if strong_contract else
                               getattr(artifact, "expected_type", "") or None),
                # Bind the displayed candidate outside the artifact.
                candidate_binding=(strong_contract.bindings if strong_contract else
                                   getattr(artifact, "candidate_binding", ()) or ()),
                # Resolve required modules before compilation.
                required_modules=getattr(route, "required_statlean_modules", ()) or (),
                # Pin the inlined repository preludes outside the artifact.
                prelude_pins=getattr(artifact, "prelude_pins", ()) or (),
                **statement_options,
            )
            out.phase_seconds["formal"] = round(time.perf_counter() - _t_formal, 3)
            out.phase_seconds.update(getattr(out.formal, "phase_seconds", None) or {})
        # The route DECLARED a scope; the RUN decides what is in force. Three
        # facts are stamped in, and two of them can collapse the claim.
        #
        # On anything but VERIFIED, every Lean row collapses, so the recorded
        # scope can never advertise what a rejected proof would have shown.
        #
        # On VERIFIED-but-unbound it collapses too: `type_checked` is False
        # exactly when the artifact carries no typed witness, so the kernel
        # established that *something* was proved and nothing established
        # *what*. Resolving on the status alone would overclaim: substituting
        # `theorem cert : True := by trivial` into a route would keep
        # `candidate_representation="proved"` and a headline asserting the
        # kernel had accepted a proof about that exact candidate.
        #
        # The numerical check is stamped in whatever Lean did. It is the guard
        # on the symbolic step (not Lean-proved; docs/trust-model.md), so a rejected
        # certificate must not erase a falsification attempt that ran and
        # failed to refute.
        type_checked = bool(getattr(out.formal, "type_checked", False))
        scope_options = {}
        if prove_target_derivative:
            scope_options["functional_derivative_statement_bound"] = bool(
                strong_contract is not None and not strong_contract_error
                and out.formal.status == "VERIFIED" and type_checked
                and getattr(out.formal, "candidate_bound", False)
                and getattr(out.formal, "derivative_bound", False))
        out.proof_scope = declared_scope.resolved(
            kernel_status=out.formal.status,
            type_checked=type_checked,
            axioms=getattr(out.formal, "axioms", None),
            numeric_check=_numeric_check(out),
            # Whether the audit actually bound the candidate to the displayed
            # term. Recorded by the runner rather than inferred from the route:
            # a scope that says PROVED on a run where no binding
            # was elaborated is a claim with nothing behind it.
            candidate_bound=bool(getattr(out.formal, "candidate_bound", False)),
            derivative_bound=bool(getattr(out.formal, "derivative_bound", False)),
            **scope_options,
        )
        _binding = out.retained_derivative_binding or {}
        if _binding:
            from .formal.retained_template_bridge import binding_note

            _status = _binding.get("status", "")
            # The template interpretation additionally needs the kernel to have
            # elaborated the template bindings themselves.
            _template_ok = (_status == "ESTIMAND_TEMPLATE_BY_DESIGN"
                            and bool(_binding.get("template_contract"))
                            and bool(getattr(out.formal, "candidate_bound", False))
                            and bool(getattr(out.formal, "derivative_bound", False)))
            _scope_binding = ("BOUND" if _binding.get("bound") else
                              "ESTIMAND_TEMPLATE_BY_DESIGN" if _template_ok
                              else "REFUSED")
            _note = {
                "BOUND": binding_note(_binding),
                "ESTIMAND_TEMPLATE_BY_DESIGN": (
                    "No compiled derivative exists on this path: the certificate's derivative "
                    "is the estimand template keyed to the declared generators (by design)."),
                "REFUSED": ("The certificate's derivative (hRepr) is NOT bound to the "
                            "derivative AutoEIF compiled: "
                            + ("template-defined derivative not accepted: its bindings were "
                               "not validated against the estimand or not elaborated by the "
                               "kernel" if _status == "ESTIMAND_TEMPLATE_BY_DESIGN"
                               else str(_binding.get("reason", "")))),
            }[_scope_binding]
            out.proof_scope = _replace(out.proof_scope, retained_derivative_binding=_scope_binding,
                                       notes=tuple(out.proof_scope.notes) + (_note,))
        if raw_formal:
            from .formal.selected_raw_normalization import CONDITIONS, NORMALIZATION_VERSION

            out.proof_scope = _replace(out.proof_scope, notes=tuple(out.proof_scope.notes) + (
                "Symbolic step (not Lean-proved): the actual raw counting candidate "
                f"and retained derivative were normalized ({NORMALIZATION_VERSION}) to the "
                "selected conditional-moment expressions the certificate renders; hashes in "
                "formal_normalization.",))
            out.assumptions = tuple(dict.fromkeys((*out.assumptions, *(
                f"Normalization condition (symbolic, not Lean-proved): {condition}"
                for condition in CONDITIONS))))
        if out.formal.status == "VERIFIED" and not type_checked:
            # Surfaced as a warning as well as in the scope, because the scope
            # table is read by someone who already knows to look for it and a
            # warning is read by everybody.
            out.warnings.append(
                f"THE CERTIFICATE'S STATEMENT WAS NOT CHECKED. Route "
                f"{out.route!r} declared no `expected_type`, so the generated "
                f"artifact carries no kernel-checked typed witness binding its "
                f"headline theorem to a declared statement. Lean accepted the "
                f"file and its axioms are clean — that establishes that "
                f"something was proved, not what. No candidate-specific claim "
                f"follows from it, and the recorded proof scope asserts none."
            )
        # When the kernel rejects, let the route explain the likely cause. This
        # never overrides Lean's ruling — it only helps the reader tell "the
        # candidate is wrong" from "this template's proof technique is too weak
        # for a candidate of this shape".
        #
        # GUARDED ON THE RUN HAVING FINISHED. A compile timeout also carries
        # `PROOF_FAILED`, and asking the route to explain why a proof failed
        # when no proof was attempted to completion produces a confident
        # paragraph about a candidate nothing objected to.
        if (out.formal.status == "PROOF_FAILED"
                and not classify_incomplete_formal_run(out.formal)[0]):
            explain = getattr(route, "explain_proof_failure", None)
            if explain is not None:
                note = explain(spec, node)
                if note:
                    out.warnings.append(f"proof-failure diagnostic: {note}")

    # 6. adjudicate --------------------------------------------------------
    out.verdict = _adjudicate(out)
    # OUTPUT_GATE: no candidate is reported as the EIF without the evidence for
    # it (restricted-model efficiency, Ψ defined somewhere it was examined).
    _apply_output_gates(out, spec)
    if out.target_obstruction.get("established"):
        # Said next to whatever the verdict is, never instead of it: a numerical
        # pass at laws without a tie is not evidence of regularity at the
        # true law, and the formal route is withheld for the same reason.
        out.warnings.append(
            "exceptional-law obstruction: " + str(_target_ob.summary
                                                 if _target_ob is not None else ""))
    if spec.estimand.kind == "expression":
        # An internal representation fallback is not an explicit request to
        # disable cosmetic refolding. Optional presentation still reads only
        # the already checked expression; it cannot compactify its proof scope.
        naming_disabled_for_raw = raw_encoding and not (refold and representation_fallback)
        if naming_disabled_for_raw or not statistical_naming or not out.contract_binding.get(
                "candidate_is_derived", False):
            out.statistical_presentation = {
                "enabled": False,
                "status": None,
                "reason": ("statistical naming is disabled for the raw candidate mode"
                           if naming_disabled_for_raw else
                           "statistical naming disabled by caller"
                           if not statistical_naming else
                           "statistical naming is unavailable for a replaced candidate"),
                "definitions": [],
                "checked_candidate_sha256": out.candidate_sha,
            }
        else:
            # Presentation runs after adjudication and reads the immutable
            # source program plus the expression already derived. Neither the
            # displayed expression nor generated names feed the IR, falsifiers,
            # formal route, candidate binding, or verdict.
            try:
                from .statistical_names import (
                    discover_statistical_definitions,
                    name_statistical_quantities,
                )

                definitions = discover_statistical_definitions(
                    spec.estimand.params["program"], spec.model.observation,
                    discrete_coordinates=spec.model.discrete_coordinates)
                named = name_statistical_quantities(
                    raw, definitions, spec.model.observation,
                    discrete_coordinates=spec.model.discrete_coordinates,
                    density_bindings=getattr(_res, "density_bindings", None))
                out.statistical_presentation = {
                    "enabled": True,
                    "status": named.status,
                    "reason": named.reason,
                    "sympy": (sp.sstr(named.expression, order="none")
                              if raw_encoding else str(named.expression)),
                    "latex": (sp.latex(named.expression, order="none")
                              if raw_encoding else sp.latex(named.expression)),
                    "definitions": [definition.to_dict() for definition in named.used],
                    "checked_candidate_sha256": out.candidate_sha,
                }
            except Exception as exc:  # noqa: BLE001 -- optional display only
                try:
                    display_error = str(exc)
                except Exception:  # noqa: BLE001 -- even exception payloads may render
                    display_error = "exception detail unavailable"
                out.statistical_presentation = {
                    "enabled": True,
                    "status": "REFOLDING_INCOMPLETE",
                    "reason": ("optional statistical presentation unavailable: "
                               f"{type(exc).__name__}: {display_error}"),
                    # Do not call another renderer inside a renderer's error
                    # handler. The checked expression/replay remains in the
                    # main candidate record, and its LaTeX is already cached.
                    "sympy": "",
                    "latex": out.candidate_latex,
                    "definitions": [],
                    "checked_candidate_sha256": out.candidate_sha,
                }
    return out


def _raw_dag_route(spec: ProblemSpec, node: IRNode) -> Optional[Route]:
    """The DAG-block route for a RAW candidate on a declared-DAG model, if it applies."""
    from .formal.routes import declared_dag_reason

    if not declared_dag_reason(spec):
        return None
    from .formal.dag_projection_codegen import DAGBlockProjection

    route = DAGBlockProjection()
    return route if route.applies(spec, node) else None


def _raw_dag_refusal(spec: ProblemSpec, node: IRNode, *, target_mode: bool = False) -> str:
    """Why the DAG-block route did not take a raw declared-DAG candidate (else "")."""
    from .formal.routes import declared_dag_reason

    if not declared_dag_reason(spec):
        return ""
    from .formal.dag_projection_codegen import DAGBlockProjection

    route = DAGBlockProjection()
    if target_mode:
        return (f"; {route.name} is not substituted for the requested target-derivative "
                "statement")
    return f"; {route.name}: {route.why_not(spec, node)}"


def _discounted_tangent_result(spec: ProblemSpec, member: Dict[str, Any]) -> TangentResult:
    """The membership record of :func:`autoeif.numeric_discounted.verify_discounted_value`
    as a :class:`~autoeif.tangent_verify.TangentResult`, with the compiled tangent's
    own status and description."""
    try:
        tangent = spec.model.tangent
        status = getattr(tangent, "status", "TANGENT_STRUCTURAL")
        describe, is_full = tangent.describe(), tangent.is_full
        entry, obligations = tangent.formal_entry_point(), tuple(tangent.obligations())
    except Exception as exc:  # noqa: BLE001 -- recorded, not hidden
        status, describe, is_full, entry, obligations = (
            "TANGENT_UNAVAILABLE", f"the model did not compile: {exc}", False, "", ())
    res = TangentResult(status=status, describe=describe, is_full=is_full,
                        formal_entry_point=entry, obligations=obligations,
                        membership=member.get("membership", "NOT_CHECKED"),
                        max_membership_residual=member.get("max_residual", "0"),
                        projection_laws=("OK" if member.get("projection_valid") else
                                         "VIOLATED"),
                        laws=("autoeif.numeric_discounted battery",))
    res.warnings.append(f"membership checked against a full basis of the declared "
                        f"factors' tangent space ({member.get('basis_size', 0)} "
                        f"directions); compiled tangent: {member.get('compiled_tangent')}")
    if res.membership == "NOT_IN_TANGENT":
        res.failures.append(f"the candidate is NOT in the declared model's tangent space "
                            f"(max ‖φ − Πφ‖² = {res.max_membership_residual})")
    return res


def _numeric_check(out: "PipelineResult") -> str:
    """The proof scope's `symbolic_derivative_numeric_check`, from both layers.

    The symbolic step (not Lean-proved) is guarded by independent falsification, so the
    scope records what that falsification actually said rather than leaving it
    to prose two sections away. Two layers feed it and they fail differently:
    the discrete one is exact and perturbs by point mass, the continuous one is
    floating-point and perturbs along model-valid density paths.

    Rules, weakest-wins:

    * either layer refuting ⇒ ``FAIL``. A refutation is never outranked by the
      other layer passing.
    * the discrete layer missing or erroring ⇒ ``UNSUPPORTED``; declining for a
      structural reason (its own ``UNSUPPORTED``) ⇒ the continuous layer's
      ``PASS``, else ``UNSUPPORTED``. Zero work is not a pass.
    * the continuous layer inconclusive ⇒ ``UNSTABLE``: that is a statement
      about the verifier, not about the candidate, and it must not read as
      either support or refutation.
    """
    n = out.numerical
    c = out.numerical_continuous
    if n is None or n.status == "ERROR":
        return "UNSUPPORTED"
    if n.status == "FAIL" or (c is not None and c.status == "FAIL"):
        return "FAIL"
    if n.status == "UNSUPPORTED":
        # The discrete layer declined for a STRUCTURAL reason (the functional
        # is not pathwise differentiable on a finitely supported law). The
        # continuous layer is then the only independent falsifier, and its
        # PASS is what the field records; anything less is UNSUPPORTED.
        return "PASS" if (c is not None and c.status == "PASS") else "UNSUPPORTED"
    if n.status != "PASS":
        return "UNSUPPORTED"
    if c is not None and c.status in ("UNSTABLE", "NUMERICAL_ERROR",
                                     "INVALID_PATH"):
        return "UNSTABLE"
    return "PASS"


def _attach_restricted_efficiency(out: "PipelineResult", spec: ProblemSpec, node: IRNode,
                                  derived_node: IRNode, derived_sha: str, *, laws,
                                  nuisances, density_bindings, density_source) -> None:
    """REPORT-ONLY: complete-basis efficiency checks for a restricted tangent.

    Attached to the numerical result as ``restricted_model_efficiency``; no verdict
    reads it. A failure to compute it is recorded, never raised: the
    record is additive evidence and must not change what the run already reports.
    A ``FAIL`` or ``ERROR`` record is also said in ``numerical.warnings`` (and so in
    the markdown report), because the JSON field alone never reaches a reader.
    """
    if out.numerical is None:
        return
    try:
        if spec.model.tangent.is_full:
            return
        from .numeric import restricted_model_efficiency

        out.numerical.restricted_model_efficiency = restricted_model_efficiency(
            spec, node, derived_node, laws=laws,
            nuisances=nuisances, density_bindings=density_bindings,
            density_source=density_source,
            reference_label=("the derivation's candidate before any override or "
                             f"projection (canonical-IR sha256 {derived_sha})"))
    except Exception as exc:  # noqa: BLE001 -- recorded, not hidden, never a pass
        out.numerical.restricted_model_efficiency = {
            "status": "ERROR", "verdict_input": False,
            "reason": f"{type(exc).__name__}: {exc}"[:500]}
    record = out.numerical.restricted_model_efficiency
    if record.get("status") in ("FAIL", "ERROR"):
        failures = record.get("failures")
        detail = (str(failures[0]) if isinstance(failures, list) and failures
                  else str(record.get("reason") or ""))[:300]
        out.numerical.warnings.append(
            "restricted-model efficiency: the supplementary complete-basis check "
            f"returned {record['status']}" + (f" ({detail})" if detail else "")
            + ". This record is report-only; the ordinary numerical check has "
            f"status {out.numerical.status}. Efficiency also requires candidate "
            "membership in the declared tangent space; finite-law checks do not "
            "establish full-model or formal certification.")


def _membership_laws(spec: ProblemSpec, laws) -> tuple:
    """Laws on which tangent-space membership of an expression candidate is judged.

    Membership at finitely many CALLER-chosen laws proves nothing about the
    declared model: at a degenerate law (W constant under W independent of A) the
    nonparametric influence function lies in T although it does not at a generic
    law of the model, so if the caller's laws replaced the default ones,
    ``IN_TANGENT`` could skip the projection and release the wrong function as the
    EIF. The caller's laws are therefore only ADDED to the default laws, never
    substituted for them, and membership must hold on all of them.
    """
    if spec.estimand.kind != "expression":
        return ()
    if not laws:
        return ()
    if spec.model.tangent.is_full:
        return tuple(laws)  # membership is automatic on a full tangent space
    from .numeric import default_laws

    return tuple(laws) + tuple(default_laws(spec))


def _project_if_needed(spec: ProblemSpec, node: IRNode, out: "PipelineResult",
                       nuisance_impls, *, laws=()) -> IRNode:
    """Replace the candidate by ``Π_T candidate`` when the model demands it.

    Fires when the tangent space is a proper subspace, the derived candidate is
    NOT PROVEN to lie in it, and the projection has a closed form. Otherwise the
    derived candidate is kept and the situation is reported, because
    substituting something that cannot be written down exactly would be worse
    than saying so.

    OUTPUT_GATE (projection unless membership is proven). "Not proven" includes
    membership ``ERROR`` and ``NOT_CHECKED`` -- most often the target evaluator
    ran out of work on every law -- not only a witnessed ``NOT_IN_TANGENT``.
    Projecting is safe whatever the truth: Π_T is idempotent, so a candidate already in T is returned unchanged
    as a function (only its expression may differ). The firing is recorded as
    ``OUTPUT_GATE: projected_on_unproven_membership``. A tangent for which no
    finite law exists (``finite_law_unavailable``: the Cox model) has no
    finite-law membership question and is not projected on this ground.
    """
    tangent = spec.model.tangent
    if tangent.is_full:
        return node

    unproven = False
    if spec.estimand.kind == "trajectory_policy_value" and spec.model.kind == "mdp":
        # Kallus and Uehara's Markov model M2: the per-stage projection onto
        # the compiled T_M2, structurally (autoeif.policy_projection); membership and
        # representation are then checked by the policy layer on a basis of T_M2 at
        # laws of the model, and proved by the route.
        from .policy_projection import project_markov

        projection: Any = project_markov(spec, node)
    else:
        # Membership can change with δ/ε even when representation holds at
        # every value: an excluded score can have a coefficient that vanishes
        # at just one family member. Use the same complete check as `run`.
        family = _delta_family(spec)
        if family:
            pre = _verify_tangent_family(spec, node, family)
        else:
            pre = verify_tangent(spec, node, nuisances=nuisance_impls, laws=laws)
        # IN_TANGENT is proven membership; NOT_APPLICABLE is the full-tangent
        # status (unreachable here, kept for safety). Everything else -- a
        # witnessed NOT_IN_TANGENT, or ERROR / NOT_CHECKED, where nothing was
        # established -- is projected.
        if pre.membership in ("IN_TANGENT", "NOT_APPLICABLE"):
            return node
        unproven = pre.membership != "NOT_IN_TANGENT"
        if unproven and bool(getattr(tangent, "finite_law_unavailable", "")):
            return node
        if unproven:
            _guard_event(
                out, "projected_on_unproven_membership",
                f"membership of the derived candidate in T was {pre.membership} (not "
                f"established) before projection: "
                + ("; ".join(pre.warnings[-1:]) or "no law evaluated it"))
        projection = project_symbolic(tangent, node)
        if unproven and not projection.ok:
            _guard_event(out, "projection_unavailable_on_unproven_membership",
                         projection.reason)
    out.projection = projection
    projected = projection.node
    if projected is None:  # i.e. `not projection.ok`
        out.warnings.append(
            ("the derived candidate's membership in this model's tangent space "
             "could not be established, so it may be an influence function that is "
             "not the efficient one, and no closed-form projection is available to "
             "replace it: "
             if unproven else
             "the derived candidate lies outside this model's tangent space, so "
             "it is an influence function but not the efficient one, and no "
             "closed-form projection is available to replace it: ")
            + projection.reason
        )
        return node

    out.projected_from_ir = serialize(node)
    out.warnings.append(
        "THE REPORTED EIF IS A PROJECTION. The derivation returns the "
        "nonparametric influence function, which for this restricted model is "
        "not the efficient one; it has been replaced by its projection onto "
        "the model's tangent space (" + projection.reason + "). The expression "
        "that was derived is recorded under 'projected_from_canonical_ir'."
        + (" (OUTPUT_GATE) It was projected because its membership in T could not "
           "be established; Π_T is idempotent, so had it been in T it is unchanged "
           "as a function." if unproven else "")
    )
    node = projected
    out.candidate_node = node
    out.candidate_ir = serialize(node)
    out.candidate_sha = candidate_hash(node)
    out.candidate_sympy = to_sympy(node)
    out.candidate_latex = sp.latex(out.candidate_sympy)
    return node


# ---------------------------------------------------------------------------
# OUTPUT_GATE / OUTPUT GATE: never release a candidate without the evidence for it
# ---------------------------------------------------------------------------
# Incompleteness is not a contradiction: an anomalous positive verdict is not
# rewritten to INCONSISTENT_VERIFICATION_RESULTS; it has its own status,
# REQUIRED_CHECKS_INCOMPLETE.

#: Verdicts that already say the candidate is wrong, not efficient, untrustworthy
#: or absent. The gate never replaces one of them (a refutation keeps its class),
#: and with any of them the candidate is not released as the EIF.
_NOT_EIF_VERDICTS = frozenset({
    Verdict.NUMERICAL_VERIFICATION_FAILED, Verdict.INCONSISTENT_VERIFICATION_RESULTS,
    Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL, Verdict.DERIVATION_FAILED,
    Verdict.NOT_IDENTIFIED, Verdict.WITNESS_REPLAY_FAILED,
    Verdict.REQUIRED_CHECKS_INCOMPLETE,
})
#: The verdicts the gate REPLACES by REQUIRED_CHECKS_INCOMPLETE when a required
#: check is incomplete: the ones a consumer reads as "here is the answer" or as a
#: neutral "no proof route". FORMAL_PROOF_FAILED and
#: FORMAL_VERIFICATION_NOT_COMPLETED keep their verdict (and fields) and are
#: withheld under it.
_GATE_REPLACEABLE = frozenset({Verdict.FORMALLY_VERIFIED, Verdict.NUMERICALLY_VERIFIED_ONLY,
                               Verdict.FORMAL_VERIFICATION_UNSUPPORTED})
#: Reason codes that REFUTE the candidate rather than leave a check incomplete.
_REFUTING_REASONS = frozenset({"NUMERICAL_FAIL", "CONTINUOUS_REFUTATION",
                               "TANGENT_NOT_IN_TANGENT", "PROJECTION_LAWS_VIOLATED"})


def _guard_event(out: "PipelineResult", event: str, detail: str = "") -> None:
    """Record one OUTPUT_GATE firing: structured (``out.output_gate``) and greppable.

    Every firing adds the line ``OUTPUT_GATE: <event>`` (plus detail) to the
    warnings and increments ``output_gate["counters"][event]``; the JSON result
    carries both. Details never contain the candidate's formula.
    """
    record = out.output_gate.setdefault("events", [])
    counters = out.output_gate.setdefault("counters", {})
    details = out.output_gate.setdefault("details", [])
    tag = f"OUTPUT_GATE: {event}"
    if tag not in record:
        record.append(tag)
    counters[event] = counters.get(event, 0) + 1
    if detail:
        details.append({"event": event, "detail": str(detail)[:600]})
    out.warnings.append(tag + (f" -- {str(detail)[:600]}" if detail else ""))


def _gate_reasons(out: "PipelineResult", spec: ProblemSpec) -> list:
    """Why the checked candidate is not established, as machine-readable codes.

    Empty exactly when every REQUIRED check completed and supports the candidate:
    the discrete derivative check passed (or declined STRUCTURALLY and the
    continuous layer passed -- never after a target work/precision shortfall,
    ``numerical.incomplete_check``), nothing refuted it, and on a restricted model
    membership in T is IN_TANGENT, or the candidate is the closed-form projection
    Π_T(IF) (by construction in T), or a bound certificate PROVED membership where
    no finite-law check exists. A closed-form projection does not by itself
    establish the released candidate: its own membership must check too. Lean
    is never required.
    """
    reasons: list = []
    num = out.numerical
    cont = out.numerical_continuous
    continuous_pass = cont is not None and cont.status == "PASS"
    incomplete = bool(num is not None and getattr(num, "incomplete_check", ""))
    numerical_pass = num is not None and not incomplete and (
        num.status == "PASS" or (num.status == "UNSUPPORTED" and continuous_pass))
    if incomplete:
        reasons.append("TARGET_CHECK_INCOMPLETE")
    if num is not None and getattr(num, "undefined_at_every_law", False):
        reasons.append("TARGET_UNDEFINED_AT_EVERY_LAW")
    if not numerical_pass:
        reasons.append("NUMERICAL_" + (num.status if num is not None else "NOT_RUN"))
    if cont is not None and cont.status == "FAIL":
        reasons.append("CONTINUOUS_REFUTATION")
    tan = out.tangent
    tangent = getattr(spec.model, "tangent", None)
    if tangent is not None and not tangent.is_full:
        proved_membership = (
            out.verdict == Verdict.FORMALLY_VERIFIED
            and out.formal is not None and out.formal.ok
            and getattr(out.proof_scope, "candidate_membership", None) == "PROVED")
        if tan is None:
            reasons.append("TANGENT_NOT_RUN")
        elif tan.membership == "NOT_IN_TANGENT":
            reasons.append("TANGENT_NOT_IN_TANGENT")
        elif tan.membership != "IN_TANGENT" and not (
                tan.membership == "NOT_CHECKED" and proved_membership):
            # Also after a closed-form projection: a projected candidate is
            # released only once its own membership is established.
            reasons.append("TANGENT_" + tan.membership)
    if tan is not None and tan.projection_laws == "VIOLATED":
        reasons.append("PROJECTION_LAWS_VIOLATED")
    return list(dict.fromkeys(reasons))


def _apply_output_gates(out: "PipelineResult", spec: ProblemSpec) -> None:
    """Gate the adjudicated verdict on the evidence for the candidate (after
    :func:`_adjudicate`, before presentation). Reads only records the run
    already computed; the payload itself is removed at the end of :func:`run`
    (:func:`_withhold_candidate`).

    * monitor: laws skipped because a declared root bracket did not hold exactly
      one distinct root (``RootSelectionUndefined``) ⇒ ``root_bracket_not_unique``;
      a root found undefined by the post-budget probe ⇒
      ``root_undefined_found_by_budget_probe``;
    * gate: any :func:`_gate_reasons` ⇒ ``candidate_withheld``; a pass-like or
      neutral verdict becomes REQUIRED_CHECKS_INCOMPLETE unless a reason REFUTES
      the candidate (then the refutation verdict stands).
    """
    num = out.numerical
    skips = list(getattr(num, "law_skips", None) or ())
    for item in skips:
        if item.get("exception") == "RootSelectionUndefined":
            _guard_event(out, "root_bracket_not_unique",
                         f"[{item.get('law')}] {item.get('reason', '')}")
    for warning in (getattr(out.tangent, "warnings", None) or ()):
        if "RootSelectionUndefined" in str(warning):
            _guard_event(out, "root_bracket_not_unique", f"(tangent check) {warning}")
    if any("root-definedness probe" in str(s.get("reason", "")) for s in skips):
        _guard_event(out, "root_undefined_found_by_budget_probe",
                     "the full target evaluation exhausted its work limit and the "
                     "root-definedness probe found a root that is undefined at the law")
    if out.candidate_node is None:
        out.eif_established = False
        return
    reasons = _gate_reasons(out, spec)
    if reasons:
        refuted = bool(_REFUTING_REASONS.intersection(reasons))
        if out.verdict in _GATE_REPLACEABLE and not refuted:
            out.verdict = Verdict.REQUIRED_CHECKS_INCOMPLETE
        out.candidate_withheld = {
            "status": "WITHHELD", "reason_codes": reasons,
            "candidate_sha256": out.candidate_sha,
            **({"projection_applied": True, "derived_candidate_ir_sha256":
                out.contract_binding.get("derived_candidate_ir_sha256")}
               if out.projected_from_ir else {}),
            "reason": ("No candidate is released: required mathematical checks did not "
                       "establish an answer. Inspect the preserved verification "
                       "diagnostics; an incomplete check is not a mathematical "
                       "refutation, a non-identification or a claim that no EIF exists."
                       if not refuted else
                       "No candidate is released: a required check refuted it (see the "
                       "verdict and the preserved verification diagnostics)."),
        }
        _guard_event(out, "candidate_withheld", ", ".join(reasons))
    out.eif_established = not reasons and out.verdict not in _NOT_EIF_VERDICTS


class _WithheldProjection:
    """The PUBLIC view of a withheld run's projection: what was done -- the
    reason, dimension, blocks, obligations, and whether a closed form existed
    (``available``; ``ok`` reports the same) -- with no IR of the projected or
    unprojected candidate. Duck-compatible with :class:`SymbolicProjection` and
    :class:`autoeif.policy_projection.PolicyProjection` where results are read;
    the original object is kept only in the private registry."""

    node = None
    det = None
    unprojected_ir = ""
    basis: tuple = ()
    rhs: tuple = ()
    coeffs: tuple = ()
    block_nodes: tuple = ()
    gram: list = []

    def __init__(self, original: Any):
        self.reason = getattr(original, "reason", "")
        self.dimension = getattr(original, "dimension", 0)
        self.coords = tuple(getattr(original, "coords", ()) or ())
        self.factor_blocks = tuple(getattr(original, "factor_blocks", ()) or ())
        self.dropped_factors = tuple(getattr(original, "dropped_factors", ()) or ())
        self.obligations = tuple(getattr(original, "obligations", ()) or ())
        self.available = bool(getattr(original, "ok", False))
        self.withheld = True
        self._record = dict(original.to_dict())

    @property
    def ok(self) -> bool:
        return self.available

    def to_dict(self) -> dict:
        return {**self._record, "available": self.available, "withheld": True}


def _guard_unreleased_candidate(out: "PipelineResult") -> None:
    """A candidate that never reached the gate is never released either.

    Early returns of :func:`_run_checked` (an unsupported construct in the
    candidate or derivative, an unsupported raw replay) carry a candidate that no
    check examined. Any result that is not established and still holds a
    candidate is withheld here, keeping its (non-pass) verdict.
    """
    if out.candidate_withheld or out.eif_established:
        return
    if out.candidate_node is None and out.candidate_sympy is None:
        return
    reasons = (["NUMERICAL_NOT_RUN"] if out.numerical is None
               else (_gate_reasons(out, out.spec) or ["NOT_ESTABLISHED"]))
    out.candidate_withheld = {
        "status": "WITHHELD", "reason_codes": reasons,
        "candidate_sha256": out.candidate_sha,
        "reason": ("No candidate is released: required mathematical checks did not "
                   "establish an answer (the run ended before they ran)."),
    }
    _guard_event(out, "candidate_withheld", ", ".join(reasons))


def _withhold_candidate(out: "PipelineResult") -> None:
    """Remove every answer-usable payload of a withheld candidate (end of :func:`run`).

    Done last, after the checked candidate's open conditions were collected, so
    the records still describe the candidate that was checked. Kept: the verdict,
    every check record, the candidate hash (``candidate_sha`` and
    ``candidate_withheld["candidate_sha256"]``), ``contract_binding`` and the
    compiled derivative's hash. Removed: node, SymPy, LaTeX, canonical IR, raw
    replay, symbolic form, statistical presentation, the pre-projection
    expression, the projection's IR, the compiled derivative's IR (on a
    nonparametric model it is the candidate's formula), route hypotheses stated
    on the candidate, any prepared proof task (whose statement renders the
    candidate), and guard details that could quote it. The node, derivative,
    SymPy form and projection survive only in the private registry.
    """
    if not out.candidate_withheld:
        return
    if out.candidate_node is not None:
        _private_set(out, "check_payload", (out.candidate_node, out.raw_candidate_replay))
    if out.candidate_sympy is not None:
        # The derivation's own SymPy form (not reconstructible exactly from the
        # IR), kept privately for diagnosis like the node.
        _private_set(out, "candidate_sympy", out.candidate_sympy)
    if out.derivative_node is not None or out.derivative_ir:
        # The compiled derivative's representer can BE the candidate's formula
        # (nonparametric model), so it would re-publish it: keep only its hash.
        _private_set(out, "derivative", (out.derivative_node, out.derivative_ir))
        out.derivative_node = None
        out.derivative_ir = ""
    if out.projection is not None and not isinstance(out.projection, _WithheldProjection):
        # The projection's node IS the (projected) candidate.
        _private_set(out, "projection", out.projection)
        setattr(out, "projection", _WithheldProjection(out.projection))
    out.candidate_node = None
    out.candidate_sympy = None
    out.candidate_latex = ""
    out.candidate_ir = ""
    out.raw_candidate_replay = ""
    out.raw_symbolic_form = ""
    out.statistical_presentation = {}
    out.projected_from_ir = ""
    out.proof_task = None
    # Conditions collected FROM the checked candidate quote its denominators.
    out.open_conditions = [
        {**condition, "statement": "[withheld: derived from the withheld candidate]"}
        if isinstance(condition, dict) and condition.get("origin") == "checked_candidate"
        else condition for condition in out.open_conditions]
    # Hypotheses a proof route stated ON the candidate ("For this estimand
    # h(O) = ...") would republish it; one marker line replaces them.
    route_lines = _private_get(out, "route_assumptions") or ()
    if route_lines:
        marker = "[withheld: route hypotheses stated on the withheld candidate]"
        kept, marked = [], False
        for line in out.assumptions:
            if line in route_lines:
                if not marked:
                    kept.append(marker)
                    marked = True
                continue
            kept.append(line)
        out.assumptions = tuple(kept)
    # guard details can quote exception text (which can carry candidate
    # terms); on a withheld run only the event names and reason codes stay.
    details = out.output_gate.get("details")
    if details:
        out.output_gate["details"] = [
            {"event": item.get("event"),
             "detail": (item.get("detail") if item.get("event") == "candidate_withheld"
                        else "[withheld run: detail redacted]")}
            for item in details]
        out.warnings = [
            (line.split(" -- ", 1)[0] if line.startswith("OUTPUT_GATE: ")
             and not line.startswith("OUTPUT_GATE: candidate_withheld") else line)
            for line in out.warnings]
    _discard_or_publish_certificate(out)


def _stage_certificate_path(out: "PipelineResult", public_path: Path) -> Path:
    """Where the Lean certificate is generated -- a private directory.

    The runner writes the certificate (and its phase log and audit workspace)
    BEFORE any adjudication, so it is generated outside the published
    ``artifact_dir`` and moved there only once the run is known to release its
    candidate (:func:`_discard_or_publish_certificate`).
    """
    import tempfile

    private = Path(tempfile.mkdtemp(prefix="autoeif-certificate-"))
    _staged_dirs().append(private)
    _private_set(out, "certificate_staging", (private, Path(public_path)))
    return private / Path(public_path).name


@contextmanager
def _certificate_publication_deferred():
    """Inside this block a finished :func:`run` keeps its certificate staged.

    Used by :mod:`autoeif.target_derivative_request` only: a run whose result
    may be discarded in favour of the default pipeline's must not write into
    the published ``artifact_dir`` first. The caller then either publishes it
    (:func:`_discard_or_publish_certificate` with ``deferred=True``) or drops
    it (:func:`_drop_staged_certificate`). Thread-local, like the staging list.
    """
    previous = getattr(_STAGING, "deferred", False)
    _STAGING.deferred = True
    try:
        yield
    finally:
        _STAGING.deferred = previous


def _drop_staged_certificate(out: "PipelineResult") -> None:
    """Remove a still-staged certificate without publishing anything."""
    staging = _private_get(out, "certificate_staging")
    if not staging:
        return
    _private_set(out, "certificate_staging", None)
    _remove_private_dir(staging[0])


def _discard_or_publish_certificate(out: "PipelineResult", *, deferred: bool = False) -> None:
    """Publish a staged certificate into ``artifact_dir`` iff the candidate is
    released; for a withheld run delete it (its ``certificate_sha256`` stays).

    Does nothing while :func:`_certificate_publication_deferred` is active,
    unless the caller that deferred it passes ``deferred=True``."""
    import shutil

    if getattr(_STAGING, "deferred", False) and not deferred:
        return
    staging = _private_get(out, "certificate_staging")
    if not staging:
        return
    private, public_path = staging
    _private_set(out, "certificate_staging", None)
    formal = out.formal
    # The runner's phase log keeps rewriting ``<certificate>.phases.json`` as
    # phases land; point it away from the private directory BEFORE copying and
    # removing it: at the published copy, or nowhere for a withheld run.
    phases_log = getattr(formal, "phase_seconds", None) if formal is not None else None
    if phases_log is not None and hasattr(phases_log, "_path"):
        phases_log._path = (Path(str(public_path) + ".phases.json") if not out.candidate_withheld
                            else Path(os.devnull))
    try:
        if out.candidate_withheld:
            staged = private / public_path.name
            if staged.exists():
                # Kept privately (never published) so the check record stays
                # inspectable, e.g. which candidate the kernel refused.
                _private_set(out, "certificate_source", staged.read_text(encoding="utf-8"))
            if formal is not None and hasattr(formal, "artifact_path"):
                formal.artifact_path = ""
            return
        staged = private / public_path.name
        if staged.exists():
            public_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(staged, public_path)
            phases = Path(str(staged) + ".phases.json")
            if phases.exists():
                shutil.copyfile(phases, Path(str(public_path) + ".phases.json"))
        if formal is not None:
            for name in ("artifact_path", "reason", "stderr", "stdout"):
                text = getattr(formal, name, None)
                if isinstance(text, str) and str(private) in text:
                    setattr(formal, name, text.replace(str(private), str(public_path.parent)))
    finally:
        _remove_private_dir(private)


def shift_symbol(spec: ProblemSpec) -> "sp.Symbol | None":
    """The symbol the shift δ is derived as, or ``None`` for δ = 0.

    The canonical IR lets only a DECLARED scalar parameter shift a law (a law
    translated by a literal is refused, :class:`autoeif.ir.RedrawLaw`), so δ is
    always a symbol in the derivation: the declared positive scalar when δ is
    symbolic, else a real symbol bound to the declared rational by the numerical
    layer. δ = 0 is no shift at all. The name is :meth:`ProblemSpec.shift_parameter`.
    """
    name = spec.shift_parameter()
    if name is None:
        return None
    if spec.estimand.params["delta_symbolic"]:
        return sp.Symbol(name, positive=True)
    return sp.Symbol(name, real=True)


def _build_shifted_policy(spec: ProblemSpec):
    """The continuous-shift policy target through the PRODUCTION builder.

    :func:`autoeif.policy_targets.continuous_shift_target`, the builder the DSL
    lift compares the DSL input against by lowering: a continuous outcome and
    treatment, a discrete covariate, the translation ``d(a, l) = a + δ``. δ = 0
    substitutes no shift, so the target is the plain mean E[Y] -- the reduction
    the shifted-policy tests check. The candidate keeps the regression and the joint density as
    the derivation's own atoms (``CondExp``/``EventCondExp`` and ``f_A_L``); the
    plug-in θ is the translated-law integral (``ModifiedMeasureIntegral``).
    """
    from .policy_targets import continuous_shift_target

    p = spec.estimand.params
    rvs = {name: RV(name, continuous=(name != p["covariate"]))
           for name in spec.model.observation}
    delta = shift_symbol(spec)
    target = continuous_shift_target(rvs[p["outcome"]], rvs[p["treatment"]],
                                     rvs[p["covariate"]],
                                     delta if delta is not None else sp.Integer(0))
    res = _derive(Estimand(target))
    return res.raw, set(), ({delta.name} if delta is not None else set()), res


def _build_stochastic_dose(spec: ProblemSpec):
    """The stochastic-dose target through the PRODUCTION builder.

    :func:`autoeif.policy_targets.stochastic_dose_target`, the builder the DSL lift
    compares the DSL input against by lowering: a continuous outcome and
    treatment, a discrete covariate, the treatment redrawn from its own marginal
    density ϖ, which is a functional of the same law. The derivation's three
    structured atoms (``T_L``, ``T_A`` and ψ) are then written as the integrals
    they denote (:func:`autoeif.policy_targets.stochastic_dose_integral_spellings`),
    the spelling the canonical IR encodes as ``ModifiedMeasureIntegral`` -- licensed
    by the derivation's own density bindings, which must record ϖ and p as the
    marginals of the one perturbed joint density (a frozen ϖ raises). The
    candidate keeps the joint density, the two marginal densities and the
    regression as the derivation's own atoms.
    """
    from .policy_targets import stochastic_dose_integral_spellings, stochastic_dose_target

    p = spec.estimand.params
    rvs = {name: RV(name, continuous=(name != p["covariate"]))
           for name in spec.model.observation}
    target = stochastic_dose_target(rvs[p["outcome"]], rvs[p["treatment"]],
                                    rvs[p["covariate"]])
    res = _derive(Estimand(target))
    raw, _rules = stochastic_dose_integral_spellings(
        res.raw, getattr(res, "density_bindings", {}), p["outcome"], p["treatment"],
        p["covariate"])
    return raw, set(), set(), res


def _build_policy_value(spec: ProblemSpec):
    """The trajectory policy-value target through the PRODUCTION builder.

    :func:`autoeif.policy_targets.trajectory_policy_value_target`, the builder the
    MDP add-on uses for the same functional and the one the DSL lift compares the
    DSL input against by lowering. The coordinates are registered in
    trajectory order -- the joint density's argument order, which the derivation
    reads positionally (checked: :meth:`autoeif.mdp._coordinates.TrajectoryCoordinates
    .check_registry`) -- whatever order ``model.observation`` lists them in. The
    evaluation policy is declared :class:`~autoeif.dsl.Fixed` (known, external): it
    is admitted to the canonical IR as an atom, the derivation records
    ``fixed:<policy>``. Every generated marginal head is admitted only after its
    recorded density binding is checked to be what the estimand says: the marginal
    of the perturbed joint density over a history prefix -- (state), (state,
    action), and at two stages (s_0, a_0, s_1) and (s_0, a_0, s_1, a_1) -- with the
    rest integrated out.
    """
    from .density_binding import PARTIAL_MARGINAL, RV_MARGINAL
    from .dsl import Fixed
    from .mdp._coordinates import TrajectoryCoordinates
    from .policy_targets import trajectory_policy_value_target
    from .symbols import all_rvs

    p = spec.estimand.params
    stages = p["stages"]
    state_continuous = p["state_measure"] == "lebesgue"
    S_list, A_list = [], []
    for s_name, a_name, _r in stages:
        S_list.append(RV(s_name, continuous=state_continuous))
        A_list.append(RV(a_name, continuous=False))
    R = RV(stages[-1][2], continuous=True)
    coords = TrajectoryCoordinates.from_lists(S_list, A_list, R)
    coords.check_registry([r.name for r in all_rvs()])
    Fixed(p["policy"], arity=2,
          description="known evaluation policy π^e(a | s), argument order (action, state)")
    policy = sp.Function(p["policy"])
    res = _derive(Estimand(trajectory_policy_value_target(
        tuple(zip(S_list, A_list)), R, policy)))

    bindings = getattr(res, "density_bindings", None) or {}
    order = [rv.name for rv in coords.all_coordinates()]
    modality = {rv.name: ("continuous" if rv.continuous else "discrete")
                for rv in coords.all_coordinates()}
    required = [order[:1], order[:2]]                 # f_<S0> and f_<S0>_<A0>
    for head, b in sorted(bindings.items()):
        k = len(b.coordinates)
        expected = {"coordinates": tuple(order[:k]), "integrated_out": tuple(order[k:]),
                    "role": RV_MARGINAL if k == 1 else PARTIAL_MARGINAL,
                    "modality": tuple(modality[c] for c in order[:k])}
        actual = {"coordinates": tuple(b.coordinates),
                  "integrated_out": tuple(b.integrated_out), "role": b.role,
                  "modality": tuple(b.modality)}
        if not 1 <= k < len(order) or head != "f_" + "_".join(order[:k]) \
                or actual != expected or b.base != "f" or not b.perturbed:
            raise ValueError(f"the density head {head!r} does not denote what this estimand "
                             f"declares: expected the marginal of the perturbed joint "
                             f"density f over a history prefix of ({', '.join(order)}), "
                             f"recorded {actual}, base {b.base!r}, perturbed {b.perturbed}")
    for names in required:
        if "f_" + "_".join(names) not in bindings:
            raise ValueError(f"the derivation recorded no density binding for "
                             f"{'f_' + '_'.join(names)!r}; it recorded {sorted(bindings)}")
    return res.raw, {p["policy"]}, set(), res


def _discounted_gamma(spec: ProblemSpec) -> sp.Expr:
    p = spec.estimand.params
    if p["gamma_symbolic"]:
        return sp.Symbol(p["gamma_name"], real=True)
    g = p["gamma"]
    return sp.Rational(g.numerator, g.denominator)


def _build_discounted_value(spec: ProblemSpec):
    """The discounted policy-value target through the PRODUCTION builder's estimand class.

    :class:`autoeif.fixed_point.DiscountedValueEstimand`, the object
    :func:`autoeif.infinite_horizon_dr_ope_model` builds: the coordinates are
    registered in the transition's order (the joint density's argument order),
    ``π_e`` and ``ν0`` are declared :class:`~autoeif.dsl.Fixed`, and the derivation
    goes through the Bellman fixed point (:mod:`autoeif.fixed_point`). Every name the
    candidate or the compiled derivative uses is admitted to the canonical IR only
    after its recorded binding is checked against the spec: the generated (state,
    action) marginal head against the density-binding table, and ``q, v, d_e, d_S,
    w, eta`` against the fixed-point table (role, arguments, and the discount,
    policy, initial law, reward, coordinates and normalisation they were built from).
    """
    from .density_binding import PARTIAL_MARGINAL
    from .dsl import Fixed
    from .fixed_point import DiscountedValueEstimand

    p = spec.estimand.params
    cont = p["state_measure"] == "lebesgue"
    S = RV(p["state"], continuous=cont)
    A = RV(p["action"], continuous=False)
    R = RV(p["reward"], continuous=True)
    Sn = RV(p["next_state"], continuous=cont)
    Fixed(p["policy"], arity=2,
          description="known evaluation policy π_e(a | s), argument order (action, state)")
    Fixed(p["initial_law"], arity=1,
          description="known initial-state law ν0 = p^(0)_{π_e}(s) of the evaluation policy")
    g = _discounted_gamma(spec)
    est = DiscountedValueEstimand(
        state=S, action=A, next_state=Sn, reward=R.symbol(),
        policy=sp.Function(p["policy"]), initial_law=sp.Function(p["initial_law"]),
        gamma=g, gamma_declared_in_unit_interval=bool(p["gamma_symbolic"]))
    res = _derive(est)
    heads = spec.discounted_heads()

    # The one generated density head: the (state, action) marginal of the joint.
    bindings = getattr(res, "density_bindings", None) or {}
    expected = {"coordinates": (p["state"], p["action"]),
                "integrated_out": (p["reward"], p["next_state"]),
                "role": PARTIAL_MARGINAL,
                "modality": ("continuous" if cont else "discrete", "discrete")}
    if set(bindings) != {heads["f_sa"]}:
        raise ValueError(f"the derivation recorded the density heads {sorted(bindings)}; "
                         f"exactly {heads['f_sa']!r} (the ({p['state']}, {p['action']}) "
                         f"marginal of the joint density) is expected")
    b = bindings[heads["f_sa"]]
    actual = {"coordinates": tuple(b.coordinates), "integrated_out": tuple(b.integrated_out),
              "role": b.role, "modality": tuple(b.modality)}
    if actual != expected or b.base != "f" or not b.perturbed:
        raise ValueError(f"the density head {heads['f_sa']!r} does not denote what this "
                         f"estimand declares: expected {expected}, recorded {actual}")

    # The fixed-point names: role, arguments, and what they were built from.
    fpb = getattr(res, "fixed_point_bindings", None) or {}
    gamma_zero = (not p["gamma_symbolic"]) and p["gamma"] == 0
    roles = ({"eta": "action_ratio"} if gamma_zero else
             {"q": "value_q", "v": "value_v", "d_e": "occupancy_sa",
              "d_S": "occupancy_state", "w": "occupancy_ratio", "eta": "action_ratio"})
    args = {"q": (p["state"], p["action"]), "v": (p["state"],),
            "d_e": (p["state"], p["action"]), "d_S": (p["state"],), "w": (p["state"],),
            "eta": (p["state"], p["action"])}
    record = {"action": p["action"], "gamma": str(g), "initial_law": p["initial_law"],
              "joint_marginal": heads["f_sa"], "next_state": p["next_state"],
              "normalisation": str(1 - g), "policy": p["policy"],
              "reward": sp.srepr(R.symbol()), "state": p["state"]}
    want_names = {heads[k]: (role, args[k]) for k, role in roles.items()}
    got_names = {n: (fb.role, tuple(fb.arguments)) for n, fb in fpb.items()}
    if got_names != want_names:
        raise ValueError(f"the fixed-point derivation recorded {got_names}; this estimand "
                         f"declares {want_names}")
    for name, fb in fpb.items():
        if dict(fb.record) != record:
            raise ValueError(f"the fixed-point name {name!r} was built from "
                             f"{dict(fb.record)}, not from this estimand's {record}")
    nuis = {p["policy"], p["initial_law"]} | set(want_names)
    params = {p["gamma_name"]} if p["gamma_symbolic"] else set()
    return res.raw, nuis, params, res


def _build_cox_score_root(spec: ProblemSpec):
    """The Cox score-root target through the PRODUCTION builder.

    :func:`autoeif.survival_targets.cox_score_root_target` -- the Cox score with
    parameterised risk-set nuisances, through ``ImplicitEstimand`` -- then the
    derivation's held atoms named by their definitions
    (:func:`autoeif.survival_targets.close_cox_score_root`): the risk-set
    compensator ``κ`` and ``S2``. The candidate is on the ``w = e^β`` scale -- the
    HAZARD-RATIO scale, whose influence function is ``w · φ_β`` -- unless the spec asks
    for the ``"log"`` scale: then the target is ``β = log w`` and the candidate is the
    delta method's ``φ_w / w`` (:func:`autoeif.survival_targets.log_scale_candidate`),
    which no longer mentions ``w`` (the Jacobian becomes the information).
    """
    from .survival_targets import (
        COX_NUISANCES,
        close_cox_score_root,
        cox_score_root_target,
        log_scale_candidate,
    )

    p = spec.estimand.params
    rvs = {name: RV(name, continuous=False) for name in spec.model.observation}
    T, D, X = rvs[p["time"]], rvs[p["event"]], rvs[p["covariate"]]
    w = sp.Symbol(p["parameter"], positive=True)
    target, registered = cox_score_root_target(T, D, X, w)
    res = _derive(target)
    closed = close_cox_score_root(res.raw, T, D, X, w, registered)
    if spec.estimand.scale == "log":
        return log_scale_candidate(closed, w), set(COX_NUISANCES), set(), res
    return closed, set(COX_NUISANCES), {w.name}, res


def _build_cox_ph_score_operator(spec: ProblemSpec):
    """The Cox score-operator target through the PRODUCTION builder.

    :func:`autoeif.survival_targets.cox_score_operator_target` -- the
    ``cox_ph_model`` with the role names, the risk-set moments registered by their
    definitions -- derived through the score-operator route, which composes the
    four operator equations of van der Vaart §25.12. The output is written in the
    RV symbols, which here ARE the observation's coordinates, so they are starred
    (:func:`autoeif.survival_targets.cox_score_operator_observation`). This route
    lowers nothing, so its dependency record is read off the returned expression
    (:func:`autoeif.survival_targets.cox_score_operator_provenance`).
    """
    from .survival_targets import (
        COX_OPERATOR_NUISANCES,
        cox_score_operator_observation,
        cox_score_operator_provenance,
        cox_score_operator_target,
    )

    p = spec.estimand.params
    cm, _registered = cox_score_operator_target(p["time"], p["event"], p["covariate"],
                                                p["parameter"])
    res = _derive(cm.estimand)
    raw = cox_score_operator_observation(res.raw, cm)
    if getattr(res, "provenance", None) is None:
        res.provenance = cox_score_operator_provenance(res.raw)
    return raw, set(COX_OPERATOR_NUISANCES), {p["parameter"]}, res


def _registered_measures(spec: ProblemSpec) -> tuple:
    """The registered measures a kind's candidate integrates against: the Cox
    baseline hazard for the score-operator kind, none for every other kind."""
    if spec.estimand.kind == "cox_ph_score_operator":
        from .survival_targets import COX_OPERATOR_MEASURE

        return (COX_OPERATOR_MEASURE,)
    return ()


def _build_incremental_propensity(spec: ProblemSpec):
    """The incremental-propensity DSL target, then the binary-treatment identities.

    The target is exactly the DSL target: ``E_X[μ₁ q₁ + μ₀ q₀]`` with the
    public ``IncrementalPropensityShift`` sugar and ``π = E[A | X]``, so the
    DSL→typed lift can compare lowerings. The derivation returns a rational
    function in the generated density heads ``f_{A,X}(a, x)`` and ``f_X(x)``
    and the indicators ``δ(a, A*)``. For a BINARY treatment (the kind's stated
    setting) ``f_{A,X}(1, x) = π(x) f_X(x)``, ``f_{A,X}(0, x) = (1 − π(x)) f_X(x)``
    and ``1{A* = 1} = A*``, ``1{A* = 0} = 1 − A*``; after them the common factors
    cancel and only ``D = δπ + 1 − π`` is left in the denominators -- the form
    that is defined at every ``π ∈ [0, 1]``, as the parameter is. The heads are
    found by their recorded MEANING (``density_bindings``), never by name.

    The plug-in survives as recognised expectations. Their combination is
    replaced by ``psi_plug`` only after checking it is ``k · E[m_δ]`` with
    ``k`` free of the integration variable.
    """
    from .dsl import IncrementalPropensityShift

    p = spec.estimand.params
    out_name, trt_name, cov_name = p["outcome"], p["treatment"], p["covariate"]
    rvs = {name: RV(name, continuous=(name != trt_name)) for name in spec.model.observation}
    Y, A, X = rvs[out_name], rvs[trt_name], rvs[cov_name]
    a_s, xs = A.symbol(), X.symbol()
    if p["delta_symbolic"]:
        d = sp.Symbol(p["delta"], positive=True)
        params = {p["delta"]}
    else:
        d = sp.Rational(p["delta"].numerator, p["delta"].denominator)
        params = set()
    pi = Nuisance("pi", E(A | xs))
    mu1 = Nuisance("mu1", E(Y | (sp.Eq(a_s, 1), xs)))
    mu0 = Nuisance("mu0", E(Y | (sp.Eq(a_s, 0), xs)))
    q1 = IncrementalPropensityShift(propensity=pi(xs), delta=d, level=1)
    q0 = IncrementalPropensityShift(propensity=pi(xs), delta=d, level=0)
    estimand = Estimand(E(mu1(xs) * q1 + mu0(xs) * q0, over=(X,)))
    res = _derive(estimand, nuisances=[pi, mu1, mu0])
    raw = binary_treatment_identities(res.raw, getattr(res, "density_bindings", {}),
                                      trt_name, cov_name, pi)
    raw = incremental_plug_in(raw, d, pi, mu1, mu0, xs)
    return raw, {"pi", "mu1", "mu0"}, params | {"psi_plug"}, res


def _build_incremental_propensity_longitudinal(spec: ProblemSpec):
    """The two-stage incremental-propensity target through the PRODUCTION builder,
    then the definitional closure.

    The coordinates are registered in trajectory order ``X₁, A₁, X₂, A₂, Y``
    (the density heads' argument order follows registration), the target is
    :func:`autoeif.policy_targets.two_stage_ipsi_target`, and the raw derivative
    is closed by :func:`close_incremental_two_stage` -- the same function the
    DSL lift applies to the DSL derivation.
    """
    from .policy_targets import two_stage_ipsi_target

    p = spec.estimand.params
    (c1, t1), (c2, t2) = p["stages"]
    order = (c1, t1, c2, t2, p["outcome"])
    if set(spec.model.observation) != set(order):
        raise ValueError(f"the model must observe exactly {list(order)}; it observes "
                         f"{list(spec.model.observation)}")
    rvs = {name: RV(name, continuous=name not in (t1, t2)) for name in order}
    if p["delta_symbolic"]:
        d = sp.Symbol(p["delta"], positive=True)
        params = {p["delta"]}
    else:
        d = sp.Rational(p["delta"].numerator, p["delta"].denominator)
        params = set()
    estimand, nuisances = two_stage_ipsi_target(
        rvs[p["outcome"]], ((rvs[c1], rvs[t1]), (rvs[c2], rvs[t2])), d)
    res = _derive(estimand, nuisances=nuisances)
    raw, _closure = close_incremental_two_stage(
        res.raw, getattr(res, "density_bindings", {}), estimand, nuisances, (t1, t2))
    return raw, {"pi1", "pi2", "mu", "m11", "m10"}, params | {"psi_plug"}, res


def close_incremental_two_stage(raw: sp.Expr, bindings, estimand, nuisances,
                                treatments, psi: Optional[sp.Symbol] = None):
    """``(closed, closure)``: the raw derivative in the registered nuisances.

    :func:`autoeif.conditional_closure.close_conditional_means` with the
    treatments declared binary and the estimand's own integrand as the target,
    then the binary split ``A₁ C₁ + (1 − A₁) C₀`` over the stage-one treatment
    so that each branch's denominators involve only that branch's cell. Raises
    ``ValueError`` if any atom is left unrecognised -- a partial closure is
    never returned as a candidate.
    """
    return close_sequential(raw, bindings, estimand, nuisances, binary=treatments,
                            split=treatments, linear_heads=("mu", "m11", "m10"), psi=psi)


def close_sequential(raw: sp.Expr, bindings, estimand, nuisances, *, binary, split,
                     linear_heads, psi: Optional[sp.Symbol] = None):
    """``(closed, closure)`` for a sequential target: the raw derivative named by
    the registered definitions (:func:`autoeif.conditional_closure
    .close_conditional_means`, the ``binary`` coordinates declared binary and the
    estimand's own integrand as the target), then the binary normal form over
    the ``split`` coordinates, collected in the regressions ``linear_heads``,
    the observed outcome and ψ. Raises ``ValueError`` if any atom is left
    unrecognised -- a partial closure is never returned as a candidate.
    """
    from .conditional_closure import close_conditional_means

    psi = psi if psi is not None else sp.Symbol("psi_plug", real=True)
    cr = close_conditional_means(raw, nuisances=nuisances, bindings=bindings,
                                 binary=binary, target=estimand.expr.target, psi=psi)
    if not cr.complete:
        raise ValueError(f"the closure left {len(cr.unrecognised)} atom(s) unrecognised: "
                         f"{cr.unrecognised[:4]}")
    stars = [next((s for s in cr.expr.free_symbols if s.name == f"{t}_star"), None)
             for t in split]
    binaries = {f"{b}_star" for b in binary}
    linear = [a for a in cr.expr.atoms(sp.Function) if type(a).__name__ in set(linear_heads)]
    linear += [s for s in cr.expr.free_symbols if s.name == psi.name or (
        s.name.endswith("_star") and s.name not in binaries and not any(
            s in f.args for f in cr.expr.atoms(sp.Function)))]
    closed = binary_normal_form(cr.expr, [s for s in stars if s is not None], linear)
    return closed, cr


def _build_mtp_longitudinal(spec: ProblemSpec):
    """The two-stage modified-treatment-policy target through the PRODUCTION builder
    (:func:`autoeif.policy_targets.two_stage_mtp_target`, i.e. the package's
    ``sequential_intervention_model``), then the definitional closure with every
    coordinate declared binary and the normal form over the two treatments."""
    from .policy_targets import two_stage_mtp_target

    p = spec.estimand.params
    (c1, t1), (c2, t2) = p["stages"]
    order = (c1, t1, c2, t2, p["outcome"])
    if set(spec.model.observation) != set(order):
        raise ValueError(f"the model must observe exactly {list(order)}; it observes "
                         f"{list(spec.model.observation)}")
    rvs = {name: RV(name, continuous=(name == p["outcome"])) for name in order}
    estimand, nuisances = two_stage_mtp_target(
        rvs[p["outcome"]], ((rvs[c1], rvs[t1]), (rvs[c2], rvs[t2])),
        [dict(tab) for tab in p["policy"]])
    res = _derive(estimand, nuisances=nuisances)
    raw, _closure = close_sequential(
        res.raw, getattr(res, "density_bindings", {}), estimand, nuisances,
        binary=(c1, t1, c2, t2), split=(t1, t2), linear_heads=("m_1", "m_2"))
    return raw, {"m_1", "m_2", "g_1", "g_2"}, {"psi_plug"}, res


def close_stochastic_mediation(raw: sp.Expr, bindings, Y, A, Z, W, eps,
                               psi: Optional[sp.Symbol] = None):
    """``(closed, closure)`` for the stochastic-mediation target: the raw
    derivative named by the source's definitions (:func:`autoeif.mediation_targets
    .mediation_definitions`) with ``A`` declared binary and the integrand of
    Díaz and Hejazi (2020), Theorem 1, as the target, then the binary normal form over ``A`` collected in the
    regressions, ``phi``, the observed outcome and ψ. Raises ``ValueError`` if
    any atom is left unrecognised."""
    from .conditional_closure import close_conditional_means
    from .mediation_targets import mediation_definitions, mediation_target_integrand

    psi = psi if psi is not None else sp.Symbol("psi_plug", real=True)
    a_name = A.name if hasattr(A, "name") else str(A)
    cr = close_conditional_means(raw, definitions=mediation_definitions(Y, A, Z, W),
                                 bindings=bindings, binary=(a_name,),
                                 target=mediation_target_integrand(Z, W, eps), psi=psi)
    if not cr.complete:
        raise ValueError(f"the closure left {len(cr.unrecognised)} atom(s) unrecognised: "
                         f"{cr.unrecognised[:4]}")
    y_name = Y.name if hasattr(Y, "name") else str(Y)
    star = next((s for s in cr.expr.free_symbols if s.name == f"{a_name}_star"), None)
    linear = [f for f in cr.expr.atoms(sp.Function) if type(f).__name__ in ("m", "phi")]
    linear += [s for s in cr.expr.free_symbols if s.name in (psi.name, f"{y_name}_star")]
    closed = binary_normal_form(cr.expr, [star] if star is not None else [], linear)
    return closed, cr


def _build_stochastic_mediation(spec: ProblemSpec):
    """The stochastic-mediation target through the PRODUCTION builder
    (:func:`autoeif.mediation_targets.stochastic_mediation_target`), the
    coordinates registered in the model's observation order (the joint density's
    argument order), then :func:`close_stochastic_mediation`."""
    from .mediation_targets import stochastic_mediation_target

    p = spec.estimand.params
    roles = (p["outcome"], p["treatment"], p["mediator"], p["covariate"])
    if set(spec.model.observation) != set(roles):
        raise ValueError(f"the model must observe exactly {list(roles)}; it observes "
                         f"{list(spec.model.observation)}")
    rvs = {name: RV(name, continuous=(name == p["outcome"])) for name in spec.model.observation}
    if p["epsilon_symbolic"]:
        eps = sp.Symbol(p["epsilon"], positive=True)
        params = {p["epsilon"]}
    else:
        eps = sp.Rational(p["epsilon"].numerator, p["epsilon"].denominator)
        params = set()
    Y, A, Z, W = (rvs[n] for n in roles)
    estimand = stochastic_mediation_target(Y, A, Z, W, eps)
    res = _derive(estimand, nuisances=None)
    raw, _closure = close_stochastic_mediation(
        res.raw, getattr(res, "density_bindings", {}), Y.symbol(), A.symbol(), Z.symbol(),
        W.symbol(), eps)
    return raw, {"m", "g", "e", "phi"}, params | {"psi_plug"}, res


def close_transported_mediation(raw: sp.Expr, bindings, S, W, A, Z, M, Y, a1=1, a0=0,
                                psi: Optional[sp.Symbol] = None):
    """``(closed, closure)`` for the transported mediation target: the raw
    derivative named by the source's definitions (:func:`autoeif.mediation_targets
    .transported_mediation_definitions`, θ^T named ``psi``) with ``S`` and ``A``
    declared binary, then the binary normal form over both, collected in the
    outcome-level atoms ``b, u, ubar, v``, the observed outcome and ψ. Raises
    ``ValueError`` if any atom (or the auxiliary ``P(A | S = 0)``, or an
    introduced marginal) is left unrecognised."""
    from .conditional_closure import close_conditional_means
    from .mediation_targets import transported_mediation_definitions

    psi = psi if psi is not None else sp.Symbol("psi_plug", real=True)

    def nm(x):
        return x.name if hasattr(x, "name") else str(x)
    defs = transported_mediation_definitions(S, W, A, Z, M, Y, a1, a0, theta=psi.name)
    cr = close_conditional_means(raw, definitions=defs, bindings=bindings,
                                 binary=(nm(S), nm(A)), psi=psi)
    if not cr.complete:
        raise ValueError(f"the closure left {len(cr.unrecognised)} atom(s) unrecognised: "
                         f"{cr.unrecognised[:4]}")
    stars = [next((x for x in cr.expr.free_symbols if x.name == f"{nm(c)}_star"), None)
             for c in (S, A)]
    linear = [f for f in cr.expr.atoms(sp.Function)
              if type(f).__name__ in ("b", "u", "ubar", "v", "vbar")]
    linear += [x for x in cr.expr.free_symbols if x.name in (psi.name, f"{nm(Y)}_star")]
    closed = binary_normal_form(cr.expr, [x for x in stars if x is not None], linear)
    return closed, cr


def _build_transported_mediation(spec: ProblemSpec):
    """The transported-mediation target through the PRODUCTION builder
    (:func:`autoeif.mediation_targets.transported_mediation_target`), the
    coordinates registered in the model's observation order (the joint
    density's argument order), then :func:`close_transported_mediation`."""
    from .mediation_targets import TRANSPORT_NUISANCES, transported_mediation_target

    p = spec.estimand.params
    roles = tuple(p[k] for k in ("population", "covariate", "treatment", "intermediate",
                                 "mediator", "outcome"))
    if set(spec.model.observation) != set(roles):
        raise ValueError(f"the model must observe exactly {list(roles)}; it observes "
                         f"{list(spec.model.observation)}")
    rvs = {name: RV(name, continuous=(name == p["outcome"])) for name in spec.model.observation}
    S, W, A, Z, M, Y = (rvs[n] for n in roles)
    estimand = transported_mediation_target(S, W, A, Z, M, Y, p["active"], p["control"])
    res = _derive(estimand, nuisances=None)
    raw, _closure = close_transported_mediation(
        res.raw, getattr(res, "density_bindings", {}), S.symbol(), W.symbol(), A.symbol(),
        Z.symbol(), M.symbol(), Y.symbol(), p["active"], p["control"])
    return raw, set(TRANSPORT_NUISANCES), {"psi_plug"}, res


def binary_normal_form(expr: sp.Expr, binaries, linear_atoms) -> sp.Expr:
    """``Σ_cells Π_b 1{b = v} · Σ_j c_j·atom_j``: the same function on the binary
    cube, laid out so each cell is small.

    For every assignment of the ``binaries`` to ``{0, 1}`` the cell is cancelled
    on its own, then COLLECTED in ``linear_atoms`` (the outcome-level atoms an
    influence function is linear in) with each coefficient factored. Raises
    ``ValueError`` if a cell is not linear in those atoms. Equal to ``expr``
    wherever the binaries are 0 or 1: both are multilinear in them (``expr``'s
    denominators do not involve them) and agree on every vertex.
    """
    import itertools

    atoms = list(dict.fromkeys(linear_atoms))
    cells = []
    for vals in itertools.product((1, 0), repeat=len(binaries)):
        sub = dict(zip(binaries, vals))
        c = sp.cancel(expr.subs(sub))
        num, den = sp.fraction(c)
        coll = sp.collect(sp.expand(num), atoms, evaluate=False)
        if any(k != 1 and k not in atoms for k in coll) or \
                any(v.has(*atoms) for v in coll.values() if atoms):
            raise ValueError("a binary cell of the closed derivative is not linear in "
                             f"{[str(a) for a in atoms]}")
        branch = sp.Add(*[sp.factor(v / den) * k for k, v in coll.items()])
        ind = sp.Mul(*[(b if v == 1 else 1 - b) for b, v in sub.items()])
        cells.append(ind * branch)
    return sp.Add(*cells)


def binary_treatment_identities(raw: sp.Expr, bindings, trt_name: str, cov_name: str,
                                pi) -> sp.Expr:
    """Apply the binary-treatment identities to ``raw`` (see the builder).

    ``pi`` is the propensity HEAD (a callable producing the atom). Shared with
    ``autoeif.lift.align_candidates``, which applies the same identities to
    the DSL derivation's own candidate, with the DSL's own heads.
    """
    bindings = dict(bindings or {})
    joint = [b for b in bindings.values()
             if set(b.coordinates) == {trt_name, cov_name} and not b.integrated_out == ()]
    joint = joint or [b for b in bindings.values()
                      if set(b.coordinates) == {trt_name, cov_name}]
    marg = [b for b in bindings.values() if tuple(b.coordinates) == (cov_name,)]
    if len(joint) != 1 or len(marg) != 1:
        raise ValueError(
            f"expected one joint ({trt_name}, {cov_name}) density head and one "
            f"{cov_name} marginal among the derivation's bindings; got "
            f"{sorted(bindings)}")
    jb, mb = joint[0], marg[0]
    f_x = next((type(f) for f in raw.atoms(sp.Function) if type(f).__name__ == mb.name), None)
    if f_x is None:
        f_x = sp.Function(mb.name)
    rep = {}
    for f in raw.atoms(sp.Function):
        if type(f).__name__ != jb.name:
            continue
        vals = dict(zip(jb.coordinates, f.args))
        level, x = vals[trt_name], vals[cov_name]
        if level == 1:
            rep[f] = pi(x) * f_x(x)
        elif level == 0:
            rep[f] = (1 - pi(x)) * f_x(x)
        else:
            raise ValueError(f"{jb.name} evaluated at treatment level {level}; "
                             f"the kind's treatment is binary")
    for k in raw.atoms(sp.KroneckerDelta):
        lvl, other = (k.args if k.args[0].is_number else k.args[::-1])
        if lvl == 1:
            rep[k] = other
        elif lvl == 0:
            rep[k] = 1 - other
    return sp.cancel(sp.together(raw.xreplace(rep)))


def incremental_plug_in(raw: sp.Expr, d, pi, mu1, mu0, xs) -> sp.Expr:
    """Replace the plug-in expectations by ``psi_plug`` -- only if they combine
    to ``k · E[m_δ]`` with ``k`` free of the integration variable ``xs``."""
    atoms = [n for n in sp.preorder_traversal(raw)
             if type(n).__name__ == "Expectation"
             and not any(s.name.endswith("_star") for s in n.free_symbols)]
    atoms = list(dict.fromkeys(atoms))
    if not atoms:
        return raw
    syms = [sp.Dummy(f"e{i}") for i in range(len(atoms))]
    lin = raw.xreplace(dict(zip(atoms, syms)))
    coeffs = [sp.cancel(sp.diff(lin, s)) for s in syms]
    if any(sp.cancel(sp.diff(c, t)) != 0 for c in coeffs for t in syms):
        raise ValueError("the plug-in expectations do not enter linearly")
    m_delta = (d * pi(xs) * mu1(xs) + (1 - pi(xs)) * mu0(xs)) / (d * pi(xs) + 1 - pi(xs))
    combo = sp.Add(*(c * atom.args[0] for c, atom in zip(coeffs, atoms)))
    k = sp.cancel(combo / m_delta)
    if xs in k.free_symbols:
        raise ValueError(
            "the plug-in expectations do not combine to a multiple of E[m_δ]; "
            "refusing to name them ψ")
    rest = sp.cancel(lin.xreplace({s: 0 for s in syms}))
    return sp.cancel(rest + k * sp.Symbol("psi_plug", real=True))

def _arm_levels(spec: ProblemSpec):
    """The treatment levels this estimand contrasts (one for an arm, two for ATE)."""
    p = spec.estimand.params
    return (p["levels"] if spec.estimand.kind in ("ate", "optimal_rule_value")
            else (p["level"],))


def _arm_nuisance_impls(spec: ProblemSpec) -> Dict[str, Any]:
    """True ``m_a``, ``pi_a`` and ``f_Z`` under the evaluation law, per arm."""
    p = spec.estimand.params
    out_name, trt_name, cov_name = p["outcome"], p["treatment"], p["covariate"]

    def _make(level):
        lvl = Fraction(level)

        def pi_a(z, *, law):
            zi, xi = law.coords.index(cov_name), law.coords.index(trt_name)
            den = sum((pr for pt, pr in zip(law.support, law.probs)
                       if pt[zi] == z), Fraction(0))
            if den == 0:
                return Fraction(0)
            num = sum((pr for pt, pr in zip(law.support, law.probs)
                       if pt[zi] == z and pt[xi] == lvl), Fraction(0))
            return num / den

        def m_a(z, *, law):
            zi, xi = law.coords.index(cov_name), law.coords.index(trt_name)
            yi = law.coords.index(out_name)
            den = sum((pr for pt, pr in zip(law.support, law.probs)
                       if pt[zi] == z and pt[xi] == lvl), Fraction(0))
            if den == 0:
                return Fraction(0)
            num = sum((pr * pt[yi] for pt, pr in zip(law.support, law.probs)
                       if pt[zi] == z and pt[xi] == lvl), Fraction(0))
            return num / den

        return pi_a, m_a

    out: Dict[str, Any] = {}
    for level in _arm_levels(spec):
        pi_a, m_a = _make(level)
        tag = _tag(level)
        out[f"pi{tag}"] = pi_a
        out[f"m{tag}"] = m_a

    def fZ(z, *, law):
        zi = law.coords.index(cov_name)
        return sum((pr for pt, pr in zip(law.support, law.probs) if pt[zi] == z),
                   Fraction(0))

    out["fZ"] = fZ
    return out


def _tag(level) -> str:
    """A nuisance-name suffix for a treatment level: `m1`, `m0`, `m1_2`."""
    if level.denominator == 1:
        return str(level.numerator).replace("-", "neg")
    return f"{level.numerator}_{level.denominator}".replace("-", "neg")


def _why_not_projected(out: "PipelineResult") -> str:
    """Why the EFFICIENT (projected) candidate was not substituted, case by case.

    The explanation depends on which of three situations occurred: no closed
    form is encoded, a closed form exists but was not substituted, or
    projection was not attempted.
    """
    if out.projection is not None and not out.projection.ok:
        return (
            "No closed-form projection onto this tangent space is encoded, so "
            "nothing exact could be substituted: " + out.projection.reason
        )
    if out.projection is not None and out.projection.ok:
        return (
            "A closed-form projection is available and is reported under "
            "'projection', but it was not substituted on this run."
        )
    return (
        "Projection was not attempted on this run — either the caller passed "
        "project_onto_tangent=False to see the diagnosis, or it supplied a "
        "candidate override, which is never silently projected because doing "
        "so could repair a deliberately introduced error before anything had a "
        "chance to detect it, or the estimand is a discounted policy value, whose "
        "fixed-point candidate is checked for membership and never replaced by a "
        "projection."
    )


def _adjudicate(out: PipelineResult) -> str:
    num = out.numerical
    formal_ok = out.formal is not None and out.formal.ok
    # FAIL-CLOSED: a kernel-accepted theorem whose derivative was not shown to be
    # the compiled one (refused binding, or none recorded although a route ran)
    # never becomes FORMALLY_VERIFIED. The verdict falls back to what the
    # independent numerical layers establish; the Lean result stays on record.
    _scope = out.proof_scope
    _binding = getattr(_scope, "retained_derivative_binding", "NOT_RECORDED")
    if formal_ok and out.route and _binding in ("REFUSED", "NOT_RECORDED"):
        out.warnings.append(
            "the Lean kernel accepted a theorem stated relative to a derivative that was "
            f"not shown to be the compiled one (retained-derivative binding: {_binding}); "
            "it is not reported as FORMALLY_VERIFIED")
        formal_ok = False
    cont = out.numerical_continuous
    cont_ok = cont is not None and cont.status == "PASS"
    # The discrete layer may decline for a STRUCTURAL reason — a functional
    # whose derivative carries a marginal density has no identity to test on a
    # finitely supported law. That is neither a pass nor an error; the
    # continuous layer then stands alone, and only its PASS counts as
    # independent corroboration.
    # A target work/precision shortfall (`incomplete_check`) is NOT the
    # structural decline below: the identity was never tested, so no other
    # layer's PASS may stand in for it.
    num_incomplete = bool(num is not None and getattr(num, "incomplete_check", ""))
    num_unsupported = num is not None and num.status == "UNSUPPORTED" and not num_incomplete
    num_ok = (num is not None and num.ok) or (num_unsupported and cont_ok)
    if num_unsupported and num is not None:
        out.warnings.append(
            "the discrete (exact) numerical layer is inapplicable to this "
            f"estimand: {num.reason} "
            + ("The continuous layer is therefore the only independent "
               "falsification of the compiled derivative."
               if cont_ok else
               "The continuous layer did not establish a PASS either, so the "
               "candidate has NOT been independently corroborated.")
        )
    # On a restricted model the numerical layers test the derivative identity; only
    # membership in T makes the candidate the EFFICIENT influence function. When no
    # law could evaluate membership, a numerical pass establishes the first and not
    # the second, so it is not adjudicated as a pass: zero membership checks never
    # reach NUMERICALLY_VERIFIED_ONLY. An ERROR membership is treated the same
    # way:
    tan = out.tangent
    if tan is not None and not tan.is_full and tan.membership in ("NOT_CHECKED", "ERROR"):
        # ERROR (the candidate could not be evaluated on a law) establishes no more
        # than NOT_CHECKED does.
        num_ok = False
        out.warnings.append(
            "membership of the candidate in the restricted model's tangent space "
            + ("could not be checked on any law" if tan.membership == "NOT_CHECKED"
               else "could not be evaluated (the candidate failed on a reference law)")
            + ", so the numerical layers do not establish efficiency (they test the "
            "derivative identity only); a numerical pass is therefore not reported as "
            "NUMERICALLY_VERIFIED_ONLY")

    # The continuous layer is a genuine refutation attempt, so a FAIL there is
    # a FAIL — it is not outranked by the discrete layer passing. Its softer
    # statuses are recorded as warnings instead: UNSTABLE and NUMERICAL_ERROR
    # say the *integration* could not be trusted, which is a statement about
    # the verifier, not about the candidate, and UNSUPPORTED says it never ran.
    if cont is not None and cont.status == "FAIL":
        if formal_ok:
            return Verdict.INCONSISTENT_VERIFICATION_RESULTS
        out.warnings.append(
            "continuous numerical verification FAILED: " +
            "; ".join(cont.failures[:2])
        )
        return Verdict.NUMERICAL_VERIFICATION_FAILED
    if cont is not None and cont.status in ("UNSTABLE", "NUMERICAL_ERROR",
                                            "INVALID_PATH"):
        out.warnings.append(
            f"continuous numerical verification was inconclusive "
            f"({cont.status}): {cont.reason or '; '.join(cont.failures[:1])}. "
            f"This bounds what the continuous layer established, not the "
            f"discrete layer or the Lean certificate."
        )
    elif cont is not None and cont.status == "UNSUPPORTED":
        out.warnings.append(
            f"continuous numerical verification not attempted: {cont.reason}"
        )

    # A disagreement is a system fault, never resolved in favour of the nicer
    # answer: if Lean proves it, a numerical FAIL means the verifier, the law,
    # or the estimand semantics is wrong, and that must be investigated.
    if formal_ok and out.numerical is not None and out.numerical.status == "FAIL":
        return Verdict.INCONSISTENT_VERIFICATION_RESULTS

    # An ERROR means the independent check never actually ran. A Lean proof on
    # its own is a real theorem, but the pipeline's contract is that every
    # certified candidate has ALSO been independently stress-tested — otherwise
    # a translation bug between the IR and the numerical layer could hide here
    # unnoticed. So an uncorroborated proof is escalated rather than reported as
    # a clean FORMALLY_VERIFIED.
    #
    # Output gate: an uncorroborated certificate is INCOMPLETE, not a
    # contradiction. Nothing here contradicts the proof -- the falsifier simply
    # did not complete -- so the run falls through and the output gate reports
    # REQUIRED_CHECKS_INCOMPLETE with the numerical reason code.
    # INCONSISTENT_VERIFICATION_RESULTS stays reserved for genuine contradictions
    # (a numerical or continuous FAIL, non-membership, violated projection laws).
    if formal_ok and num is not None and (
            num.status == "ERROR" or num_incomplete or (num_unsupported and not cont_ok)):
        out.warnings.append(
            f"numerical verifier could not run ({num.reason}); the Lean "
            "certificate is real but uncorroborated, so no answer is released")

    # A candidate outside the declared tangent space is an influence function
    # but NOT the efficient one, which is what the report claims it is. That is
    # a failure of the same kind as a numerical refutation, and it is escalated
    # to an inconsistency if Lean also passed.
    #
    # GUARDED ON THE NUMERICAL LAYER NOT HAVING REFUTED IT. This verdict asserts
    # that the derivative identity DOES hold and only efficiency fails (see the
    # docstring of CANDIDATE_NOT_EFFICIENT_FOR_MODEL), so it must not be
    # applied to a candidate the numerical layer has refuted. Falling through
    # leaves the NUMERICAL_VERIFICATION_FAILED return, and the `formal_ok ∧
    # numerical FAIL → INCONSISTENT` check above still fires first.
    _num_failed = out.numerical is not None and out.numerical.status == "FAIL"
    if (out.tangent is not None
            and out.tangent.membership == "NOT_IN_TANGENT"
            and not _num_failed):
        if formal_ok:
            # Lean certified it as THE efficient influence function while the
            # projection says it is outside T. One of the two is wrong and the
            # disagreement is never resolved in favour of the nicer answer.
            return Verdict.INCONSISTENT_VERIFICATION_RESULTS
        out.warnings.append(
            "the derived candidate was not refuted by the numerical layers, but "
            "it does not lie in the declared tangent space, so it is not the "
            "EFFICIENT influence function for this model. " + _why_not_projected(out)
        )
        out.warnings.extend(out.tangent.failures[:1])
        return Verdict.CANDIDATE_NOT_EFFICIENT_FOR_MODEL
    if out.tangent is not None and out.tangent.projection_laws == "VIOLATED":
        out.warnings.append(
            "the compiled tangent space does not satisfy the projection laws; "
            "the model compiler is wrong, not the candidate: "
            + "; ".join(out.tangent.failures[:1])
        )
        return Verdict.INCONSISTENT_VERIFICATION_RESULTS

    if out.numerical is not None and out.numerical.status == "FAIL":
        return Verdict.NUMERICAL_VERIFICATION_FAILED
    if num is not None and num.status == "ERROR":
        out.warnings.append(f"numerical verifier error: {num.reason}")

    if formal_ok:
        return Verdict.FORMALLY_VERIFIED

    # A run that never finished is separated from a run that was refused,
    # BEFORE the rejection and environment branches. Runners report
    # interruption as UNAVAILABLE, PROOF_FAILED or REJECTED.
    # The diagnostic distinguishes interruption from missing dependencies.
    # Nothing here promotes anything: the verdict
    # below is not a pass, carries a non-zero exit, and still keeps
    # FORMALLY_VERIFIED out of reach.
    _nc_reason, _nc_detail = classify_incomplete_formal_run(out.formal)
    if _nc_reason:
        out.formal_not_completed_reason = _nc_reason
        out.formal_not_completed_detail = _nc_detail
        out.warnings.append(
            f"THE LEAN RUN DID NOT COMPLETE ({_nc_reason}). Nothing was "
            f"established in either direction: this is not a rejection of the "
            f"candidate and must not be read as one, and it is not a pass. "
            f"Inspect process or scheduler diagnostics before re-running "
            f"with suitable resources. What stopped it: "
            f"{_nc_detail.strip() or '(not recorded)'}"
        )
        return Verdict.FORMAL_VERIFICATION_NOT_COMPLETED

    if out.formal is not None and out.formal.status in ("PROOF_FAILED", "REJECTED"):
        return Verdict.FORMAL_PROOF_FAILED
    if out.formal is not None and out.formal.status == "UNAVAILABLE":
        # A DEPENDENCY THIS HOST CANNOT SUPPLY IS NAMED AS SUCH.
        #
        # "Lean unavailable" is true of a host with no toolchain and misleading
        # of this one: the toolchain is fine, the pinned library module the
        # route's statement is built from is not there. Saying which
        # matters: otherwise the report tells the reader the mathematics did
        # not check.
        missing = list(getattr(out.formal, "missing_modules", ()) or ())
        if missing:
            # The full remedy is on the Reason line beside the status; the
            # warning names the modules and says how to read the result, and
            # does not reprint the search path a second time.
            out.warnings.append(
                f"THE CERTIFICATE WAS NEVER COMPILED. A pinned StatLean "
                f"dependency is not usable on this host, so Lean was not "
                f"invoked and nothing was established in either direction: "
                f"this is not a rejection of the candidate and must not be "
                f"read as one. Missing: {', '.join(missing)}. See the Reason "
                f"beside the formal status for how to supply them.")
        else:
            out.warnings.append(f"Lean unavailable: {out.formal.reason}")
        return (Verdict.NUMERICALLY_VERIFIED_ONLY if num_ok
                else Verdict.FORMAL_VERIFICATION_UNSUPPORTED)
    if num_ok:
        return Verdict.NUMERICALLY_VERIFIED_ONLY
    return Verdict.FORMAL_VERIFICATION_UNSUPPORTED


# ---------------------------------------------------------------------------
# Nuisance / parameter implementations for the numerical layer
# ---------------------------------------------------------------------------
#: The values a SYMBOLIC δ (incremental propensity) or ε (mediation tilt) is
#: tested at.
DELTA_FAMILY = (Fraction(1, 2), Fraction(1), Fraction(2), Fraction(5))


#: The kinds whose scalar may be symbolic, and the field that holds it.
_FAMILY_KEY = {"incremental_propensity_mean": "delta",
               "incremental_propensity_longitudinal": "delta",
               "stochastic_mediation_tilt": "epsilon"}


def _family_key(spec: ProblemSpec) -> Optional[str]:
    return _FAMILY_KEY.get(spec.estimand.kind)


def _delta_family(spec: ProblemSpec):
    key = _family_key(spec)
    if key and spec.estimand.params[f"{key}_symbolic"]:
        return DELTA_FAMILY
    return ()


def _verify_tangent_family(spec: ProblemSpec, node: IRNode,
                           family: tuple[Fraction, ...]) -> TangentResult:
    """Check every symbolic parameter value; retain failures and missing evidence.

    A direction orthogonal to T cannot be detected by the derivative identity.
    Membership therefore has to cover the same parameter family independently.
    A witnessed nonmembership outranks missing checks, which in turn outrank a
    pass; no successful member can hide a failure or an unchecked member.
    """
    key = _family_key(spec) or "delta"
    results = []
    for value in family:
        member_spec = _with_delta(spec, value)
        member = verify_tangent(
            member_spec, node, params={spec.estimand.params[key]: value},
            nuisances=_nuisance_impls(member_spec))
        results.append((value, member))
    rank = {"NOT_APPLICABLE": 0, "IN_TANGENT": 1, "NOT_CHECKED": 2,
            "ERROR": 3, "NOT_IN_TANGENT": 4}
    chosen = max(results, key=lambda pair: rank[pair[1].membership])[1]
    projection_rank = {"OK": 0, "NOT_CHECKED": 1, "VIOLATED": 2}
    result = replace(
        chosen,
        projection_laws=max((r.projection_laws for _, r in results),
                            key=projection_rank.__getitem__),
        max_membership_residual=str(max(Fraction(r.max_membership_residual)
                                        for _, r in results)),
        excluded_directions_checked=sum(r.excluded_directions_checked for _, r in results),
        laws=tuple(dict.fromkeys(label for _, r in results for label in r.laws)),
        failures=[f"{key} = {value}: {message}"
                  for value, r in results for message in r.failures],
        warnings=[f"{key} = {value}: {message}"
                  for value, r in results for message in r.warnings],
    )
    result.warnings.append(
        f"{key} is symbolic; the tangent check covered {key} ∈ "
        f"{[str(value) for value in family]} (every member must pass)")
    return result


def _with_delta(spec: ProblemSpec, value: Fraction) -> ProblemSpec:
    """The same problem with the symbolic scalar (δ, or the tilt's ε) fixed at
    ``value``."""
    import dataclasses

    key = _family_key(spec) or "delta"
    params = dict(spec.estimand.params, **{key: value, f"{key}_symbolic": False})
    return dataclasses.replace(spec, estimand=dataclasses.replace(spec.estimand, params=params))


def _cox_nuisance_impls(spec: ProblemSpec) -> Dict[str, Any]:
    """``S0``, ``S1``, ``S2`` at ``t`` and ``κ(t, x)`` at the law's own root ``w(P)``,
    computed from the law (:func:`autoeif.numeric.cox_pieces`), never from the
    derivation."""
    from .numeric import cox_pieces

    def impl(name):
        def fn(*args, law):
            return cox_pieces(spec, law)[name](*args)
        return fn
    return {n: impl(n) for n in ("S0", "S1", "S2", "kappa")}


def _mtp_nuisance_impls(spec: ProblemSpec) -> Dict[str, Any]:
    """The cell mass f_{A,L}(a, l) = P(A = a, L = l), under the head name the
    derivation generates (its coordinate order is the registry's)."""
    p = spec.estimand.params
    order = [c for c in spec.model.observation if c in (p["treatment"], p["covariate"])]

    def cell_mass(*args, law):
        want = dict(zip(order, args))
        idx = [(law.coords.index(c), v) for c, v in want.items()]
        return sum((pr for pt, pr in zip(law.support, law.probs)
                    if all(pt[i] == v for i, v in idx)), Fraction(0))

    return {"f_" + "_".join(order): cell_mass}


def _ipsi_nuisance_impls(spec: ProblemSpec) -> Dict[str, Any]:
    """True π, μ₁, μ₀ under the evaluation law. An arm with no mass at x has
    an undefined regression there; it is reported as 0, which the candidate
    multiplies by a weight that is exactly 0 at such x."""
    p = spec.estimand.params
    out_name, trt_name, cov_name = p["outcome"], p["treatment"], p["covariate"]

    def _cell(x, law, level=None):
        zi, ai, yi = (law.coords.index(cov_name), law.coords.index(trt_name),
                      law.coords.index(out_name))
        pts = [(pt, pr) for pt, pr in zip(law.support, law.probs)
               if pt[zi] == x and (level is None or pt[ai] == level)]
        return sum((pr for _pt, pr in pts), Fraction(0)), \
            sum((pr * pt[yi] for pt, pr in pts), Fraction(0)), \
            sum((pr * pt[ai] for pt, pr in pts), Fraction(0))

    def pi(x, *, law):
        m, _s, a = _cell(x, law)
        return a / m if m else Fraction(0)

    def _mu(level):
        def mu(x, *, law):
            m, s_, _a = _cell(x, law, Fraction(level))
            return s_ / m if m else Fraction(0)
        return mu

    return {"pi": pi, "mu1": _mu(1), "mu0": _mu(0)}


def _ipsi2_nuisance_impls(spec: ProblemSpec) -> Dict[str, Any]:
    """True π₁, π₂, μ and the pseudo-regressions m₁₁, m₁₀ under the evaluation
    law, by direct summation. Arguments arrive in the nuisances' call order
    (conditioning coordinates sorted by name). A conditional with no mass is
    reported as 0: the candidate multiplies it by a weight that is exactly 0
    there, as in the single-stage kind."""
    from .numeric import ipsi2_parts

    p = spec.estimand.params
    (c1, t1), (c2, t2) = p["stages"]
    names = {"X1": c1, "A1": t1, "X2": c2, "A2": t2, "Y": p["outcome"]}

    def _order(*roles):
        return sorted(roles, key=lambda r: names[r])

    def _bind(roles, args):
        return dict(zip(_order(*roles), args))

    def pi1(x1, *, law):
        return ipsi2_parts(law, names, p["delta"]).pi1(x1)

    def pi2(*args, law):
        v = _bind(("A1", "X1", "X2"), args)
        return ipsi2_parts(law, names, p["delta"]).pi2(v["X1"], v["A1"], v["X2"])

    def mu(*args, law):
        v = _bind(("A1", "A2", "X1", "X2"), args)
        return ipsi2_parts(law, names, p["delta"]).mu(v["X1"], v["A1"], v["X2"], v["A2"])

    def _m1(level):
        def m1(x1, *, law):
            return ipsi2_parts(law, names, p["delta"]).m1(x1, Fraction(level))
        return m1

    return {"pi1": pi1, "pi2": pi2, "mu": mu, "m11": _m1(1), "m10": _m1(0)}


def _smt_nuisance_impls(spec: ProblemSpec) -> Dict[str, Any]:
    """True m, g, e, phi under the evaluation law (the source's definitions),
    arguments as the closure calls them: the level, then the history."""
    from .numeric import smt_parts

    p = spec.estimand.params
    roles = {"Y": p["outcome"], "A": p["treatment"], "Z": p["mediator"], "W": p["covariate"]}

    def parts(law):
        return smt_parts(law, roles)

    return {
        "m": lambda a, z, w, *, law: parts(law).m(a, z, w),
        "g": lambda a, w, *, law: parts(law).g(a, w),
        "e": lambda a, z, w, *, law: parts(law).e(a, z, w),
        "phi": lambda a, w, *, law: parts(law).phi(a, w),
    }


def _tm_nuisance_impls(spec: ProblemSpec) -> Dict[str, Any]:
    """True b, c, t, g, q, r, e, u, ubar, v, vbar under the evaluation law, by
    their DEFINITIONS (Rudolph, Williams & Díaz 2024), arguments as the closure
    calls them: the level, then the history."""
    from .numeric import tm_parts

    p = spec.estimand.params
    roles = {"S": p["population"], "W": p["covariate"], "A": p["treatment"],
             "Z": p["intermediate"], "M": p["mediator"], "Y": p["outcome"]}
    arms = (p["active"], p["control"])

    def parts(law):
        return tm_parts(law, roles, arms)

    return {
        "b": lambda a, z, m, w, *, law: parts(law).b(a, z, m, w),
        "c": lambda s, a, z, m, w, *, law: parts(law).c(s, a, z, m, w),
        "t": lambda s, *, law: parts(law).t(s),
        "g": lambda a, w, *, law: parts(law).g(a, w),
        "q": lambda z, a, w, *, law: parts(law).q(z, a, w),
        "r": lambda z, a, m, w, *, law: parts(law).r(z, a, m, w),
        "e": lambda a, m, w, *, law: parts(law).e(a, m, w),
        "u": lambda z, w, *, law: parts(law).u(z, w),
        "ubar": lambda w, *, law: parts(law).ubar(w),
        "v": lambda m, w, *, law: parts(law).v(m, w),
        "vbar": lambda w, *, law: parts(law).vbar(w),
    }


def _mtp2_nuisance_impls(spec: ProblemSpec) -> Dict[str, Any]:
    """True m₁, m₂, g₁, g₂ of the two-stage policy under the evaluation law, by
    direct summation (Díaz et al. 2023, Theorem 1). Arguments arrive in the
    constructor's call order: the level, then the history in ``given`` order
    (``m_2(a₂, l₁, a₁, l₂)``, ``m_1(a₁, l₁)``, ``g_t`` likewise)."""
    from .numeric import mtp2_parts

    p = spec.estimand.params
    (c1, t1), (c2, t2) = p["stages"]
    names = {"L1": c1, "A1": t1, "L2": c2, "A2": t2, "Y": p["outcome"]}
    tables = p["policy"]

    def parts(law):
        return mtp2_parts(law, names, tables)

    return {
        "m_2": lambda a2, l1, a1, l2, *, law: parts(law).m2(a2, l1, a1, l2),
        "m_1": lambda a1, l1, *, law: parts(law).m1(a1, l1),
        "g_1": lambda a1, l1, *, law: parts(law).g1(a1, l1),
        "g_2": lambda a2, l1, a1, l2, *, law: parts(law).g2(a2, l1, a1, l2),
    }


def _fixed_reference_nuisance_impls(spec: ProblemSpec) -> Dict[str, Any]:
    """the declared ``G_0`` and the law's own ``y``, ``f_{X,R}`` (counting).

    ``p_0`` is the declared table (zero off its points); ``y(x)`` the selected
    conditional mean; ``f_{X,R}(x, r)`` the joint mass ``P(X = x, R = r)`` -- the
    selected measure with ``P(R = 1)`` left unrenormalised, as the certificate
    states. A null selected cell raises rather than returning a number.
    """
    from .numeric import ZeroMassCell

    p = spec.estimand.params
    table = dict(p.get("reference_law") or ())
    out_f, ind_f, cov_f = p["outcome"], p["indicator"], p["covariate"]

    def p0(x, *, law):
        return table.get(x, Fraction(0))

    def y(x, *, law):
        xi, ri, yi = (law.coords.index(cov_f), law.coords.index(ind_f),
                      law.coords.index(out_f))
        den = sum((pr for pt, pr in zip(law.support, law.probs)
                   if pt[xi] == x and pt[ri] == 1), Fraction(0))
        if den == 0:
            raise ZeroMassCell((cov_f, ind_f), (x, 1))
        num = sum((pr * pt[yi] for pt, pr in zip(law.support, law.probs)
                   if pt[xi] == x and pt[ri] == 1), Fraction(0))
        return num / den

    def fxr(x, r, *, law):
        xi, ri = law.coords.index(cov_f), law.coords.index(ind_f)
        return sum((pr for pt, pr in zip(law.support, law.probs)
                    if pt[xi] == x and pt[ri] == r), Fraction(0))

    return {p["reference_density"]: p0, p["regression"]: y,
            p["selected_density"]: fxr}


def _nuisance_impls(spec: ProblemSpec) -> Dict[str, Any]:
    """Ground-truth nuisances computed from the law itself.

    These are the *true* nuisance values under the evaluation law, not fitted
    estimates: the numerical layer is testing the influence function's algebra,
    not an estimator's finite-sample behaviour.
    """
    if spec.estimand.kind in ("potential_outcome_mean", "ate", "optimal_rule_value"):
        return _arm_nuisance_impls(spec)
    if spec.estimand.kind == "incremental_propensity_mean":
        return _ipsi_nuisance_impls(spec)
    if spec.estimand.kind == "incremental_propensity_longitudinal":
        return _ipsi2_nuisance_impls(spec)
    if spec.estimand.kind == "modified_treatment_policy_longitudinal":
        return _mtp2_nuisance_impls(spec)
    if spec.estimand.kind == "stochastic_mediation_tilt":
        return _smt_nuisance_impls(spec)
    if spec.estimand.kind == "transported_mediation":
        return _tm_nuisance_impls(spec)
    if spec.estimand.kind == "modified_treatment_policy_mean":
        return _mtp_nuisance_impls(spec)
    if spec.estimand.kind == "cox_score_root":
        return _cox_nuisance_impls(spec)
    if spec.estimand.kind == "fixed_reference_selected_mean":
        return _fixed_reference_nuisance_impls(spec)
    if spec.estimand.kind != "mar_mean":
        return {}
    p = spec.estimand.params
    out_name, ind_name, cov_name = p["outcome"], p["indicator"], p["covariate"]

    def pi(z, *, law):
        zi = law.coords.index(cov_name)
        ri = law.coords.index(ind_name)
        num = sum((pr for pt, pr in zip(law.support, law.probs)
                   if pt[zi] == z and pt[ri] == 1), Fraction(0))
        den = sum((pr for pt, pr in zip(law.support, law.probs) if pt[zi] == z),
                  Fraction(0))
        return num / den if den else Fraction(0)

    def mu1(z, *, law):
        zi = law.coords.index(cov_name)
        ri = law.coords.index(ind_name)
        yi = law.coords.index(out_name)
        den = sum((pr for pt, pr in zip(law.support, law.probs)
                   if pt[zi] == z and pt[ri] == 1), Fraction(0))
        if den == 0:
            return Fraction(0)
        num = sum((pr * pt[yi] for pt, pr in zip(law.support, law.probs)
                   if pt[zi] == z and pt[ri] == 1), Fraction(0))
        return num / den

    def fZ(z, *, law):
        zi = law.coords.index(cov_name)
        return sum((pr for pt, pr in zip(law.support, law.probs) if pt[zi] == z),
                   Fraction(0))

    return {"pi": pi, "mu1": mu1, "fZ": fZ}
