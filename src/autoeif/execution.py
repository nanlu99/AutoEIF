"""Deterministic-first execution with bounded untrusted runtime proposals.

Providers return data only. The source/model and independently retained
compiled derivative are frozen before proposal search. Every proposal goes
through the ordinary pipeline and contained formal runner. Failed optional
attempts never replace an already certified deterministic result.

The ``candidate-proposal-track`` mode is a measurement protocol, not a
fallback: after the unchanged deterministic baseline it asks for exactly one
blind candidate (the deterministic candidate is withheld), checks it with the
unchanged pipeline in a separate ``track_candidate`` attempt and never lets it
enter production acceptance or selection.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import assist_provenance
from . import failure_taxonomy as taxonomy
from . import refusal as refusals
from .bundle import spec_record
from .formal.proof_proposals import DETERMINISTIC_PROOF_BODIES, ProposalError
from .ir import RegistryBindingError, raw_from_json_recomputing, raw_to_json
from .pipeline import PipelineResult, Verdict, _numeric_check, run
from .spec import ProblemSpec

PROMPT_VERSION = "runtime_proposal_v1"
TRACK_MODE = "candidate-proposal-track"
TRACK_STAGE = "track_candidate"
TRACK_SCHEMA = "autoeif_candidate_proposal_track_v1"
TRACK_PROMPT_VERSION = "candidate_proposal_track_v1"
MODES = ("deterministic-only", "deterministic-first", TRACK_MODE)
#: Simplify (``execute(..., simplify=True)``, CLI ``--simplify``): when
#: AutoEIF's own result is already certified, ask the provider for a shorter
#: form of AutoEIF's candidate. The reply is an ordinary candidate proposal:
#: the same frozen task, the same ``candidate_override`` checks and Lean
#: kernel. It never changes the selected result, the status or the exit code.
SIMPLIFY_PROMPT_VERSION = "runtime_simplify_v1"
SHORTER_FORM_LABEL = "shorter form, also certified"
#: The reply-format sentence of every proposal prompt. The reply is read as one
#: JSON object, so a Markdown fence or surrounding text makes it unreadable.
REPLY_FORMAT_SENTENCE = ("Reply with the JSON object only: no Markdown code fence and no text before "
                         "or after it.")
#: Exactly the fields ``candidate_task`` hashes into ``task_sha256``: the
#: source and the independently retained derivative, never the candidate.
_TASK_BOUND_FIELDS = ("source_spec", "source_spec_sha256", "retained_derivative_sha256",
                      "retained_derivative_ir")
#: A task whose retained derivative applies named nuisances or marginal
#: densities (schema v2) also binds AutoEIF's registry of those functions.
#: Tasks without such nodes use schema v1, which binds no registry.
_TASK_V2_SCHEMA = "autoeif_candidate_task_v2"
_TASK_BOUND_FIELDS_V2 = _TASK_BOUND_FIELDS + ("registered_functions",)

_REGISTERED_FUNCTIONS_FORMAT = (
    "candidate_ir may reference a function only by a row of registered_functions: "
    "{\"op\": \"nuisance\", \"name\", \"definition_sha256\", \"args\"} or "
    "{\"op\": \"marginal_density\", \"coordinate\", \"definition_sha256\", \"at\"}, with the "
    "row's definition_sha256 and one of its argument lists exactly, inside a version 3 "
    "record; no function can be added or redefined")
#: Verdicts in which the unchanged pipeline's independent checks did not refute
#: the checked candidate. Neither is production acceptance by itself.
_VERIFIED_VERDICTS = (Verdict.NUMERICALLY_VERIFIED_ONLY, Verdict.FORMALLY_VERIFIED)


class _TaskHash(str):
    """``task_sha256`` as returned by ``candidate_task``: the plain hex string
    (it serialises byte-identically) carrying the task's FunctionRegistry, or
    ``None`` for a v1 task. ``_decode_candidate_proposal`` receives only the
    hash, so the registry travels with it instead of through module state."""

    registry: Any = None

    def __new__(cls, value: str, registry: Any = None) -> "_TaskHash":
        text = super().__new__(cls, value)
        text.registry = registry
        return text


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _closed_json(text: str, *, max_bytes: int = 131072) -> dict[str, Any]:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ProposalError(f"duplicate proposal key: {key}")
            result[key] = value
        return result
    if type(text) is not str or len(text.encode()) > max_bytes:
        raise ProposalError("proposal exceeds the bounded JSON contract")
    try:
        value = json.loads(text, object_pairs_hook=pairs,
                           parse_constant=lambda value: (_ for _ in ()).throw(ProposalError(value)))
    except RecursionError as exc:
        raise ProposalError("JSON nesting exceeds the parser limit") from exc
    if type(value) is not dict:
        raise ProposalError("proposal must be a JSON object")
    return value


class _ClassifiedRejection(ProposalError):
    """A proposal refusal carrying its measurement label; handled like any ``ProposalError``."""

    def __init__(self, message: str, label: dict[str, str]):
        super().__init__(message)
        self.label = label


# Exceptions a deterministic/formal check of an untrusted provider proposal may
# raise. They are recorded as VERIFIER_INCOMPLETE instead of discarding the
# retained deterministic evidence. BaseException/KeyboardInterrupt still escape.
_CONTAINED_CHECK_ERRORS = (RecursionError, ArithmeticError)


def _rejection_label(exc: BaseException) -> dict[str, str]:
    if isinstance(exc, _ClassifiedRejection):
        return exc.label
    # A checker that refuses to evaluate a decoded proposal has not refuted it.
    return taxonomy.failure("VERIFIER_INCOMPLETE", "deterministic_check", "CHECKER_REFUSED_" + type(exc).__name__)


def _candidate_decode_label(candidate_ir: Any) -> dict[str, str]:
    """Diagnostic-only lenient decode of a refused candidate; never accepted."""
    def decodes(value: Any) -> bool:
        try:
            raw_from_json_recomputing(_json(value))
        except (ValueError, TypeError, RecursionError):
            return False
        return True
    probes = []
    if type(candidate_ir) is str:
        try:
            probes.append(("CANDIDATE_IR_JSON_STRING", json.loads(candidate_ir)))
        except (ValueError, RecursionError):
            pass
    elif type(candidate_ir) is dict:
        if "node" in candidate_ir and candidate_ir.get("version") != 1:
            probes.append(("RAW_REPLAY_VERSION_TAG", {**candidate_ir, "version": 1}))
        if "op" in candidate_ir:
            probes.append(("RAW_REPLAY_ENVELOPE_MISSING", {"version": 1, "node": candidate_ir}))
    for code, value in probes:
        if decodes(value):
            return taxonomy.failure("ADAPTER_NONSEMANTIC_REJECT", "decode", code)
    return taxonomy.failure("MODEL_MALFORMED", "decode", "RAW_REPLAY_DECODE")


def _decode_candidate_proposal(proposal: Any, task_sha256: str) -> tuple[Any, dict[str, Any]]:
    """Bind an untrusted candidate proposal to its frozen task and decode it.

    task_sha256 (source + retained derivative) is the binding; the candidate's
    own sha256 is only a transport checksum, recomputed from the decoded node.
    The node still faces every pipeline check afterwards.
    """
    if type(proposal) is not dict or set(proposal) != {"task_sha256", "candidate_ir"}:
        raise _ClassifiedRejection("candidate proposal does not match the frozen task",
                                   taxonomy.failure("MODEL_MALFORMED", "binding", "CANDIDATE_PROPOSAL_KEYS"))
    if proposal["task_sha256"] != task_sha256:
        raise _ClassifiedRejection("candidate proposal does not match the frozen task",
                                   taxonomy.failure("MODEL_BINDING_ERROR", "binding", "TASK_SHA256_MISMATCH"))
    # Closed binding: only the registry this very task listed (None for a v1
    # task, which therefore decodes without a registry).
    registry = getattr(task_sha256, "registry", None)
    candidate_ir = proposal["candidate_ir"]
    if (not isinstance(task_sha256, _TaskHash) and isinstance(candidate_ir, dict)
            and type(candidate_ir.get("version")) is int and candidate_ir.get("version") == 3):
        # A hash string not issued by candidate_task: whether its task had a
        # registry is unknown here. That is a caller fault, not the model's.
        raise _ClassifiedRejection("the task's function registry is not available to the decoder",
                                   taxonomy.failure("VERIFIER_INCOMPLETE", "task_freeze",
                                                    "TASK_REGISTRY_UNAVAILABLE"))
    try:
        return raw_from_json_recomputing(_json(candidate_ir), registry=registry)
    except RegistryBindingError as exc:
        raise _ClassifiedRejection(str(exc), taxonomy.failure("MODEL_BINDING_ERROR", "binding",
                                                              exc.code)) from exc
    except (ValueError, TypeError) as exc:
        raise _ClassifiedRejection(str(exc), _candidate_decode_label(proposal["candidate_ir"])) from exc
    except (RecursionError, ArithmeticError) as exc:
        raise _ClassifiedRejection("candidate_ir is not a bounded closed record",
                                   taxonomy.failure("MODEL_MALFORMED", "decode", "RAW_REPLAY_DECODE")) from exc


def _node_count(node: Any) -> int:
    """Number of IR nodes (``IRNode.children()``); iterative, so depth is not a limit."""
    count, stack = 0, [node]
    while stack:
        current = stack.pop()
        count += 1
        stack.extend(current.children())
    return count


def _certified(result: PipelineResult) -> bool:
    """Interpret the pipeline's scope contract, not a bare label alone.

    This is a reporting/selection guard over an adjudicated result; it does not
    validate arbitrary certificate records or replace the formal checker.
    """
    scope = result.to_dict().get("proof_scope")
    return (result.verdict == Verdict.FORMALLY_VERIFIED and isinstance(scope, dict)
            and scope.get("certification_basis") in ("COMPILED_DERIVATIVE", "ESTIMAND_TEMPLATE"))


def candidate_task(result: PipelineResult) -> dict[str, Any]:
    """Freeze the question and derivative independently of any proposed answer."""
    source = spec_record(result.spec)
    if result.candidate_withheld:
        # Output gate: the retained derivative of a withheld run can BE the
        # candidate's formula (nonparametric model), so it is never put into a
        # task or a provider prompt; a proposal is not offered on such a run.
        raise ProposalError("the deterministic candidate was withheld by the output gate "
                            "(required checks incomplete or refuted); no proposal task is "
                            "offered: " + ", ".join(result.candidate_withheld.get("reason_codes", ())))
    derivative = result.derivative_node
    if not result.derivative_sha or derivative is None:
        raise ProposalError("candidate proposals require an independently retained derivative")
    from .proposal_registry import kernel_function_registry

    registry = kernel_function_registry(result)
    if registry is None:
        fixed = {"source_spec": source, "source_spec_sha256": _sha(source),
                 "retained_derivative_sha256": result.derivative_sha,
                 "retained_derivative_ir": json.loads(raw_to_json(derivative))}
        return {"schema": "autoeif_candidate_task_v1", "task_sha256": _TaskHash(_sha(fixed)), **fixed,
                "candidate_ir": (json.loads(raw_to_json(result.candidate_node))
                                 if result.candidate_node is not None else None),
                "allowed_change": "candidate_ir only; source, support, model and derivative are fixed"}
    # Schema v2: the derivative names functions the derivation registered. The
    # registry is built from the retained derivative and those registrations
    # only, and is bound into task_sha256.
    fixed = {"source_spec": source, "source_spec_sha256": _sha(source),
             "retained_derivative_sha256": result.derivative_sha,
             "retained_derivative_ir": json.loads(raw_to_json(derivative, version=3, registry=registry)),
             "registered_functions": registry.rows()}
    return {"schema": _TASK_V2_SCHEMA, "task_sha256": _TaskHash(_sha(fixed), registry), **fixed,
            "candidate_ir": (json.loads(raw_to_json(result.candidate_node, version=3, registry=registry))
                             if result.candidate_node is not None else None),
            "allowed_change": "candidate_ir only; source, support, model, derivative and "
                              "registered functions are fixed",
            "proposal_format": _REGISTERED_FUNCTIONS_FORMAT}


def blind_candidate_task(task: dict[str, Any]) -> dict[str, Any]:
    """A ``candidate_task`` record with the deterministic ``candidate_ir`` withheld.

    ``task_sha256`` covers only the source and the independently retained
    derivative, so withholding the candidate leaves the binding unchanged. The
    hash is recomputed here from exactly those fields and must match.
    """
    bound = _TASK_BOUND_FIELDS_V2 if task.get("schema") == _TASK_V2_SCHEMA else _TASK_BOUND_FIELDS
    if _sha({key: task[key] for key in bound}) != task["task_sha256"]:
        raise ProposalError("task_sha256 does not cover exactly the source and retained derivative")
    return {key: value for key, value in task.items() if key != "candidate_ir"}


@dataclass
class ExecutionResult:
    selected: PipelineResult
    mode: str
    attempts: list[dict[str, Any]] = field(default_factory=list)
    provider_calls: int = 0
    user_submissions: list[dict[str, Any]] = field(default_factory=list)
    #: Measurement-only candidate-proposal track record; never read by
    #: ``status``, selection or ``requested_proposal_accepted``.
    track: dict[str, Any] | None = None
    #: Stage label of the attempt ``selected`` came from, and who produced the
    #: problem. Labels only (``assisted`` / ``provenance``); never selection.
    selected_stage: str = "deterministic"
    problem: str = "user"
    #: Simplify record (present only when ``simplify=True`` was requested):
    #: reporting only, never selection. See ``_simplify``.
    simplified: dict[str, Any] | None = None

    def provenance(self) -> dict[str, Any]:
        """``{"assisted", "provenance", "refusal"}`` of the selected result."""
        return assist_provenance.block(self.selected_stage, refusals.from_result(self.selected),
                                       problem=self.problem)

    def to_dict(self) -> dict[str, Any]:
        accepted = (all(item["verdict"] == Verdict.FORMALLY_VERIFIED
                        and item.get("certification_basis") in ("COMPILED_DERIVATIVE", "ESTIMAND_TEMPLATE")
                        for item in self.user_submissions)
                    if self.user_submissions else None)
        status = self.selected.verdict
        if status == Verdict.FORMALLY_VERIFIED and not _certified(self.selected):
            status = "UNVERIFIED_PROPOSAL"
        if accepted is False:
            status = ("USER_PROPOSAL_REJECTED" if any(item["verdict"] == "REJECTED_PROPOSAL"
                      for item in self.user_submissions) else "USER_PROPOSAL_NOT_CERTIFIED")
        return {"schema": "autoeif_execution_v1", "mode": self.mode, "status": status,
                "result": self.selected.to_dict(), "attempts": self.attempts,
                "user_submissions": self.user_submissions, "requested_proposal_accepted": accepted,
                "provider_calls": self.provider_calls, "prompt_version": PROMPT_VERSION,
                **({"candidate_proposal_track": self.track} if self.track is not None else {}),
                **({"simplified": self._simplified_record()} if self.simplified is not None else {}),
                **self.provenance()}

    def _simplified_record(self) -> dict[str, Any]:
        record = dict(self.simplified or {})
        shorter = record.get("shorter_form")
        if shorter is not None:
            # The shorter form's own producers (its candidate is a proposal);
            # the headline result's block above is unchanged by it.
            shorter = dict(shorter)
            shorter["provenance"] = assist_provenance.producers(shorter["result_stage"], problem=self.problem)
            shorter["assisted"] = assist_provenance.is_assisted(shorter["provenance"])
            record["shorter_form"] = shorter
        return record


def execute(spec: ProblemSpec, *, mode: str = "deterministic-only", provider=None,
            artifact_dir: str | Path = "artifacts", candidate_proposal: dict | None = None,
            proof_proposal: dict | None = None, max_proposals: int = 2,
            deterministic_proof_attempts: int = 2, simplify: bool = False,
            request_target_derivative: bool = False,
            target_derivative_proof_assist: Any = None,
            **pipeline_options) -> ExecutionResult:
    """Run deterministic construction first, then explicitly authorized fallback.

    Mock providers are useful only for transport/control unit tests. Evaluation
    callers use RuntimeProvider, whose receipts distinguish real transport and
    preflight failures. No provider or credential is accessed in deterministic
    mode. An optional user proposal is still checked in that mode.

    ``candidate-proposal-track`` runs exactly the deterministic-only flow, then
    one blind candidate request (``max_proposals`` does not apply; it is always
    one) checked in a separate measurement attempt. Its status, selection and
    ``requested_proposal_accepted`` equal deterministic-only's.

    ``simplify=True`` (``deterministic-first`` only): when the selected result
    is certified and its candidate is AutoEIF's own, ask for a shorter form of
    that candidate (``_simplify``). Up to ``max_proposals`` requests; each
    reply is checked exactly like a candidate proposal. A certified, strictly
    shorter form is recorded in ``simplified`` next to the unchanged selected
    result. When the result is not certified, Simplify is not asked and the
    ordinary fallback below applies.

    ``request_target_derivative=True`` (``deterministic-only`` without
    proposals only) makes the deterministic baseline the result of
    :func:`autoeif.target_derivative_request.run_requesting_target_derivative`:
    the joined theorem (candidate certified AND the target's derivative proved
    in Lean along bounded-score affine paths) where its route delivers it, and
    otherwise exactly the baseline of a run without the request, with
    ``result.target_derivative_request`` recording that the proof was requested
    and not obtained. It is the request form, with fallback; the strict form is
    still the pipeline option ``prove_target_derivative=True``.

    ``target_derivative_proof_assist`` (a :class:`autoeif.proof_task.loop.LoopOptions`;
    ``deterministic-first`` with a provider only): when the deterministic result is
    certified but not end-to-end and a fixed statement template covers the spec, the
    system emits the frozen target-derivative theorem in memory and runs the automated
    proof loop (:mod:`autoeif.proof_task.loop`): the provider writes the proof region,
    the unchanged ``proof-task check`` decides, the Lean errors go back. Only a Lean
    PASS of that check upgrades the result (``proof_body: proposal``, stage
    ``target_derivative_proof``); otherwise the result stands exactly as without the
    option, with the line "target-derivative proof requested from <provider>, not
    obtained after N rounds: <last reason>". Every round is an attempt row
    (``target_derivative_proof_round_<k>``). Each round compiles in Lean, so it needs a
    machine with enough memory and the pinned Lean environment.
    """
    if mode not in MODES:
        raise ValueError("unknown runtime mode")
    if mode == "deterministic-only" and provider is not None:
        raise ValueError("deterministic-only mode does not accept a provider")
    if mode != "deterministic-only" and provider is None:
        raise ValueError(f"{mode} requires an explicit provider")
    if type(max_proposals) is not int or not 0 <= max_proposals <= 4:
        raise ValueError("max_proposals must be an integer in 0..4")
    if type(deterministic_proof_attempts) is not int or not 0 <= deterministic_proof_attempts <= 2:
        raise ValueError("deterministic_proof_attempts must be an integer in 0..2")
    if type(simplify) is not bool:
        raise ValueError("simplify must be a boolean")
    if simplify and mode != "deterministic-first":
        raise ValueError("simplify requires mode deterministic-first and a provider")
    if type(request_target_derivative) is not bool:
        raise ValueError("request_target_derivative must be a boolean")
    if request_target_derivative:
        # Every later check (a user proposal, a provider proposal) is made
        # against the frozen DEFAULT theorem; the joined theorem is another
        # statement, so the request is offered for the plain deterministic run.
        if mode != "deterministic-only":
            raise ValueError("the target-derivative request requires mode deterministic-only")
        if candidate_proposal is not None or proof_proposal is not None:
            raise ValueError("the target-derivative request cannot be combined with a "
                             "candidate or proof proposal")
        if "prove_target_derivative" in pipeline_options:
            raise ValueError("pass either request_target_derivative (with fallback) or the "
                             "strict pipeline option prove_target_derivative, not both")
    if target_derivative_proof_assist is not None:
        if mode != "deterministic-first" or provider is None:
            raise ValueError("the target-derivative proof loop requires mode deterministic-first and a provider")
        if (candidate_proposal is not None or proof_proposal is not None or request_target_derivative
                or "prove_target_derivative" in pipeline_options
                or pipeline_options.get("target_derivative_proof") is not None):
            raise ValueError("the target-derivative proof loop cannot be combined with a candidate or proof "
                             "proposal, --prove-target-derivative or --target-derivative-proof")
    # `target_derivative_proof=<Proof.lean>` (a pipeline-level keyword that is NOT a
    # `run` option, hence taken out here): see `autoeif.proof_task.apply`.
    target_derivative_proof = pipeline_options.pop("target_derivative_proof", None)
    if target_derivative_proof is not None:
        # The proof is checked against the frozen target-derivative theorem of the
        # DEFAULT certificate (`autoeif.proof_task`), not against a proposal's.
        if mode != "deterministic-only":
            raise ValueError("--target-derivative-proof requires mode deterministic-only")
        if (candidate_proposal is not None or proof_proposal is not None
                or request_target_derivative or "prove_target_derivative" in pipeline_options):
            raise ValueError("a target-derivative proof cannot be combined with a candidate or proof "
                             "proposal or with the target-derivative request")
    forbidden = {"candidate_override", "proof_proposal", "prepare_proof_task"} & pipeline_options.keys()
    if forbidden:
        raise ValueError(f"reserved pipeline options: {sorted(forbidden)}")
    root = Path(artifact_dir)
    if request_target_derivative:
        from .target_derivative_request import run_requesting_target_derivative

        baseline = run_requesting_target_derivative(
            spec, artifact_dir=root / "deterministic", prepare_proof_task=True, **pipeline_options)
    else:
        baseline = run(spec, artifact_dir=root / "deterministic", prepare_proof_task=True, **pipeline_options)
    if target_derivative_proof is not None:
        from .proof_task.apply import apply_target_derivative_proof

        # The default result, with the proof's outcome recorded; the proof's whole
        # effect is on the result's scope and request record (apply's docstring).
        baseline = apply_target_derivative_proof(
            baseline, spec, target_derivative_proof, out_dir=root / "deterministic",
            lean_config=pipeline_options.get("lean_config"))
    assist_info = None
    if target_derivative_proof_assist is not None and not pipeline_options.get("skip_formal"):
        from .proof_task.apply import apply_target_derivative_proof_assist

        # The default result, then the automated loop for the frozen target-derivative theorem: only a
        # Lean PASS of the unchanged check upgrades it; otherwise it stands, with the not-obtained line.
        baseline, assist_info = apply_target_derivative_proof_assist(
            baseline, spec, provider, out_dir=root, options=target_derivative_proof_assist,
            lean_config=pipeline_options.get("lean_config"))
    answer = ExecutionResult(baseline, mode)
    source_hash = _sha(spec_record(spec))
    derivative_hash = baseline.derivative_sha

    def record(label: str, result: PipelineResult, *, label_override: dict[str, str] | None = None,
               extra: dict[str, Any] | None = None) -> None:
        if _sha(spec_record(result.spec)) != source_hash or result.derivative_sha != derivative_hash:
            raise _ClassifiedRejection("an attempt changed the frozen source/model or retained derivative",
                                       taxonomy.failure("MODEL_BINDING_ERROR", "binding",
                                                        "FROZEN_SOURCE_OR_DERIVATIVE_CHANGED"))
        requested = getattr(baseline, "target_derivative_request", None)
        if requested and not result.target_derivative_request:
            # A later result of the default pipeline (a fixed proof retry) is a
            # fallback of the same request and says so, like the baseline.
            from .target_derivative_request import carried_record

            result.target_derivative_request = carried_record(requested, result)
        report = result.to_dict()
        verification = taxonomy.classify_pipeline_result(report)
        row: dict[str, Any] = {"stage": label, "result": report, **(label_override or verification), **(extra or {})}
        if label_override is not None and label_override != verification:
            row["verification_failure_category"] = verification["failure_category"]
            # Like verification_failure_category, these describe the checked
            # result (present only when it is CERTIFIED); labels, never selection.
            row.update({key: verification[key] for key in taxonomy.CERTIFICATION_FIELDS
                        if key in verification})
        answer.attempts.append(row)
        if _certified(result) and not _certified(answer.selected):
            answer.selected = result
            answer.selected_stage = label

    record("deterministic", baseline)
    if assist_info is not None and assist_info.outcome is not None:
        _record_proof_loop(answer, provider, assist_info.outcome)
        if assist_info.outcome.accepted:
            # Label only: the proof body of the selected result is a proposal (assist_provenance).
            answer.selected_stage = "target_derivative_proof"
    _tdp = getattr(baseline, "target_derivative_request", None)
    if (target_derivative_proof is not None and isinstance(_tdp, dict)
            and _tdp.get("origin") == "proof_task" and _tdp.get("status") == "OBTAINED"):
        # Label only: the proof body of the selected result is a proposal.
        answer.selected_stage = "target_derivative_proof"

    def checked_proof(proposal: dict, label: str) -> None:
        result = run(spec, artifact_dir=root / label, prepare_proof_task=True,
                     proof_proposal=proposal, **pipeline_options)
        override = None
        submitted = getattr(result, "proof_proposal", None)
        frozen = getattr(result, "proof_task", None)
        if isinstance(submitted, dict) and submitted.get("status") == "UNSUPPORTED" and frozen is not None:
            override = taxonomy.classify_proof_proposal_binding(proposal, frozen.task_sha256)
        record(label, result, label_override=override)

    def checked_candidate(proposal: dict, label: str) -> PipelineResult:
        task = candidate_task(baseline)
        node, transport = _decode_candidate_proposal(proposal, task["task_sha256"])
        result = run(spec, artifact_dir=root / label, candidate_override=node,
                     prepare_proof_task=True, **pipeline_options)
        # The recomputed candidate hash binds the check. A model-supplied
        # checksum is diagnostic and must not mask the verification outcome.
        record(label, result, extra={"candidate_transport_hash": transport})
        return result

    for label, proposal, checker in (("user_candidate", candidate_proposal, checked_candidate),
                                     ("user_proof", proof_proposal, checked_proof)):
        if proposal is not None:
            try:
                checker(proposal, label)
                checked = answer.attempts[-1]["result"]
                answer.user_submissions.append({"stage": label, "verdict": checked["verdict"],
                                                "certification_basis": (checked.get("proof_scope") or {}).get("certification_basis", "NONE"),
                                                "candidate_sha256": checked["candidate"]["sha256"]})
            except (ValueError, TypeError) as exc:
                answer.attempts.append({"stage": label, "status": "REJECTED_PROPOSAL", "reason": str(exc),
                                        **_rejection_label(exc)})
                answer.user_submissions.append({"stage": label, "verdict": "REJECTED_PROPOSAL", "reason": str(exc)})

    # Both tactics target the SAME frozen generated theorem and bindings.
    if (baseline.proof_task is not None and baseline.formal is not None
            and baseline.formal.status == "PROOF_FAILED"
            and not baseline.formal_not_completed_reason):
        for i, body in enumerate(DETERMINISTIC_PROOF_BODIES[:deterministic_proof_attempts]):
            if _certified(answer.selected):
                break
            checked_proof({"task_sha256": baseline.proof_task.task_sha256, "proof_body": body},
                          f"deterministic_proof_{i}")
    if mode == TRACK_MODE:
        # Measurement only: the baseline above is exactly deterministic-only's.
        _candidate_track(spec, baseline, answer, provider, root, pipeline_options)
        return answer
    if simplify:
        _simplify(baseline, answer, provider, max_proposals, checked_candidate)
    if mode == "deterministic-only" or _certified(answer.selected):
        return answer
    if pipeline_options.get("skip_formal"):
        answer.attempts.append({"stage": "fallback", "status": "NOT_RUN", "reason": "formal checking disabled",
                                **taxonomy.failure("NOT_ELIGIBLE", "eligibility", "FORMAL_CHECKING_DISABLED")})
        return answer

    tasks: list[tuple[str, Any, Any]] = []
    if baseline.proof_task is not None:
        tasks.append(("proof_body", baseline.proof_task.to_dict(), checked_proof))
    try:
        tasks.append(("candidate_ir", candidate_task(baseline), checked_candidate))
    except (ProposalError, ValueError, RecursionError) as exc:
        # ProposalError: no independently retained derivative. ValueError or
        # RecursionError: the baseline's own candidate/derivative has no closed
        # raw replay encoding (named nuisances, open compact bodies), exactly
        # the case pipeline._candidate_replay_record records as
        # UNSUPPORTED_CAPABILITY. Either way the deterministic result remains
        # the answer and the proof-body task can still be offered; the
        # ValueError is not allowed to escape, so the computed deterministic
        # evidence is kept.
        answer.attempts.append({"stage": "candidate", "status": "UNSUPPORTED",
                                "reason": str(exc)[:400] or type(exc).__name__,
                                **taxonomy.failure("NOT_ELIGIBLE", "eligibility",
                                                   "CANDIDATE_WITHHELD" if baseline.candidate_withheld
                                                   else "NO_RETAINED_DERIVATIVE" if isinstance(exc, ProposalError)
                                                   else "NO_CLOSED_RAW_REPLAY_ENCODING")})
    for index, (kind, task, checker) in enumerate(tasks[:max_proposals]):
        prompt = (f"AutoEIF {PROMPT_VERSION}. Return one JSON proposal for the frozen task below. "
                  "Do not invoke tools. Do not change the question, model, support, assumptions, "
                  "retained derivative, theorem statement or checker. A proposal has keys "
                  f"task_sha256 and {kind}. A proof_body is Lean tactic text after := by. "
                  "candidate_ir uses the same closed version/node/sha256 JSON IR as the supplied candidate. "
                  "A proposal is unverified until the deterministic and Lean gates accept it. "
                  f"{REPLY_FORMAT_SENTENCE}\n" + _json(task))
        schema = {"type": "object", "properties": {
            "task_sha256": {"type": "string"}, kind: {"type": "string"} if kind == "proof_body" else {"type": "object"}},
            "required": ["task_sha256", kind], "additionalProperties": False}
        label = f"runtime_{index}_{kind}"
        _ask_and_check(answer, provider, prompt, schema, label, checker)
        if _certified(answer.selected):
            break
    return answer


def _record_proof_loop(answer: ExecutionResult, provider: Any, outcome: Any) -> None:
    """One attempt row per round of the target-derivative proof loop (hashes, counts and codes only;
    the texts are in the round directories)."""
    from .proof_task.loop import ROUND_STAGE_PREFIX, provider_label

    config = getattr(provider, "config", None)
    answer.provider_calls += outcome.provider_calls
    for round_record in outcome.rounds:
        row = round_record.to_dict()
        failure = row.pop("failure", None) or {}
        answer.attempts.append({
            "stage": f"{ROUND_STAGE_PREFIX}{round_record.round}", "slot": "target_derivative_proof",
            "provider": {"label": provider_label(provider), "requested_model": row.get("requested_model"),
                         "resolved_model": row.get("resolved_model"),
                         "provider": getattr(config, "provider", None)},
            **row, **taxonomy.copy_failure(failure)})


def _ask_and_check(answer: ExecutionResult, provider: Any, prompt: str, schema: dict[str, Any],
                   label: str, checker: Any) -> None:
    """One provider request and the check of its reply (fallback and Simplify).

    Every outcome is an attempt row; a failed or refused proposal never raises
    past ``execute`` and never displaces the retained result.
    """
    from .runtime_providers import ProviderLimit, ProviderNotRun, ProviderTransportError

    try:
        reply = provider.request(prompt, output_schema=schema)
    except (ProviderNotRun, ProviderTransportError) as exc:
        if isinstance(exc, ProviderLimit) and exc.last_reply is not None:
            reply = exc.last_reply
        else:
            answer.attempts.append({"stage": label, "status": "NOT_RUN",
                                    "reason": str(exc), "baseline_retained": True,
                                    **taxonomy.classify_provider_exception(exc)})
            return
    answer.provider_calls += 1
    receipt_row: dict[str, Any] = {"stage": label, "provider": asdict(reply),
                                   "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    answer.attempts.append(receipt_row)
    if not reply.ok:
        receipt_row.update(taxonomy.classify_provider_reply(reply) or {})
        return
    try:
        proposal = _closed_json(reply.final_text)
    except (ValueError, TypeError) as exc:
        answer.attempts.append({"stage": label, "status": "MALFORMED_OR_REJECTED_PROPOSAL", "reason": str(exc),
                                **taxonomy.classify_proposal_parse_failure(reply.final_text, exc, _closed_json)})
    else:
        try:
            checker(proposal, label)
        except (ValueError, TypeError) as exc:
            answer.attempts.append({"stage": label, "status": "MALFORMED_OR_REJECTED_PROPOSAL", "reason": str(exc),
                                    **_rejection_label(exc)})
        except _CONTAINED_CHECK_ERRORS as exc:
            # Never discard the retained deterministic result because one
            # untrusted proposal drove a checker into an arithmetic or
            # recursion failure; the attempt simply did not finish.
            answer.attempts.append({"stage": label, "status": "PROPOSAL_CHECK_INCOMPLETE",
                                    "reason": (str(exc)[:400] or type(exc).__name__),
                                    "exception_type": type(exc).__name__, "baseline_retained": True,
                                    **taxonomy.failure("VERIFIER_INCOMPLETE", "deterministic_check",
                                                       "CHECK_EXCEPTION_" + type(exc).__name__)})
    # The receipt row carries its checked outcome, so per-call counts need
    # only the receipt rows.
    receipt_row.update(taxonomy.copy_failure(answer.attempts[-1]))


def _simplify_prompt(task: dict[str, Any]) -> str:
    return (f"AutoEIF {SIMPLIFY_PROMPT_VERSION}. The candidate_ir in the frozen task below is AutoEIF's "
            "own candidate; it is already certified. Return a shorter candidate_ir for the same task. It will "
            "be checked against the same theorem. Do not change the question, model or derivative. "
            "Do not invoke tools. A proposal has exactly the keys task_sha256 and candidate_ir. "
            "candidate_ir uses the same closed version/node/sha256 JSON IR as the supplied candidate. "
            f"A proposal is unverified until the deterministic and Lean gates accept it. {REPLY_FORMAT_SENTENCE}\n"
            + _json(task))


def _simplify(baseline: PipelineResult, answer: ExecutionResult, provider: Any, max_proposals: int,
              checked_candidate: Any) -> None:
    """Ask for a shorter form of AutoEIF's certified candidate; record, never select.

    Eligible only when the selected result is certified (``_certified``) and
    its candidate is AutoEIF's own (producer ``"kernel"``), and ``candidate_task(baseline)`` freezes a
    task (so a withheld baseline, a missing derivative or a candidate outside
    the raw-replay vocabulary is never put into a prompt). Each reply goes
    through ``checked_candidate`` unchanged: the same theorem from DΨ, φ′ and
    T, the same Lean kernel and axiom audit. ``shorter_form`` is filled only
    for a certified attempt whose node count is strictly smaller than
    AutoEIF's candidate's; ``answer.selected`` is never touched here (and ``record`` keeps
    a certified selection).
    """
    from .assist_provenance import producers
    from .ir import candidate_hash

    kernel: dict[str, Any] = {"candidate_sha256": baseline.candidate_sha, "node_count": None,
                              "result_stage": answer.selected_stage}
    state: dict[str, Any] = {"prompt_version": SIMPLIFY_PROMPT_VERSION, "status": "NOT_ELIGIBLE",
                             "reason_code": None, "kernel": kernel, "provider_calls": 0,
                             "attempt_stages": [], "shorter_form": None}
    answer.simplified = state
    if not _certified(answer.selected):
        state["reason_code"] = "BASELINE_NOT_CERTIFIED"
        return
    if producers(answer.selected_stage)["candidate"] != "kernel":
        state["reason_code"] = "SELECTED_CANDIDATE_NOT_KERNEL"
        return
    try:
        task = candidate_task(baseline)
    except (ProposalError, ValueError, RecursionError) as exc:
        # The same gates as the candidate fallback.
        state["reason_code"] = ("CANDIDATE_WITHHELD" if baseline.candidate_withheld
                                else "NO_RETAINED_DERIVATIVE" if isinstance(exc, ProposalError)
                                else "NO_CLOSED_RAW_REPLAY_ENCODING")
        state["reason"] = str(exc)[:400] or type(exc).__name__
        return
    kernel_size = _node_count(baseline.candidate_node)
    kernel["node_count"] = kernel_size
    if max_proposals == 0:
        state.update(status="NOT_RUN", reason_code="PROPOSAL_BUDGET_ZERO")
        return
    prompt = _simplify_prompt(task)
    schema = {"type": "object", "properties": {"task_sha256": {"type": "string"}, "candidate_ir": {"type": "object"}},
              "required": ["task_sha256", "candidate_ir"], "additionalProperties": False}
    found: list[tuple[str, int]] = []

    def check(proposal: dict, label: str) -> None:
        node, _ = _decode_candidate_proposal(proposal, task["task_sha256"])
        size = _node_count(node)
        result = checked_candidate(proposal, label)
        certified = _certified(result)
        answer.attempts[-1]["simplify"] = {"node_count": size, "kernel_node_count": kernel_size,
                                           "shorter": size < kernel_size, "certified": certified}
        # Single candidate identity: the reported hash is the checked node's.
        if certified and size < kernel_size and result.candidate_sha == candidate_hash(node):
            found.append((label, size))

    state["status"] = "NO_SHORTER_FORM_CERTIFIED"
    for index in range(max_proposals):
        label = f"simplify_{index}"
        calls = answer.provider_calls
        _ask_and_check(answer, provider, prompt, schema, label, check)
        state["provider_calls"] += answer.provider_calls - calls
        state["attempt_stages"].append(label)
        if found:
            break
    if not found:
        return
    label, size = found[0]
    report = next(row["result"] for row in reversed(answer.attempts)
                  if row.get("stage") == label and isinstance(row.get("result"), dict))
    formal = report.get("formal_verification") or {}
    candidate = report["candidate"]
    state.update(status="SHORTER_FORM_CERTIFIED", reason_code=None, shorter_form={
        "label": SHORTER_FORM_LABEL, "result_stage": label, "candidate_sha256": candidate["sha256"],
        "node_count": size, "kernel_node_count": kernel_size, "verdict": report["verdict"],
        "certified": True,
        "certification_basis": (report.get("proof_scope") or {}).get("certification_basis"),
        "sympy": candidate.get("sympy"), "latex": candidate.get("latex"),
        "certificate": {"artifact_path": formal.get("artifact_path"),
                        "certificate_sha256": formal.get("certificate_sha256"),
                        "theorem": formal.get("theorem")}})


# Candidate-proposal track (measurement only) ---------------------------------

#: The track compares candidates numerically through the pipeline's own
#: checks; no separately registered numerical-witness harness is exposed.
_NO_WITNESS_HARNESS = {"status": "NOT_EXPOSED",
                       "reason": "no registered numerical-witness harness is exposed for candidate "
                                 "comparison; numeric_check reports the pipeline's independent check"}


def _scope_fields(result: PipelineResult, report: dict[str, Any]) -> dict[str, Any]:
    """Verdict/certification of one checked result; reporting only."""
    scope = report.get("proof_scope")
    scope = scope if isinstance(scope, dict) else {}
    certified = _certified(result)
    tangent = scope.get("tangent_connection")
    return {"verdict": result.verdict, "certified": certified,
            "certification_basis": scope.get("certification_basis", "NONE"),
            "tangent_connection": tangent,
            # FULL: certified on a tangent space proved or structurally derived
            # from the model; CONDITIONAL: certified relative to a DECLARED
            # (or otherwise weaker) tangent specification.
            "certification_scope": ("NONE" if not certified else
                                    "FULL" if tangent in ("PROVED", "STRUCTURAL") else "CONDITIONAL")}


def track_record(**fields: Any) -> dict[str, Any]:
    """The fixed measurement-only frame shared by scalar and native track records."""
    return {"schema": TRACK_SCHEMA, "stage": TRACK_STAGE, "production_acceptance": False,
            "requested_proposal_accepted": False, "selected": False, "baseline_retained": True,
            "task_kind": "candidate_ir", "max_proposals": 1, "prompt_version": TRACK_PROMPT_VERSION,
            "eligible": False, "not_eligible_reason": None, "provider_calls": 0,
            "task_sha256": None, "candidate_ir_omitted": True, "prompt_sha256": None,
            "proposal_status": "NOT_ELIGIBLE", "checked_verdict": None, "independently_verified": False,
            "checked_certified": False, "certification_basis": "NONE", "tangent_connection": None,
            "certification_scope": "NONE", "proposal_candidate_sha256": None,
            "reproduced_deterministic_candidate": None, "alternative_verified_candidate": None,
            "incremental_outcome": "NOT_ESTABLISHED",
            "numeric_check": None, "numerical_witness": None, "receipt": None, **fields}


def _candidate_track(spec: ProblemSpec, baseline: PipelineResult, answer: ExecutionResult, provider: Any,
                     root: Path, pipeline_options: dict[str, Any]) -> None:
    """One blind candidate proposal, checked apart from production acceptance.

    The deterministic candidate is withheld from the provider; the frozen
    ``task_sha256`` (source + retained derivative) is unchanged by that. The
    decoded node runs through the unchanged ``run(..., candidate_override=...)``
    checks. Nothing here touches ``answer.selected``, ``user_submissions`` or
    the reported status. Proposal statuses: NOT_ELIGIBLE, NOT_RUN (no reply),
    PROVIDER_FAILED (reply without a proposal), MALFORMED, BINDING_ERROR,
    CHECK_INCOMPLETE, CHECKED.
    """
    from .runtime_providers import ProviderLimit, ProviderNotRun, ProviderTransportError

    selected_report = answer.selected.to_dict()
    track = track_record(baseline={**_scope_fields(answer.selected, selected_report),
                                   "candidate_sha256": baseline.candidate_sha},
                         deterministic_candidate_sha256=baseline.candidate_sha,
                         retained_derivative_sha256=baseline.derivative_sha or None)
    row: dict[str, Any] = {"stage": TRACK_STAGE, "track": TRACK_MODE, "production_acceptance": False,
                           "selected": False, "baseline_retained": True}
    answer.track = track

    def close(status: str, label: dict[str, str], **fields: Any) -> None:
        track.update({**label, **fields, "proposal_status": status})
        row.update(status=status, **label)
        if "verification_failure_category" in fields:
            row["verification_failure_category"] = fields["verification_failure_category"]
        answer.attempts.append(row)

    try:
        frozen = candidate_task(baseline)
    except (ProposalError, ValueError, RecursionError) as exc:
        # Same gates as the deterministic-first candidate task: no retained
        # derivative, or no closed raw replay encoding of the baseline.
        code = ("CANDIDATE_WITHHELD" if baseline.candidate_withheld
                else "NO_RETAINED_DERIVATIVE" if isinstance(exc, ProposalError)
                else "NO_CLOSED_RAW_REPLAY_ENCODING")
        row["reason"] = str(exc)[:400] or type(exc).__name__
        close("NOT_ELIGIBLE", taxonomy.failure("NOT_ELIGIBLE", "eligibility", code),
              not_eligible_reason=code, reason=row["reason"])
        return
    task = blind_candidate_task(frozen)
    prompt = (f"AutoEIF {TRACK_PROMPT_VERSION}. Return one JSON proposal for the frozen task below. "
              "Do not invoke tools. Propose the candidate efficient influence function for the fixed source "
              "and model. Do not change the question, model, support, assumptions or retained derivative. "
              "A proposal has exactly the keys task_sha256 and candidate_ir. candidate_ir uses the same closed "
              "raw replay JSON IR (version, node, optional sha256) as retained_derivative_ir. "
              f"A proposal is unverified until the deterministic and Lean gates check it. {REPLY_FORMAT_SENTENCE}\n"
              + _json(task))
    schema = {"type": "object", "properties": {"task_sha256": {"type": "string"}, "candidate_ir": {"type": "object"}},
              "required": ["task_sha256", "candidate_ir"], "additionalProperties": False}
    prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
    track.update(eligible=True, task_sha256=task["task_sha256"], prompt_sha256=prompt_sha)
    row.update(task_sha256=task["task_sha256"], prompt_sha256=prompt_sha)
    try:
        reply = provider.request(prompt, output_schema=schema)
    except (ProviderNotRun, ProviderTransportError) as exc:
        if isinstance(exc, ProviderLimit) and exc.last_reply is not None:
            reply = exc.last_reply
        else:
            row["reason"] = str(exc)
            close("NOT_RUN", taxonomy.classify_provider_exception(exc), reason=str(exc))
            return
    answer.provider_calls += 1
    receipt = asdict(reply)
    row["provider"] = receipt
    track.update(provider_calls=1, receipt={key: value for key, value in receipt.items() if key != "final_text"})
    if not reply.ok:
        close("PROVIDER_FAILED", taxonomy.classify_provider_reply(reply)
              or taxonomy.failure("INFRA_TRANSPORT", "transport", "UNKNOWN"))
        return
    try:
        proposal = _closed_json(reply.final_text)
    except (ValueError, TypeError) as exc:
        row["reason"] = str(exc)
        close("MALFORMED", taxonomy.classify_proposal_parse_failure(reply.final_text, exc, _closed_json))
        return
    try:
        node, transport = _decode_candidate_proposal(proposal, task["task_sha256"])
    except _ClassifiedRejection as exc:
        row["reason"] = str(exc)
        close("BINDING_ERROR" if exc.label["failure_category"] == "MODEL_BINDING_ERROR" else "MALFORMED",
              exc.label)
        return
    row["candidate_transport_hash"] = transport
    try:
        result = run(spec, artifact_dir=root / TRACK_STAGE, candidate_override=node,
                     prepare_proof_task=True, **pipeline_options)
    except _CONTAINED_CHECK_ERRORS as exc:
        row.update(reason=str(exc)[:400] or type(exc).__name__, exception_type=type(exc).__name__)
        close("CHECK_INCOMPLETE", taxonomy.failure("VERIFIER_INCOMPLETE", "deterministic_check",
                                                   "CHECK_EXCEPTION_" + type(exc).__name__))
        return
    except (ValueError, TypeError) as exc:
        row["reason"] = str(exc)[:400] or type(exc).__name__
        close("CHECK_INCOMPLETE", _rejection_label(exc))
        return
    if _sha(spec_record(result.spec)) != frozen["source_spec_sha256"] or result.derivative_sha != baseline.derivative_sha:
        close("BINDING_ERROR", taxonomy.failure("MODEL_BINDING_ERROR", "binding",
                                                "FROZEN_SOURCE_OR_DERIVATIVE_CHANGED"))
        return
    report = result.to_dict()
    row["result"] = report
    verification = taxonomy.classify_pipeline_result(report)
    scope = _scope_fields(result, report)
    verified = result.verdict in _VERIFIED_VERDICTS
    reproduced = result.candidate_sha == baseline.candidate_sha
    numerical = report.get("numerical_verification") or {}
    continuous = report.get("numerical_verification_continuous") or {}
    tangent = report.get("tangent_verification") or {}
    close("CHECKED", verification, checked_verdict=result.verdict, independently_verified=verified,
          checked_certified=scope["certified"], certification_basis=scope["certification_basis"],
          tangent_connection=scope["tangent_connection"], certification_scope=scope["certification_scope"],
          proposal_candidate_sha256=result.candidate_sha, reproduced_deterministic_candidate=reproduced,
          incremental_outcome="IDENTITY_REPRODUCTION" if reproduced else "NOT_ESTABLISHED",
          alternative_verified_candidate=verified and not reproduced,
          numeric_check=_numeric_check(result), numerical_status=numerical.get("status"),
          continuous_status=continuous.get("status"), tangent_membership=tangent.get("membership"),
          numerical_witness=dict(_NO_WITNESS_HARNESS), candidate_transport_hash=transport)


def _text_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _repairs_record(max_repairs: int, attempts: list[dict[str, Any]], stopped: str | None = None) -> dict[str, Any]:
    """``translation_repairs``: how many repair rounds ran and what the parser refused in each.

    ``attempts`` lists every request of the translation, oldest first. The record keeps the
    provider receipt of every attempt but the last one (the record's own ``provider`` is
    that receipt). ``used`` is the number of repair requests that were answered.
    """
    rows = [{key: value for key, value in row.items() if not (key == "provider" and index == len(attempts) - 1)}
            for index, row in enumerate(attempts)]
    record: dict[str, Any] = {"max_repairs": max_repairs, "used": max(len(attempts) - 1, 0), "attempts": rows}
    if stopped is not None:
        record["stopped"] = stopped
    return {"translation_repairs": record}


def translate_and_execute(text: str, *, provider=None, mode: str = "deterministic-only",
                          confirmed_spec: dict | None = None, max_repairs: int = 0,
                          prompt_version: str | None = None, confirm=None,
                          **options) -> dict[str, Any]:
    """Consume real translation JSON through the spec layer's assumptions parser.

    Natural-language meaning is not a Lean theorem. The translated typed task
    is shown for confirmation; unattended evaluation may compare it to its
    independently frozen canonical task. Missing information remains visible.

    ``max_repairs`` bounds the repair rounds: when the parser refuses the reply
    (malformed JSON, an unknown field, an invalid specification), one follow-up
    request carries the original request, the refused reply and the parser's exact
    message, and the new reply goes through the same parser (:func:`autoeif.nl.translate`
    does the same for the other commands). Every request is a provider call and a ledger
    attempt; the record's ``translation_repairs`` states how many rounds were used.

    ``confirm`` is the caller's confirmation of the parsed spec: ``confirm(spec, translation)``
    returns ``(accepted, record)``. It is consulted only when ``confirmed_spec`` is ``None``;
    an accepted spec is executed exactly as a spec equal to ``confirmed_spec`` is.
    """
    from . import nl
    from .nl import parse_response, repair_prompt, spec_from_translation, translation_prompt

    if mode == "deterministic-only":
        if provider is not None:
            raise ValueError("deterministic-only mode does not accept a provider")
        return {"status": "UNSUPPORTED_CAPABILITY", "reason": "natural-language interpretation requires a typed input or explicit provider", "provider_calls": 0,
                **taxonomy.failure("NOT_ELIGIBLE", "eligibility", "NL_REQUIRES_PROVIDER")}
    if provider is None:
        raise ValueError("natural-language translation requires an explicit provider")
    if type(max_repairs) is not int or not 0 <= max_repairs <= nl.MAX_REPAIRS_LIMIT:
        raise ValueError(f"max_repairs must be an integer in 0..{nl.MAX_REPAIRS_LIMIT}")
    prompt_version = prompt_version or nl.DEFAULT_PROMPT_VERSION
    prompt = translation_prompt(text, version=prompt_version)
    from .runtime_providers import ProviderLimit, ProviderNotRun, ProviderTransportError

    def ask(request: str):
        """``(reply, None)``, or ``(None, failure record)`` when no reply came."""
        try:
            send = getattr(provider, "request_translation", provider.request)
            reply = send(request)
        except (ProviderNotRun, ProviderTransportError) as exc:
            if isinstance(exc, ProviderLimit) and exc.last_reply is not None:
                reply = exc.last_reply
            else:
                return None, {"status": "INFRASTRUCTURE_FAILURE", "reason": str(exc),
                              "translation_prompt_version": prompt_version,
                              **taxonomy.classify_provider_exception(exc)}
        if not reply.ok:
            return None, {"status": "INFRASTRUCTURE_FAILURE", "provider": asdict(reply),
                          "translation_prompt_version": prompt_version,
                          **(taxonomy.classify_provider_reply(reply) or {})}
        return reply, None

    attempts: list[dict[str, Any]] = []
    request = prompt
    refused: tuple[Any, BaseException] | None = None  # the last refused reply and the parser's exception

    def malformed(reply: Any, exc: BaseException, stopped: str | None) -> dict[str, Any]:
        def reparse(candidate: str) -> Any:
            parsed = parse_response(candidate, source_text=text, translator=reply.requested_model)
            return spec_from_translation(parsed) if parsed.ok else parsed
        lenient = taxonomy.nonsemantic_wrapper(reply.final_text, reparse)
        label = (taxonomy.failure("ADAPTER_NONSEMANTIC_REJECT", "translation", lenient) if lenient is not None
                 else taxonomy.failure("MODEL_MALFORMED", "translation", "TRANSLATION_" + type(exc).__name__))
        return {"status": "MALFORMED_TRANSLATION", "reason": str(exc), "provider": asdict(reply),
                **_repairs_record(max_repairs, attempts, stopped), "translation_prompt_version": prompt_version,
                **label}

    while True:
        reply, failure = ask(request)
        if failure is not None:
            if refused is None:
                return failure
            # The repair request could not be answered: the refusal before it stands.
            return malformed(*refused, str(failure.get("reason") or failure.get("failure_detail_code") or "no reply"))
        attempt = {"round": len(attempts), "prompt_sha256": _text_sha(request),
                   "reply_sha256": _text_sha(reply.final_text), "provider": asdict(reply), "refusal": None}
        attempts.append(attempt)
        try:
            translation = parse_response(reply.final_text, source_text=text, translator=reply.requested_model)
            if not translation.ok:
                declined = ("MODEL_REQUESTED_CLARIFICATION" if translation.questions and translation.status != "out_of_scope"
                            else "MODEL_DECLARED_" + str(translation.status))
                # A well-formed refusal or question is not validated against any
                # frozen item here; it is neither refuted nor confirmed.
                return {"status": "NEEDS_CLARIFICATION" if translation.questions else "UNSUPPORTED_CAPABILITY",
                        "translation": translation.to_dict(), "provider": asdict(reply),
                        **_repairs_record(max_repairs, attempts), "translation_prompt_version": prompt_version,
                        **taxonomy.failure("UNVERIFIED_AGREEMENT", "translation", declined)}
            spec = spec_from_translation(translation)
        except (ValueError, TypeError) as exc:
            refusal = getattr(exc, "refusal", None) or str(exc)
            attempt["refusal"] = refusal[:400]
            refused = (reply, exc)
            if len(attempts) <= max_repairs:
                request = repair_prompt(prompt, reply.final_text, refusal)
                continue
            return malformed(reply, exc, None)
        break
    record = {"translation": translation.to_dict(), "provider": asdict(reply),
              "source_text_sha256": hashlib.sha256(text.encode()).hexdigest(),
              "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
              "translation_prompt_version": prompt_version, **_repairs_record(max_repairs, attempts)}
    accepted = False
    if confirmed_spec is None and confirm is not None:
        accepted, confirmation = confirm(spec, translation)
        record["confirmation"] = confirmation
    if confirmed_spec is None and not accepted:
        return {"status": "UNVERIFIED_TRANSLATION", **record,
                "reason": "confirm the displayed typed problem before claiming it answers the natural-language task",
                **taxonomy.failure("UNVERIFIED_AGREEMENT", "translation_validation", "TRANSLATION_UNCONFIRMED")}
    if confirmed_spec is not None:
        # The reply must equal the independently confirmed problem. Both sides go through the
        # same typed parser and are compared by their spec records; representation-only
        # differences land here too.
        canonical = ProblemSpec.from_dict(confirmed_spec)
        canonical.validate()
        if _json(spec_record(spec)) != _json(spec_record(canonical)):
            return {"status": "TRANSLATION_MISMATCH", **record,
                    **taxonomy.failure("MODEL_INCORRECT", "translation_validation", "TRANSLATION_RECORD_MISMATCH")}
    # An accepted reading is the parsed spec itself and is executed as parsed: a spec record is a
    # hashing record (it writes some typed fields as strings) and is never parsed back.
    answer = execute(spec, provider=provider, mode=mode, **options)
    answer.problem = "translation"
    execution = answer.to_dict()
    return {"status": "TYPED_TASK_CONFIRMED", **record, "execution": execution,
            **taxonomy.classify_pipeline_result(execution["result"])}
