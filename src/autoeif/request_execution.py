"""Deterministic-first public envelopes with separately checked proof attempts.

The deterministic report is retained unchanged. Native matrix/predictable
fallback can replace only a bound headline proof body, never the target,
candidate, retained derivative, model, assumptions or checker contract.
"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import assist_provenance
from . import failure_taxonomy as taxonomy
from . import refusal as refusals
from . import system_request as public
from .execution import (
    _CONTAINED_CHECK_ERRORS,
    MODES,
    REPLY_FORMAT_SENTENCE,
    TRACK_MODE,
    TRACK_STAGE,
    _closed_json,
    execute,
    track_record,
)
from .formal.config import DEFAULT_CONFIG, LeanConfig
from .formal.proof_proposals import ProofTask, ProposalError
from .formal.routes import GeneratedArtifact
from .runtime_providers import ProviderLimit, ProviderNotRun, ProviderTransportError
from .spec import ProblemSpec


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _bound_task(source: dict, baseline: dict) -> tuple[GeneratedArtifact, ProofTask]:
    """Regenerate from the original request before freezing proof bindings."""
    if baseline["request"] != source or baseline["request_sha256"] != _hash(source):
        raise ProposalError("deterministic source disagrees with the frozen request")
    evidence = baseline["evidence"]
    if source["family"] == "lowrank_gaussian":
        from .formal.finite_score_codegen import lowrank_score_artifact

        regenerated = public._gaussian(source).to_dict()
        if _json(regenerated) != _json(evidence):
            raise ProposalError("native evidence disagrees with the original source/model/point request")
        artifact = lowrank_score_artifact(regenerated)
        derivative_hash = _hash(regenerated["retained_derivatives"])
    else:
        from .formal.finite_score_codegen import finite_score_artifact
        from .sampling_predictable import predictable_score_contract

        regenerated_result = public._predictable(source)
        if _json(regenerated_result.to_dict()) != _json(evidence):
            raise ProposalError("native evidence disagrees with the original source/law/design request")
        contract = predictable_score_contract(regenerated_result)
        artifact = finite_score_artifact(contract)
        derivative_hash = _hash(contract.to_dict()["retained_derivative_sha256"])
    task = ProofTask.from_artifact(artifact, derivative_sha256=derivative_hash, source_spec_sha256=_hash(source))
    old_contract = baseline.get("formal", {}).get("artifact_contract")
    rebuilt_contract = {"route": artifact.route, "theorem": artifact.theorem_name,
                        "source_sha256": hashlib.sha256(artifact.source.encode()).hexdigest(),
                        "expected_type": artifact.expected_type, "candidate_binding": list(artifact.candidate_binding),
                        "prelude_pins": [pin.to_dict() for pin in artifact.prelude_pins],
                        "statement_names": list(artifact.statement_names)}
    if old_contract is not None and old_contract != rebuilt_contract:
        raise ProposalError("replayed finite artifact differs from deterministic formal contract")
    return artifact, task


def execute_request(request: Any, artifact_dir: str | Path = "artifacts", *,
                    mode: str = "deterministic-only", provider=None,
                    candidate_proposal: dict | None = None, proof_proposal: dict | None = None,
                    max_proposals: int = 2, skip_formal: bool = False,
                    lean_config: LeanConfig | None = None, scalar_options: dict | None = None,
                    simplify: bool = False,
                    request_target_derivative: bool = False) -> dict[str, Any]:
    """Dispatch the closed public envelope; allow at most two proof attempts.

    ``result`` is always the original deterministic/native report (or the
    scalar executor result). ``selection`` names any separately accepted proof
    receipt. A native conditional certificate remains conditional. Native
    candidate proposals are explicitly unsupported by this bounded interface.

    ``candidate-proposal-track`` (measurement only) delegates scalar requests
    to the scalar track. Native families have no independently bound candidate
    checking interface, so they run exactly the deterministic-only flow and
    record the track as NOT_ELIGIBLE; the provider is never called for them.

    ``simplify`` (``deterministic-first`` only) is passed to the scalar
    executor (``execution._simplify``). Native families have no candidate
    checking interface: ``simplified`` is NOT_ELIGIBLE and the provider is not
    asked for it.

    ``request_target_derivative`` (``deterministic-only`` without proposals
    only) is passed to the scalar executor, whose record then carries
    ``target_derivative_request``; the envelope repeats it at top level. Native
    families have no joined target-derivative route: the request is recorded as
    NOT_OBTAINED and the native result is exactly the one without the request
    (with ``skip_formal`` the record also carries ``attempted: false`` and is not
    rendered).
    """
    source = public.validate_request(request)
    if mode not in MODES:
        raise ValueError("unknown runtime mode")
    if mode == "deterministic-only" and provider is not None:
        raise ValueError("deterministic-only mode does not accept a provider")
    if mode != "deterministic-only" and provider is None:
        raise ValueError(f"{mode} requires an explicit provider")
    if type(max_proposals) is not int or not 0 <= max_proposals <= 2:
        raise ValueError("max_proposals must be an integer in 0..2")
    if type(skip_formal) is not bool:
        raise ValueError("skip_formal must be a boolean")
    if type(simplify) is not bool:
        raise ValueError("simplify must be a boolean")
    if simplify and mode != "deterministic-first":
        raise ValueError("simplify requires mode deterministic-first and a provider")
    if type(request_target_derivative) is not bool:
        raise ValueError("request_target_derivative must be a boolean")
    if request_target_derivative:
        if mode != "deterministic-only":
            raise ValueError("the target-derivative request requires mode deterministic-only")
        if candidate_proposal is not None or proof_proposal is not None:
            raise ValueError("the target-derivative request cannot be combined with a "
                             "candidate or proof proposal")
    config = DEFAULT_CONFIG if lean_config is None else lean_config
    if not isinstance(config, LeanConfig):
        raise ValueError("lean_config must be an existing LeanConfig")
    if scalar_options is not None and type(scalar_options) is not dict:
        raise ValueError("scalar_options must be a dictionary")
    envelope: dict[str, Any] = {"schema": "autoeif_request_execution_v1", "mode": mode, "family": source["family"],
                "request": source, "request_sha256": _hash(source), "provider_calls": 0,
                "attempts": [], "user_submissions": [], "requested_proposal_accepted": None,
                "frozen_task": None}
    if source["family"] == "scalar":
        options = dict(scalar_options or {})
        reserved = {"mode", "provider", "artifact_dir", "candidate_proposal", "proof_proposal", "max_proposals",
                    "skip_formal", "lean_config", "simplify", "request_target_derivative"} & options.keys()
        if reserved:
            raise ValueError("reserved scalar options: " + ", ".join(sorted(reserved)))
        scalar = execute(ProblemSpec.from_dict(source["problem"]), mode=mode, provider=provider,
                         artifact_dir=artifact_dir, candidate_proposal=candidate_proposal,
                         proof_proposal=proof_proposal, max_proposals=max_proposals,
                         skip_formal=skip_formal, lean_config=config,
                         **({"simplify": True} if simplify else {}),
                         **({"request_target_derivative": True} if request_target_derivative else {}),
                         **options).to_dict()
        envelope.update(status=scalar["status"], result=scalar,
                        selection={"basis": "scalar_executor", "status": scalar["status"]},
                        attempts=scalar["attempts"], provider_calls=scalar["provider_calls"],
                        user_submissions=scalar["user_submissions"],
                        requested_proposal_accepted=scalar["requested_proposal_accepted"],
                        **{key: scalar[key] for key in assist_provenance.BLOCK_KEYS if key in scalar})
        if mode == TRACK_MODE:
            envelope["candidate_proposal_track"] = scalar["candidate_proposal_track"]
        if "simplified" in scalar:
            envelope["simplified"] = scalar["simplified"]
        if request_target_derivative:
            # The scalar record's own entry, repeated where a reader of the
            # envelope looks first. Never written without the request.
            envelope["target_derivative_request"] = scalar["result"]["target_derivative_request"]
        return envelope
    if scalar_options:
        raise ValueError("scalar_options apply only to scalar requests")
    track_requested = mode == TRACK_MODE
    if track_requested:
        # The native baseline is exactly deterministic-only's; the provider is
        # not consulted for any native stage.
        mode = "deterministic-only"

    root = Path(artifact_dir)
    root.mkdir(parents=True, exist_ok=True)
    session = Path(tempfile.mkdtemp(prefix="request-execution-", dir=root)).resolve()
    envelope["artifact_dir"] = str(session)
    baseline = copy.deepcopy(public.solve_request(source, session / "deterministic", skip_formal=skip_formal, lean_config=config))
    envelope.update(status=baseline["status"], result=baseline,
                    selection={"basis": "deterministic", "status": baseline["status"], "formal": baseline["formal"]})
    if request_target_derivative:
        from .target_derivative_request import not_obtained_record

        # With formal verification off no proof is attempted, so the record is
        # kept in the JSON and not rendered (``attempted: false``).
        envelope["target_derivative_request"] = not_obtained_record(
            f"the {source['family']} request family has no joined target-derivative route; "
            "the route covers scalar expression targets only", attempted=not skip_formal)
    attempts: list[dict[str, Any]] = envelope["attempts"]
    submissions: list[dict[str, Any]] = envelope["user_submissions"]
    if candidate_proposal is not None:
        row = {"stage": "user_candidate", "status": "UNSUPPORTED", "accepted": False,
               "reason": "native candidate changes require an independently bound candidate checking interface",
               "baseline_retained": True,
               **taxonomy.failure("NOT_ELIGIBLE", "eligibility", "NATIVE_CANDIDATE_INTERFACE_UNSUPPORTED")}
        attempts.append(row)
        submissions.append(row.copy())

    def finish() -> dict[str, Any]:
        if simplify:
            from .execution import SIMPLIFY_PROMPT_VERSION
            envelope["simplified"] = {"prompt_version": SIMPLIFY_PROMPT_VERSION, "status": "NOT_ELIGIBLE",
                                      "reason_code": "NATIVE_CANDIDATE_INTERFACE_UNSUPPORTED",
                                      "provider_calls": 0, "attempt_stages": [], "shorter_form": None}
        if track_requested:
            reason = "native candidate changes require an independently bound candidate checking interface"
            gate = taxonomy.failure("NOT_ELIGIBLE", "eligibility", "NATIVE_CANDIDATE_INTERFACE_UNSUPPORTED")
            attempts.append({"stage": TRACK_STAGE, "track": TRACK_MODE, "status": "NOT_ELIGIBLE",
                             "production_acceptance": False, "selected": False, "baseline_retained": True,
                             "reason": reason, **gate})
            formal = baseline.get("formal")
            envelope["candidate_proposal_track"] = track_record(
                not_eligible_reason="NATIVE_CANDIDATE_INTERFACE_UNSUPPORTED", reason=reason,
                baseline={"verdict": baseline["status"],
                          "formal_accepted": isinstance(formal, dict) and formal.get("accepted") is True},
                **gate)
        selection = envelope["selection"]
        envelope.update(assist_provenance.block(
            selection["stage"] if selection["basis"] == "proof_attempt" else "deterministic",
            None if selection["basis"] == "proof_attempt" else refusals.from_native(baseline)))
        if submissions:
            envelope["requested_proposal_accepted"] = all(row.get("accepted") is True for row in submissions)
            if not envelope["requested_proposal_accepted"]:
                envelope["status"] = ("USER_PROPOSAL_REJECTED" if any(row["status"] in ("REJECTED_PROPOSAL", "UNSUPPORTED")
                                      for row in submissions) else "USER_PROPOSAL_NOT_CERTIFIED")
        (session / "execution.json").write_text(_json(envelope), encoding="utf-8")
        return envelope

    if skip_formal or baseline["status"] not in ("NUMERICALLY_VERIFIED_ONLY", "CONDITIONAL_CERTIFICATE"):
        gate = taxonomy.failure("NOT_ELIGIBLE", "eligibility", "FORMAL_CHECKING_DISABLED" if skip_formal
                                else "BASELINE_STATUS_" + str(baseline["status"]))
        if proof_proposal is not None:
            row = {"stage": "user_proof", "status": "NOT_RUN", "accepted": False,
                   "reason": "formal checking disabled or deterministic source checks unavailable", "baseline_retained": True,
                   **gate}
            attempts.append(row)
            submissions.append(row.copy())
        if mode == "deterministic-first":
            attempts.append({"stage": "fallback", "status": "NOT_RUN", "reason": "formal task unavailable", "baseline_retained": True,
                             **gate})
        return finish()
    # A successful deterministic certificate needs no speculative provider
    # search. Explicit user proof submissions still receive their own check.
    try:
        artifact, task = _bound_task(source, baseline)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        row = {"stage": "proof_task", "status": ("INFRASTRUCTURE_FAILURE" if isinstance(exc, (KeyError, IndexError))
                                                   else "UNSUPPORTED"), "accepted": False,
               "reason": str(exc), "baseline_retained": True,
               **taxonomy.failure("NOT_ELIGIBLE", "task_freeze",
                                  "ADAPTER_INTERNAL_FAILURE_" + type(exc).__name__
                                  if isinstance(exc, (KeyError, IndexError)) else "BOUND_TASK_UNAVAILABLE")}
        attempts.append(row)
        if proof_proposal is not None:
            submissions.append(row.copy())
        return finish()
    envelope["frozen_task"] = json.loads(_json({**task.to_dict(), "request_sha256": _hash(source),
                                               "artifact_metadata": asdict(artifact)}))
    (session / "frozen-task.json").write_text(_json(envelope["frozen_task"]), encoding="utf-8")
    if proof_proposal is None and (mode == "deterministic-only" or baseline["formal"].get("accepted") is True):
        return finish()
    proof_attempts = 0

    def check(proposal: dict, label: str, *, user: bool = False) -> None:
        nonlocal proof_attempts
        row: dict[str, Any] = {"stage": label, "accepted": False, "task_sha256": task.task_sha256,
                               "baseline_retained": True}
        if proof_attempts >= max_proposals:
            row.update(status="NOT_RUN", reason="bounded proof-attempt budget exhausted",
                       **taxonomy.failure("NOT_DISPATCHED_CAP", "dispatch", "PROOF_ATTEMPT_BUDGET_EXHAUSTED"))
        else:
            proof_attempts += 1
            try:
                proposed = task.apply(artifact, proposal)
                leaf = Path(tempfile.mkdtemp(prefix="request-proof-", dir=session)).resolve()
                (leaf / "proposal.json").write_text(_json(proposal), encoding="utf-8")
                formal = public._conditional_formal(proposed, leaf, config)
                row.update(status=formal["status"], accepted=formal["accepted"], formal=formal,
                           artifact_dir=str(leaf), proposal_sha256=_hash(proposal),
                           **taxonomy.classify_native_formal(formal))
                if formal["accepted"] is True and envelope["selection"]["status"] != "CONDITIONAL_CERTIFICATE":
                    envelope["selection"] = {"basis": "proof_attempt", "status": "CONDITIONAL_CERTIFICATE",
                                               "stage": label, "formal": formal}
                    envelope["status"] = "CONDITIONAL_CERTIFICATE"
            except (ValueError, TypeError) as exc:
                row.update(status="REJECTED_PROPOSAL", reason=str(exc),
                           **(taxonomy.classify_proof_proposal_binding(proposal, task.task_sha256)
                              or taxonomy.failure("VERIFIER_INCOMPLETE", "binding",
                                                  "CHECKER_REFUSED_" + type(exc).__name__)))
        attempts.append(row)
        (session / ("attempt-" + str(len(attempts)) + ".json")).write_text(_json(row), encoding="utf-8")
        if user:
            submissions.append(row.copy())

    if proof_proposal is not None:
        check(proof_proposal, "user_proof", user=True)
    if mode == "deterministic-only" or envelope["selection"]["status"] == "CONDITIONAL_CERTIFICATE":
        return finish()
    # Provider repair addresses proof failure only. Missing environments,
    # rejected bindings/pins/containment/axioms cannot be repaired by tactics.
    if baseline["formal"].get("status") != "PROOF_FAILED":
        attempts.append({"stage": "fallback", "status": "NOT_RUN", "reason": "deterministic failure is not a proof-body failure",
                         "baseline_retained": True,
                         **taxonomy.failure("NOT_ELIGIBLE", "eligibility",
                                            "BASELINE_FORMAL_STATUS_" + str(baseline["formal"].get("status")))})
        return finish()
    schema = {"type": "object", "properties": {"task_sha256": {"type": "string"}, "proof_body": {"type": "string"}},
              "required": ["task_sha256", "proof_body"], "additionalProperties": False}
    prompt = ("Return one JSON proof proposal for this frozen AutoEIF task. Do not invoke tools. "
              "Only proof_body after := by may change. The statement, candidate, independently retained derivative, "
              "source request, model, assumptions, pins and checker are fixed. Acceptance requires the ordinary "
              "contained Lean checker and all external binding/axiom gates. " + REPLY_FORMAT_SENTENCE + "\n"
              + _json(envelope["frozen_task"]))
    while proof_attempts < max_proposals:
        label = "runtime_proof_" + str(proof_attempts)
        try:
            reply = provider.request(prompt, output_schema=schema)
        except (ProviderNotRun, ProviderTransportError) as exc:
            if isinstance(exc, ProviderLimit) and exc.last_reply is not None:
                reply = exc.last_reply
            else:
                attempts.append({"stage": label, "status": "NOT_RUN", "reason": str(exc), "baseline_retained": True,
                                 **taxonomy.classify_provider_exception(exc)})
                break
        envelope["provider_calls"] += 1
        receipt_row: dict[str, Any] = {"stage": label + "_provider", "provider": asdict(reply),
                                       "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "baseline_retained": True}
        attempts.append(receipt_row)
        if not reply.ok:
            receipt_row.update(taxonomy.classify_provider_reply(reply) or {})
            break
        try:
            proposal = _closed_json(reply.final_text)
        except (ValueError, TypeError) as exc:
            proof_attempts += 1
            attempts.append({"stage": label, "status": "MALFORMED_OR_REJECTED_PROPOSAL", "reason": str(exc), "baseline_retained": True,
                             **taxonomy.classify_proposal_parse_failure(reply.final_text, exc, _closed_json)})
            receipt_row.update(taxonomy.copy_failure(attempts[-1]))
            continue
        try:
            check(proposal, label)
        except _CONTAINED_CHECK_ERRORS as exc:
            # check() already counted the attempt; keep the retained baseline.
            row = {"stage": label, "status": "PROPOSAL_CHECK_INCOMPLETE", "accepted": False,
                   "reason": str(exc)[:400] or type(exc).__name__, "exception_type": type(exc).__name__,
                   "task_sha256": task.task_sha256, "baseline_retained": True,
                   **taxonomy.failure("VERIFIER_INCOMPLETE", "formal_check", "CHECK_EXCEPTION_" + type(exc).__name__)}
            attempts.append(row)
            (session / ("attempt-" + str(len(attempts)) + ".json")).write_text(_json(row), encoding="utf-8")
        receipt_row.update(taxonomy.copy_failure(attempts[-1]))
        if envelope["selection"]["status"] == "CONDITIONAL_CERTIFICATE":
            break
    return finish()
