"""Apply a checked target-derivative proof to an ordinary pipeline result.

``derive-report --target-derivative-proof Proof.lean`` and ``execute
--target-derivative-proof Proof.lean`` run the default pipeline exactly as
without the option and then call :func:`apply_target_derivative_proof`:

* the default result must be a certified one (``FORMALLY_VERIFIED``) whose
  certificate is the very file the task extends (compared by sha256), otherwise
  there is nothing to extend and the default result stands;
* the task is emitted next to the report (``<out-dir>/target-derivative-proof-task/``);
* the proof is checked by :func:`autoeif.proof_task.task.check_proof` against the task
  just generated from this spec (passed in memory; the directory is only compared);
* ACCEPTED: the result's proof scope is upgraded to the scope value of the kind
  (``functional_derivative_lean``; statement-bound) and the request record says
  who produced the proof body (``proof_body: proposal``) with the regularity
  hypotheses and caveats of the kind. The verdict, the candidate and the exit
  code are those of the default result;
* NOT ACCEPTED (or the spec is not covered): the default result stands
  unchanged and the record says ``target-derivative proof submitted, not
  accepted: <reason>``.

:func:`apply_target_derivative_proof_assist` is the same with the proof written by
the automated loop (:mod:`autoeif.proof_task.loop`): the task is emitted in memory,
a configured provider is asked round after round, and the result is upgraded under
exactly the same conditions (:func:`_accepted`) on an ACCEPTED result of the same
``check_proof``; otherwise the default result stands, with the line
``target-derivative proof requested from <provider>, not obtained after N rounds:
<last reason>``.

Nothing the proposer wrote is read by this module; the decision is
``check_proof``'s, i.e. the Lean kernel's.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Dict, Optional

from ..formal.config import LeanConfig
from ..formal.scope import ScopeError
from ..formal.scope import require as require_scope
from ..spec import ProblemSpec
from .model import TaskRefusal

OPTION = "--target-derivative-proof"
TASK_DIRNAME = "target-derivative-proof-task"


def _not_accepted(result, reason: str, **extra: Any):
    """The default result stands; the record says the proof was submitted and not accepted."""
    from ..target_derivative_request import not_obtained_record

    # The automated loop words its own line ("requested from <provider>, not obtained after N rounds: ...").
    text = reason if extra.get("option") == ASSIST_OPTION else f"target-derivative proof submitted, not accepted: {reason}"
    rec = not_obtained_record(text, reported=result)
    rec.update({"option": OPTION, "origin": "proof_task", "proof_body": "proposal", **extra})
    result.target_derivative_request = rec
    return result


def apply_target_derivative_proof(result, spec: ProblemSpec, proof_path: str | Path, *,
                                  out_dir: str | Path, lean_config: Optional[LeanConfig] = None,
                                  timeout: int = 3600):
    """``result`` with the proof's outcome recorded (and its scope upgraded on acceptance)."""
    from ..pipeline import Verdict
    from .task import TaskError, build_task, check_proof, write_task

    if getattr(result, "formal", None) is None or result.verdict != Verdict.FORMALLY_VERIFIED:
        return _not_accepted(
            result, "the default certificate was not obtained on this run, so there is nothing for "
                    "the target-derivative theorem to extend")
    try:
        task = build_task(spec)
    except TaskRefusal as exc:
        return _not_accepted(result, f"this spec is not covered by a statement template: {exc}")
    if task.default_sha256 != getattr(result.formal, "certificate_sha", None):
        return _not_accepted(
            result, "the default certificate of this run is not the one the task extends "
                    f"(sha256 {getattr(result.formal, 'certificate_sha', '')[:12]} vs {task.default_sha256[:12]})")
    task_dir = Path(out_dir) / TASK_DIRNAME
    write_task(task, task_dir)
    try:
        check = check_proof(task_dir, proof_path, task=task, lean_config=lean_config, timeout=timeout,
                            work_dir=task_dir / "check")
    except TaskError as exc:  # pragma: no cover - the directory was just written
        return _not_accepted(result, str(exc))
    facts = {"kind": task.frozen.kind, "task_sha256": task.task_sha256,
             "proof_sha256": check.proof_sha256}
    if not check.accepted:
        return _not_accepted(result, check.reason, **facts)
    return _accepted(result, task, check, facts)


def _accepted(result, task, check, facts: Dict[str, Any], *, extra: Optional[Dict[str, Any]] = None,
              origin_note: str = ""):
    from ..target_derivative_request import PATH_CLASS

    f = task.frozen
    if not f.statement_pinned:
        return _not_accepted(result, "the statement template does not cover this instantiation", **facts)
    if not (check.bound_to_spec and check.contained and check.candidate_bound and check.derivative_bound):
        return _not_accepted(result, "the check was not bound to the spec, not contained, or did not bind "
                                     "both the candidate and the derivative", **facts)
    try:
        scope = require_scope(result.proof_scope)
    except ScopeError as exc:  # pragma: no cover - a certified result always has one
        return _not_accepted(result, str(exc), **facts)
    note = (f"Target-derivative proof ({f.kind}): a proof written by an external prover "
            f"(proof_body: proposal; sha256 {check.proof_sha256[:16]}) of the theorem the system stated "
            f"from its fixed template (task {task.task_sha256[:16]}) was accepted by the Lean kernel "
            "under the runner's audit." + origin_note)
    result.proof_scope = dataclasses.replace(
        scope, functional_derivative_lean=f.scope_value, functional_derivative_statement_bound=True,
        notes=tuple(scope.notes) + (note,))
    result.target_derivative_request = {
        "schema": "autoeif_target_derivative_request_v1", "option": OPTION, "origin": "proof_task",
        "requested": True, "status": "OBTAINED", "route": f"proof_task:{f.kind}",
        "functional_derivative_lean": f.scope_value,
        "path_class": PATH_CLASS[f.scope_value], "proof_body": "proposal", "fallback": False,
        "reported_result": "DEFAULT_CERTIFICATE_PLUS_PROPOSED_PROOF",
        "statement_in_words": f.statement_in_words, "hypotheses": list(f.hypotheses),
        "caveats": list(f.caveats), "statement_pinned": f.statement_pinned,
        "notes": list(f.notes), "certificate_sha256": check.certificate_sha256,
        "contained": check.contained, "containment": check.containment, **facts, **(extra or {}),
    }
    return result


# ---------------------------------------------------------------------------
# the automated loop (--target-derivative-proof-assist)
# ---------------------------------------------------------------------------
ASSIST_OPTION = "--target-derivative-proof-assist"


@dataclasses.dataclass
class AssistInfo:
    """What :func:`apply_target_derivative_proof_assist` did (the result carries the record)."""

    #: ``None`` when the loop ran; otherwise why no model was asked.
    skipped: Optional[str] = None
    outcome: Any = None              # a loop.LoopOutcome when the loop ran
    task: Any = None


def apply_target_derivative_proof_assist(result, spec: ProblemSpec, provider, *, out_dir: str | Path,
                                         options=None, lean_config: Optional[LeanConfig] = None):
    """``(result, AssistInfo)``: the default result, extended by a proof the loop obtained.

    Eligible only when the default result is a certified one that is not yet end-to-end
    (``functional_derivative_lean == NONE``) and a statement template covers the
    spec. Otherwise no model is asked: a result that is already end-to-end is returned
    untouched (``AssistInfo.skipped`` says so), anything else gets the not-obtained line with
    "after 0 rounds"."""
    from ..formal.scope import ScopeError
    from ..pipeline import Verdict
    from . import loop as _loop
    from .task import build_task, write_task

    options = (options or _loop.LoopOptions()).validate()
    label = _loop.provider_label(provider)

    def not_run(reason: str):
        line = f"target-derivative proof requested from {label}, not obtained after 0 rounds: {reason}"
        return _not_accepted(result, line, option=ASSIST_OPTION), AssistInfo(skipped=reason)

    if getattr(result, "formal", None) is None or result.verdict != Verdict.FORMALLY_VERIFIED:
        return not_run("the default certificate was not obtained on this run, so there is nothing for the "
                       "target-derivative theorem to extend")
    try:
        scope = require_scope(result.proof_scope)
    except ScopeError as exc:  # pragma: no cover - a certified result always has one
        return not_run(str(exc))
    if scope.functional_derivative_lean != "NONE":
        return result, AssistInfo(skipped="the result is already end-to-end "
                                          f"(functional_derivative_lean = {scope.functional_derivative_lean})")
    try:
        task = build_task(spec)
    except TaskRefusal as exc:
        return not_run(f"this spec is not covered by a statement template: {exc}")
    if task.default_sha256 != getattr(result.formal, "certificate_sha", None):
        return not_run("the default certificate of this run is not the one the task extends "
                       f"(sha256 {getattr(result.formal, 'certificate_sha', '')[:12]} vs {task.default_sha256[:12]})")
    task_dir = Path(out_dir) / TASK_DIRNAME
    write_task(task, task_dir)
    outcome = _loop.run_proof_loop(task, provider, task_dir, options=options, lean_config=lean_config)
    facts = {"kind": task.frozen.kind, "task_sha256": task.task_sha256}
    extra = {"option": ASSIST_OPTION, "assist": _loop.assist_record(provider, outcome, options)}
    info = AssistInfo(outcome=outcome, task=task)
    if outcome.accepted and outcome.check is not None:
        facts["proof_sha256"] = outcome.check.proof_sha256
        note = (f" The proof was written by a language model through the automated proof loop ({label}; accepted "
                f"in round {outcome.rounds_used} of at most {options.max_rounds}).")
        accepted = _accepted(result, task, outcome.check, facts, extra=extra, origin_note=note)
        rec = accepted.target_derivative_request or {}
        if rec.get("status") != "OBTAINED":
            # `_accepted` declined (an unbound or uncontained check): the loop did not obtain it.
            reason = str(rec.get("reason") or "the accepted check was not bound to the statement")
            outcome.accepted = False
            outcome.reason = reason.removeprefix("target-derivative proof submitted, not accepted: ")
            accepted.target_derivative_request = None
            return _not_accepted(accepted, _loop.not_obtained_reason(provider, outcome), **facts,
                                 **{"option": ASSIST_OPTION,
                                    "assist": _loop.assist_record(provider, outcome, options)}), info
        return accepted, info
    return _not_accepted(result, _loop.not_obtained_reason(provider, outcome), **facts, **extra), info
