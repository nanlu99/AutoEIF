"""Append-only assist record: one JSONL row per proposal attempt.

A run that asked a proposer (a provider) for an item writes one row per
proposal attempt, so the assisted run can be reconstructed. The rows of one run
share ``run_id``. The record is **local only**: by default
``<out-dir>/assist-records.jsonl`` (:data:`DEFAULT_NAME`), never a user-level
store and never uploaded. A run without a proposal attempt writes nothing.

Row (schema ``autoeif_assist_record_v1``)::

    {"schema", "time_utc", "run_id", "stage", "problem_sha256",
     "slot": "candidate|proof|simplify|rewrite|translate|target_derivative_proof",
     "module", "reason_code",            # why the proposer was asked (refusal)
     "proposer": {"provider", "requested_model", "resolved_model"},
     "prompt_version", "prompt_sha256", "proposal_sha256", "reply_sha256",
     "check_outcomes": {"failure_category", "failure_detail_code", "verdict",
                        "certification_basis"},
     "final_verdict", "certified", "accepted", "autoeif_commit"}

Hashes only: a row never stores the reply text, the proposal, a candidate or
a credential. ``proposal_sha256`` is the SHA-256 of the decoded proposal JSON
(``None`` when the reply did not decode); ``reply_sha256`` that of the raw
reply text. Writing uses the ``ProviderLedger`` pattern: an exclusive
``flock`` on a sibling ``.lock`` file, append, flush and ``fsync``.

Reporting only: rows never select, accept or change an exit code.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import refusal as refusals

SCHEMA = "autoeif_assist_record_v1"
DEFAULT_NAME = "assist-records.jsonl"
SLOTS = ("candidate", "proof", "simplify", "rewrite", "translate", "target_derivative_proof")
#: ``translate_and_execute`` asks ``nl.translation_prompt(text, version=...)``; the row's
#: prompt version is ``translation_<version>`` of the record's ``translation_prompt_version``
#: (of ``nl.DEFAULT_PROMPT_VERSION``, the version a request without one is sent with, when the
#: record names none). A repair request is labelled ``translation_repair_v1``
#: (``nl.REPAIR_PROMPT_VERSION``).
TRANSLATION_PROMPT_LABEL = "translation_{version}"
#: ``request_execution`` native proof proposals have no versioned prompt label.
NATIVE_PROOF_PROMPT_VERSION = "native_proof_proposal"
_SCALAR_STAGE = re.compile(r"runtime_[0-9]+_(candidate_ir|proof_body)")
#: Simplify attempts (``execution._simplify``); recorded with the scalar rows.
_SIMPLIFY_STAGE = re.compile(r"simplify_[0-9]+")
#: One round of the automated target-derivative proof loop (``--target-derivative-proof-assist``).
_TDP_STAGE = re.compile(r"target_derivative_proof_round_[0-9]+")
_SCALAR_OR_SIMPLIFY = re.compile(rf"{_SCALAR_STAGE.pattern}|{_SIMPLIFY_STAGE.pattern}|{_TDP_STAGE.pattern}")
_NATIVE_STAGE = re.compile(r"runtime_proof_[0-9]+")
_TRACK_STAGE = "track_candidate"
_SLOT_OF_KIND = {"candidate_ir": "candidate", "proof_body": "proof", "simplify": "simplify"}


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def default_path(out_dir: str | Path) -> Path:
    return Path(out_dir) / DEFAULT_NAME


def proposer_of(provider: Any) -> dict[str, Any]:
    """``{"provider", ...}`` naming a provider object without any credential."""
    config = getattr(provider, "config", None)
    name = getattr(config, "provider", None)
    return {"provider": str(name) if name else type(provider).__name__}


def _proposal_hashes(text: Any) -> tuple[str | None, str | None]:
    if type(text) is not str or not text:
        return None, None
    from .execution import _closed_json, _sha

    try:
        decoded = _sha(_closed_json(text))
    except (ValueError, TypeError):
        decoded = None
    return decoded, _sha_text(text)


def _row(*, run_id: str, stage: str, slot: str, problem_sha256: str | None, why: Mapping[str, Any] | None,
         proposer: Mapping[str, Any], receipt: Mapping[str, Any] | None, prompt_version: str,
         prompt_sha256: str | None, proposal_sha256: str | None, reply_sha256: str | None,
         outcome: Mapping[str, Any], verdict: Any, certification_basis: Any, final_verdict: Any,
         accepted: bool, commit: str, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if slot not in SLOTS:
        raise ValueError(f"unknown slot {slot!r}")
    reply = receipt or {}
    category = outcome.get("failure_category")
    row = {"schema": SCHEMA, "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_id": run_id, "stage": stage, "problem_sha256": problem_sha256, "slot": slot,
            "module": (why or {}).get("module"), "reason_code": (why or {}).get("reason_code"),
            "proposer": {"provider": proposer.get("provider"),
                         "requested_model": reply.get("requested_model") or proposer.get("requested_model"),
                         "resolved_model": reply.get("resolved_model")},
            "prompt_version": prompt_version, "prompt_sha256": prompt_sha256,
            "proposal_sha256": proposal_sha256, "reply_sha256": reply_sha256,
            "check_outcomes": {"failure_category": category,
                               "failure_detail_code": outcome.get("failure_detail_code"),
                               "verdict": verdict, "certification_basis": certification_basis or "NONE"},
            "final_verdict": final_verdict, "certified": category == "CERTIFIED",
            "accepted": bool(accepted), "autoeif_commit": commit}
    if extra:
        # Codes, hashes and counts only (the proof loop's round numbers, proof hash, token counts).
        row.update(extra)
    return row


def _groups(attempts: Iterable[Any], pattern: re.Pattern) -> list[tuple[str, list[Mapping[str, Any]]]]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in attempts:
        if isinstance(row, Mapping) and isinstance(row.get("stage"), str):
            stage = row["stage"]
            base = stage[:-len("_provider")] if stage.endswith("_provider") else stage
            if pattern.fullmatch(base) or base == _TRACK_STAGE:
                groups.setdefault(base, []).append(row)
    return list(groups.items())


def execution_rows(envelope: Mapping[str, Any], *, problem_sha256: str | None, proposer: Mapping[str, Any],
                   run_id: str | None = None, commit: str | None = None) -> list[dict[str, Any]]:
    """Rows for every provider proposal attempt of an ``ExecutionResult.to_dict()``
    or an ``execute_request`` envelope (scalar or native). ``[]`` when none."""
    from .execution import PROMPT_VERSION, SIMPLIFY_PROMPT_VERSION, TRACK_PROMPT_VERSION

    scalar = envelope.get("schema") == "autoeif_execution_v1"
    if not scalar and envelope.get("family") == "scalar":
        envelope = envelope["result"]
        scalar = True
    groups = _groups(envelope.get("attempts") or (), _SCALAR_OR_SIMPLIFY if scalar else _NATIVE_STAGE)
    if not groups:
        return []
    run_id = run_id or uuid.uuid4().hex
    if commit is None:
        from .bundle import autoeif_commit

        commit = autoeif_commit()
    if scalar:
        baseline = next((row.get("result") for row in envelope.get("attempts") or ()
                         if isinstance(row, Mapping) and row.get("stage") == "deterministic"), None)
        why = refusals.from_report(baseline) if isinstance(baseline, Mapping) else None
        # A Simplify attempt is accepted only as the reported shorter form.
        shorter = ((envelope.get("simplified") or {}).get("shorter_form") or {}).get("result_stage")
    else:
        why = refusals.from_native(envelope.get("result") or {})
        selection = envelope.get("selection") or {}
    rows = []
    for stage, members in groups:
        receipt_row = next((row for row in members if "provider" in row), None)
        receipt = receipt_row.get("provider") if receipt_row else None
        receipt = receipt if isinstance(receipt, Mapping) else None
        outcome = members[-1]
        proposal_sha, reply_sha = _proposal_hashes((receipt or {}).get("final_text"))
        if scalar and _TDP_STAGE.fullmatch(stage):
            # One round of the automated target-derivative proof loop: hashes and codes only.
            from .proof_task.prompt import PROMPT_VERSION as TDP_PROMPT_VERSION

            result = outcome
            rows.append(_row(
                run_id=run_id, stage=stage, slot="target_derivative_proof", problem_sha256=problem_sha256, why=why,
                proposer=proposer, receipt=receipt, prompt_version=TDP_PROMPT_VERSION,
                prompt_sha256=result.get("prompt_sha256"), proposal_sha256=result.get("region_sha256"),
                reply_sha256=result.get("reply_sha256"), outcome=result, verdict=result.get("outcome"),
                certification_basis=None, final_verdict=envelope.get("status"),
                accepted=result.get("outcome") == "ACCEPTED", commit=commit,
                extra={key: result.get(key) for key in ("round", "task_sha256", "proof_sha256", "lean_status",
                                                        "error_count", "task_echo", "usage", "provider_s",
                                                        "check_s", "resumed")}))
            continue
        if scalar:
            checked = next((row.get("result") for row in members if isinstance(row.get("result"), Mapping)), None)
            track = stage == _TRACK_STAGE
            simplify = _SIMPLIFY_STAGE.fullmatch(stage) is not None
            match = _SCALAR_STAGE.fullmatch(stage)
            kind = "simplify" if simplify else match.group(1) if match else "candidate_ir"
            verdict = checked.get("verdict") if checked else (outcome.get("status") or (receipt or {}).get("status"))
            basis = outcome.get("certification_basis")
            if basis is None and checked:
                scope = checked.get("proof_scope")
                basis = scope.get("certification_basis") if isinstance(scope, Mapping) else None
            accepted = (shorter == stage if simplify
                        else outcome.get("failure_category") == "CERTIFIED" and not track)
            version = (SIMPLIFY_PROMPT_VERSION if simplify
                       else TRACK_PROMPT_VERSION if track else PROMPT_VERSION)
        else:
            kind = "proof_body"
            verdict = outcome.get("status")
            basis = outcome.get("certification_basis")
            accepted = selection.get("basis") == "proof_attempt" and selection.get("stage") == stage
            version = NATIVE_PROOF_PROMPT_VERSION
            if proposal_sha is None and isinstance(outcome.get("proposal_sha256"), str):
                proposal_sha = outcome["proposal_sha256"]
        rows.append(_row(run_id=run_id, stage=stage, slot=_SLOT_OF_KIND[kind], problem_sha256=problem_sha256,
                         why=why, proposer=proposer, receipt=receipt, prompt_version=version,
                         prompt_sha256=(receipt_row or {}).get("prompt_sha256") or outcome.get("prompt_sha256"),
                         proposal_sha256=proposal_sha, reply_sha256=reply_sha, outcome=outcome,
                         verdict=verdict, certification_basis=basis, final_verdict=envelope.get("status"),
                         accepted=accepted, commit=commit))
    return rows


def translation_rows(record: Mapping[str, Any], *, problem_sha256: str | None, proposer: Mapping[str, Any],
                     run_id: str | None = None, commit: str | None = None) -> list[dict[str, Any]]:
    """Rows of an ``execution.translate_and_execute`` record: one ``translate``
    row when the provider replied, plus the rows of the confirmed execution."""
    receipt = record.get("provider")
    if not isinstance(receipt, Mapping):
        return []
    run_id = run_id or uuid.uuid4().hex
    if commit is None:
        from .bundle import autoeif_commit

        commit = autoeif_commit()
    _, reply_sha = _proposal_hashes(receipt.get("final_text"))
    translation = record.get("translation")
    proposal_sha = (hashlib.sha256(_json(translation).encode()).hexdigest()
                    if isinstance(translation, Mapping) else None)
    status = record.get("status")
    execution = record.get("execution") if isinstance(record.get("execution"), Mapping) else None
    selected = (execution or {}).get("result") if execution else None
    from .nl import DEFAULT_PROMPT_VERSION, REPAIR_PROMPT_VERSION

    recorded = record.get("translation_prompt_version")
    version = TRANSLATION_PROMPT_LABEL.format(
        version=recorded if isinstance(recorded, str) else DEFAULT_PROMPT_VERSION)
    repairs = record.get("translation_repairs")
    attempts = list(repairs.get("attempts") or []) if isinstance(repairs, Mapping) else []

    def stage_of(index: int) -> str:
        return "translate" if index == 0 else f"translate_repair_{index}"

    rows = []
    for index, item in enumerate(attempts[:-1]):
        # An earlier attempt: its reply was refused by the parser. Hashes and codes only.
        _, earlier_reply_sha = _proposal_hashes((item.get("provider") or {}).get("final_text"))
        rows.append(_row(run_id=run_id, stage=stage_of(index), slot="translate", problem_sha256=problem_sha256,
                         why=None, proposer=proposer, receipt=item.get("provider"),
                         prompt_version=version if index == 0 else REPAIR_PROMPT_VERSION,
                         prompt_sha256=item.get("prompt_sha256"), proposal_sha256=None,
                         reply_sha256=earlier_reply_sha or item.get("reply_sha256"),
                         outcome={"failure_category": "MODEL_MALFORMED",
                                  "failure_detail_code": "TRANSLATION_REFUSED"},
                         verdict="TRANSLATION_REFUSED", certification_basis=None,
                         final_verdict=(execution or {}).get("status") if execution else status,
                         accepted=False, commit=commit))
    last = len(attempts) - 1
    rows.append(_row(run_id=run_id, stage=stage_of(max(last, 0)), slot="translate",
                     problem_sha256=problem_sha256, why=None, proposer=proposer, receipt=receipt,
                     prompt_version=version if last <= 0 else REPAIR_PROMPT_VERSION,
                     prompt_sha256=(attempts[last].get("prompt_sha256") if last > 0
                                    else record.get("prompt_sha256")),
                     proposal_sha256=proposal_sha, reply_sha256=reply_sha, outcome=record,
                     verdict=(selected or {}).get("verdict") if selected else status,
                     certification_basis=((selected or {}).get("proof_scope") or {}).get("certification_basis")
                     if selected else None,
                     final_verdict=(execution or {}).get("status") if execution else status,
                     accepted=status == "TYPED_TASK_CONFIRMED", commit=commit))
    if execution:
        rows += execution_rows(execution, problem_sha256=problem_sha256, proposer=proposer,
                               run_id=run_id, commit=commit)
    return rows


def append(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Append ``rows`` (one JSON line each) under an exclusive lock; returns the count."""
    rows = list(rows)
    if not rows:
        return 0
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_suffix(target.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            with target.open("a", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(_json(row) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    return len(rows)


def read(path: str | Path) -> list[dict[str, Any]]:
    """A consistent snapshot of the rows, while other writers may append."""
    target = Path(path)
    if not target.exists():
        return []
    with target.with_suffix(target.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        try:
            with target.open(encoding="utf-8") as handle:
                return [json.loads(line) for line in handle if line.strip()]
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
