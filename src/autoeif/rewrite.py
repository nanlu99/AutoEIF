"""Rewrite: when AutoEIF cannot handle a typed problem S, ask for an S′.

This is the Rewrite proposal slot of ``docs/llm-assistance.md``. It is
handled exactly like a translation (:func:`autoeif.execution.translate_and_execute`):

1. The deterministic pipeline runs on the user's problem S
   (``execute(S, mode="deterministic-only")``). A certified result is returned
   as it is; nothing is asked.
2. Only an eligible result (:func:`eligibility`) is offered to the proposer:
   ``DERIVATION_FAILED`` (including the full-data route limitation),
   ``FORMAL_VERIFICATION_UNSUPPORTED`` (no proof route) and
   ``NUMERICALLY_VERIFIED_ONLY`` **because no Lean proof route exists**
   (refusal ``M4`` / ``NO_PROOF_ROUTE``, no route attached, Lean never
   invoked; e.g. a Huber location estimating equation). A
   ``NUMERICALLY_VERIFIED_ONLY`` that has another cause (the formal layer was
   disabled with ``--no-formal``, or Lean is unavailable) is not offered;
   nor is a run where a route exists and Lean failed (that is
   ``FORMAL_PROOF_FAILED`` / ``FORMAL_VERIFICATION_NOT_COMPLETED``). Never
   ``NOT_IDENTIFIED``, ``WITNESS_REPLAY_FAILED`` or
   ``REQUIRED_CHECKS_INCOMPLETE``, never an invalid input (there is no typed
   S; that is Translate's job), never a run whose formal layer was disabled or
   unavailable.
3. The proposer receives the fixed, versioned prompt
   :data:`PROMPT_VERSION`: the typed problem S (``spec_record``), its hash and
   the refusal record's ``module`` and ``reason_code``. Never a candidate,
   never the refusal's free text. It is asked once
   (:data:`MAX_REWRITE_PROPOSALS`).
4. The reply is read by the closed JSON reader and S′ by the SAME parser as a
   hand-written problem (``ProblemSpec.from_dict`` + ``validate``), under
   every normal input bound. An S′ equal to S is rejected.
5. Without a confirmed spec the proposed S′ is returned for confirmation
   (``REWRITE_UNCONFIRMED``); the pipeline is not run on it. The proposal is
   recorded in the output directory (:data:`PROPOSALS_INDEX` and the S′ file
   ``rewrite-proposals/<sha256>.json``, the typed request S′ was parsed from,
   which the user passes back unchanged).
6. The confirmed run does NOT ask the proposer again. It accepts the
   confirmed spec only if its record hashes to a proposal recorded by an
   earlier unconfirmed run for the same S (same hash of S, same prompt
   version). Otherwise it is ``REWRITE_MISMATCH``; nothing is run.
7. With a recorded, confirmed S′ the same deterministic pipeline runs on S′
   (``execute(S′, mode="deterministic-only")``). Any certificate is a
   certificate for S′. A certified S′ is ``REWRITE_CONFIRMED_CERTIFIED`` (CLI
   exit 12, never 0). Anything else (numerically verified only, unsupported,
   failed, withheld) is ``REWRITE_NOT_CERTIFIED``: recorded as "proposal, not
   certified", never presented as an answer; the original result for S and
   its exit code stand (for an original ``NUMERICALLY_VERIFIED_ONLY``: that
   verdict, exit 10, reported unchanged). (Stricter than Translate, whose
   confirmed problem reports whatever the kernel decides: a rewrite is a
   fallback after a refusal or a missing proof route.) A certificate for S′
   is never a certificate of S: the original result is always reported first,
   with its own verdict.

Nothing here checks that S′ is the same question as S. The user's
confirmation is what makes S′ the problem, and every record that shows an S′
carries :data:`NOTICE_CERTIFIED` or :data:`NOTICE_UNCERTIFIED` as its first
field, with S and S′ and their hashes side by side.

The statuses (:data:`STATUSES`) live in this envelope only. They are not
pipeline verdicts and are not in ``execution_cli._SYSTEM_STATUS_EXIT``.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import uuid
from dataclasses import asdict
from itertools import zip_longest
from pathlib import Path
from typing import Any, Mapping

from . import execution
from . import failure_taxonomy as taxonomy
from . import refusal as refusals
from .bundle import spec_record
from .pipeline import Verdict
from .spec import ProblemSpec

SCHEMA = "autoeif_rewrite_v1"
PROPOSAL_SCHEMA = "autoeif_rewrite_proposal_v1"
#: Index of the proposals an unconfirmed run recorded, in the output directory.
PROPOSALS_INDEX = "rewrite-proposals.jsonl"
#: Directory of the recorded S′ files (``<sha256>.json``), in the output directory.
PROPOSALS_DIR = "rewrite-proposals"
TASK_SCHEMA = "autoeif_rewrite_task_v1"
PROMPT_VERSION = "runtime_rewrite_v1"
#: One proposal per run: the slot asks the proposer once.
MAX_REWRITE_PROPOSALS = 1
#: The reply bound of every runtime proposal (``execution._closed_json``); S′
#: inside it is then held to the spec parser's own bounds.
MAX_REPLY_BYTES = 131072
REPLY_KEYS = ("problem_sha256", "rewritten_spec")

#: The baseline verdicts for which AutoEIF "cannot handle" S.
ELIGIBLE_VERDICTS = (Verdict.DERIVATION_FAILED, Verdict.FORMAL_VERIFICATION_UNSUPPORTED)
#: ``NUMERICALLY_VERIFIED_ONLY`` is eligible too, but only when it is the
#: numerically-verified-without-a-proof-route case (:func:`_no_route_only`).
NO_ROUTE_CODE = "NO_PROOF_ROUTE"
#: Refusal codes of an eligible verdict that are not a refusal by AutoEIF: the
#: caller disabled the formal layer, or Lean is not available here.
_NOT_A_KERNEL_REFUSAL = ("FORMAL_CHECKING_DISABLED", "LEAN_UNAVAILABLE")

NOT_OFFERED = "REWRITE_NOT_OFFERED"
INFRASTRUCTURE_FAILURE = "REWRITE_INFRASTRUCTURE_FAILURE"
REJECTED = "REWRITE_REJECTED"
UNCONFIRMED = "REWRITE_UNCONFIRMED"
MISMATCH = "REWRITE_MISMATCH"
NOT_CERTIFIED = "REWRITE_NOT_CERTIFIED"
CONFIRMED_CERTIFIED = "REWRITE_CONFIRMED_CERTIFIED"
STATUSES = (NOT_OFFERED, INFRASTRUCTURE_FAILURE, REJECTED, UNCONFIRMED, MISMATCH, NOT_CERTIFIED,
            CONFIRMED_CERTIFIED)

#: The one line a certified rewrite always carries (fixed wording).
NOTICE_CERTIFIED = ("Certified for the rewritten problem shown below; that it is equivalent to your "
                    "original problem is NOT proved — you confirmed it.")
#: The line every other record that shows an S′ carries.
NOTICE_UNCERTIFIED = ("The rewritten problem shown below was proposed by a model; that it is equivalent "
                      "to your original problem is NOT proved. Confirm it yourself.")

#: ``outcome`` of a confirmed rewrite whose run on S′ is not certified: it is
#: recorded, never presented as an answer.
OUTCOME_NOT_CERTIFIED = "proposal, not certified"
OUTCOME_CERTIFIED = "certified for the rewritten problem"

_INSTRUCTIONS = """\
You are given a typed statistical problem S that AutoEIF cannot handle, and the
module and reason code of its refusal. AutoEIF derives efficient influence
functions and certifies them in Lean.

Return one typed problem S' that you claim is the same statistical question in
a form the system supports. S' must be written in the input grammar below and
must differ from S. Nothing you write is trusted: S' is parsed by the same
parser as a hand-written problem, it is shown to the user next to S, and it is
used only if the user confirms that S' is their problem. A certificate for S'
says nothing about whether S' equals S.

Reply with exactly one JSON object and nothing else:
  {"problem_sha256": "<copy the problem_sha256 of the task>",
   "rewritten_spec": <S' as a JSON object, or null if you know no such S'>}
"""


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def problem_view(spec: ProblemSpec) -> dict[str, Any]:
    """``{"sha256", "spec"}``: the exact record and its hash (``execution._sha``)."""
    record = spec_record(spec)
    return {"sha256": execution._sha(record), "spec": record}


def _no_route_only(result: Any, record: Mapping[str, Any] | None) -> bool:
    """A ``NUMERICALLY_VERIFIED_ONLY`` that exists because no Lean proof route does.

    The refusal record already separates the causes (``FORMAL_CHECKING_DISABLED``
    for ``--no-formal``, ``LEAN_UNAVAILABLE`` for a host without Lean); the
    remaining ``NO_PROOF_ROUTE`` is required to have no route attached and no
    Lean run (``route`` empty, ``formal`` ``None``), so a route that exists is
    never mistaken for a missing one.
    """
    return (result.verdict == Verdict.NUMERICALLY_VERIFIED_ONLY and record is not None
            and record["reason_code"] == NO_ROUTE_CODE
            and not getattr(result, "route", "") and getattr(result, "formal", None) is None)


def eligibility(result: Any) -> tuple[bool, dict[str, Any]]:
    """``(eligible, why)`` for a baseline ``PipelineResult``.

    ``why`` carries the refusal record (``None`` when certified) and, when not
    eligible, a bounded ``reason_code``.
    """
    record = refusals.from_result(result)
    if execution._certified(result):
        return False, {"refusal": None, "reason_code": "BASELINE_CERTIFIED"}
    verdict = result.verdict
    if verdict not in ELIGIBLE_VERDICTS and not _no_route_only(result, record):
        return False, {"refusal": record, "reason_code": "VERDICT_NOT_ELIGIBLE_" + str(verdict)}
    if record is not None and record["reason_code"] in _NOT_A_KERNEL_REFUSAL:
        return False, {"refusal": record, "reason_code": "NOT_A_KERNEL_REFUSAL_" + record["reason_code"]}
    return True, {"refusal": record, "reason_code": None}


def rewrite_task(spec: ProblemSpec, refusal: Mapping[str, Any]) -> dict[str, Any]:
    """The data the proposer receives: S, its hash, the refusal's module and code."""
    view = problem_view(spec)
    return {"schema": TASK_SCHEMA, "problem_sha256": view["sha256"], "problem": view["spec"],
            "refusal": {"module": refusal["module"], "reason_code": refusal["reason_code"]}}


def rewrite_prompt(task: Mapping[str, Any]) -> str:
    """The fixed prompt ``runtime_rewrite_v1`` for one task."""
    from .nl import _grammar_reference

    # The grammar is fixed here rather than read from `grammar_reference()`:
    # `runtime_rewrite_v1` keeps its bytes when a translation prompt lists more fields.
    return "\n".join([f"AutoEIF rewrite request ({PROMPT_VERSION}).", "", _INSTRUCTIONS,
                      "TASK", json.dumps(task, sort_keys=True, indent=2, ensure_ascii=False), "",
                      _grammar_reference(include_expression=True)])


def parse_reply(text: Any, problem_sha256: str) -> ProblemSpec | None:
    """S′ from a reply (``None`` when the proposer declined).

    Raises ``ValueError``/``TypeError`` (``SpecError`` and ``ProposalError``
    are ``ValueError``) for any reply outside the contract.
    """
    parsed = parse_reply_with_source(text, problem_sha256)
    return None if parsed is None else parsed[0]


def parse_reply_with_source(text: Any, problem_sha256: str) -> tuple[ProblemSpec, dict[str, Any]] | None:
    """Like :func:`parse_reply`, also returning the JSON object the parser accepted.

    That object is the typed request S′ was read from. :func:`record_proposal`
    saves it, because it parses back to the same S′ (``spec_record`` renders
    some estimand parameters, such as ``levels`` or polynomial terms, as display
    text that the parser does not accept).
    """
    value = execution._closed_json(text, max_bytes=MAX_REPLY_BYTES)
    if set(value) != set(REPLY_KEYS):
        raise ValueError("rewrite reply must have exactly the keys " + ", ".join(REPLY_KEYS))
    if value["problem_sha256"] != problem_sha256:
        raise _BindingError("rewrite reply is bound to another problem")
    rewritten = value["rewritten_spec"]
    if rewritten is None:
        return None
    if type(rewritten) is not dict:
        raise ValueError("rewritten_spec must be a JSON object or null")
    spec = ProblemSpec.from_dict(rewritten)
    spec.validate()
    return spec, rewritten


class _BindingError(ValueError):
    pass


def _adopted(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """``assisted`` / ``provenance`` of the adopted result.

    The adopted result is S′'s only for a confirmed, certified rewrite; in
    every other case it is the original result for S. The record's own
    ``refusal`` stays the original refusal that made S eligible.
    """
    from .assist_provenance import block_of

    block = block_of(envelope)
    return {"assisted": block["assisted"], "provenance": block["provenance"]}


def _proposal_file(directory: Path, sha256: str) -> Path:
    return directory / PROPOSALS_DIR / f"{sha256}.json"


def record_proposal(directory: str | Path, *, original_sha256: str, rewritten: Mapping[str, Any],
                    prompt_sha256: str, receipt: Mapping[str, Any], provider_name: str | None = None,
                    accepted: Mapping[str, Any] | None = None) -> Path:
    """Save S′ (the typed request it was parsed from) and one index row; returns the S′ file.

    The file holds the JSON object the spec parser accepted for S′ (no other
    reply text; ``accepted``, else ``rewritten["spec"]``), and it is checked to
    parse back to the hash ``rewritten["sha256"]``. The row holds hashes and
    the proposer's names. Pass the file back unchanged with ``--confirmed-spec``.
    """
    from datetime import datetime, timezone

    from .assist_records import _proposal_hashes, append

    base = Path(directory)
    payload = dict(rewritten["spec"] if accepted is None else accepted)
    again = ProblemSpec.from_dict(json.loads(json.dumps(payload)))
    again.validate()
    if problem_view(again)["sha256"] != rewritten["sha256"]:
        raise ValueError("the rewritten problem does not round-trip through its saved file; nothing was recorded")
    path = _proposal_file(base, rewritten["sha256"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    _, reply_sha = _proposal_hashes(receipt.get("final_text"))
    append(base / PROPOSALS_INDEX, [{
        "schema": PROPOSAL_SCHEMA, "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "problem_sha256": original_sha256, "prompt_version": PROMPT_VERSION, "prompt_sha256": prompt_sha256,
        "rewritten_sha256": rewritten["sha256"], "rewritten_spec_file": str(path.relative_to(base)),
        "reply_sha256": reply_sha,
        "proposer": {"provider": provider_name, "requested_model": receipt.get("requested_model"),
                     "resolved_model": receipt.get("resolved_model")}}])
    return path


def recorded_proposal(directory: str | Path, *, original_sha256: str,
                      rewritten_sha256: str) -> dict[str, Any] | None:
    """The index row of a recorded proposal S′ for S, or ``None``.

    Matches the hash of S, the prompt version and the hash of S′; the S′ file
    must still exist and hash to the same value.
    """
    from .assist_records import read

    base = Path(directory)
    for row in reversed(read(base / PROPOSALS_INDEX)):
        if (row.get("schema") == PROPOSAL_SCHEMA and row.get("problem_sha256") == original_sha256
                and row.get("prompt_version") == PROMPT_VERSION
                and row.get("rewritten_sha256") == rewritten_sha256):
            path = _proposal_file(base, rewritten_sha256)
            try:
                saved = ProblemSpec.from_dict(json.loads(path.read_text(encoding="utf-8")))
                saved.validate()
            except (OSError, ValueError, TypeError):
                continue
            if problem_view(saved)["sha256"] == rewritten_sha256:
                return dict(row)
    return None


def _side_by_side(original: Mapping[str, Any], rewritten: Mapping[str, Any] | None) -> dict[str, Any]:
    return {"original": dict(original), **({"rewritten": dict(rewritten)} if rewritten else {})}


def rewrite_and_execute(spec: ProblemSpec, *, provider=None, confirmed_spec: dict | None = None,
                        artifact_dir: str | Path = "artifacts", **pipeline_options) -> dict[str, Any]:
    """Run S; on an eligible refusal ask for S′; run S′ only once confirmed.

    Without ``confirmed_spec``: ``provider`` (any object with
    ``request(prompt) -> ProviderReply``) is asked once and an accepted S′ is
    recorded under ``artifact_dir``. With ``confirmed_spec``: no provider is
    asked; the confirmed spec must be a proposal recorded under
    ``artifact_dir`` for this S. ``pipeline_options`` go to both pipeline runs
    unchanged (e.g. ``skip_formal``). A malformed ``confirmed_spec`` raises,
    as in ``translate_and_execute``.
    """
    if provider is None and confirmed_spec is None:
        raise ValueError("a rewrite proposal requires an explicit provider")
    base = Path(artifact_dir)
    baseline = execution.execute(spec, mode="deterministic-only", artifact_dir=base / "original",
                                 **pipeline_options)
    original = problem_view(spec)
    head = {"schema": SCHEMA, "prompt_version": PROMPT_VERSION,
            "max_rewrite_proposals": MAX_REWRITE_PROPOSALS}
    baseline_record = baseline.to_dict()
    eligible, why = eligibility(baseline.selected)
    if not eligible:
        return {"status": NOT_OFFERED, **head, "reason_code": why["reason_code"],
                "problems": _side_by_side(original, None), "refusal": why["refusal"],
                "original_execution": baseline_record, "provider_calls": 0, **_adopted(baseline_record),
                **taxonomy.failure("NOT_ELIGIBLE", "eligibility", why["reason_code"])}
    refusal = why["refusal"]
    task = rewrite_task(spec, refusal)
    prompt = rewrite_prompt(task)
    head.update({"prompt_sha256": _sha_text(prompt), "refusal": refusal})
    if confirmed_spec is not None:
        return _confirmed(spec, confirmed_spec, base, head, original, baseline_record, pipeline_options)

    def stands(status: str, label: Mapping[str, str], **extra: Any) -> dict[str, Any]:
        # The original result for S stands; no S′ was obtained.
        return {"status": status, **head, "problems": _side_by_side(original, None),
                "original_execution": baseline_record, **_adopted(baseline_record), **extra, **label}

    from .assist_records import proposer_of
    from .runtime_providers import ProviderLimit, ProviderNotRun, ProviderTransportError
    try:
        reply = provider.request(prompt)
    except (ProviderNotRun, ProviderTransportError) as exc:
        if isinstance(exc, ProviderLimit) and exc.last_reply is not None:
            reply = exc.last_reply
        else:
            return stands(INFRASTRUCTURE_FAILURE, taxonomy.classify_provider_exception(exc),
                          reason=str(exc)[:400], provider_calls=1)
    receipt = asdict(reply)
    if not reply.ok:
        return stands(INFRASTRUCTURE_FAILURE, taxonomy.classify_provider_reply(reply) or {},
                      provider=receipt, provider_calls=1)
    try:
        parsed = parse_reply_with_source(reply.final_text, original["sha256"])
    except _BindingError as exc:
        return stands(REJECTED, taxonomy.failure("MODEL_BINDING_ERROR", "binding", "REWRITE_PROBLEM_SHA256_MISMATCH"),
                      reason=str(exc), provider=receipt, provider_calls=1)
    except (ValueError, TypeError, RecursionError) as exc:
        lenient = taxonomy.nonsemantic_wrapper(reply.final_text,
                                               lambda inner: parse_reply(inner, original["sha256"]))
        label = (taxonomy.failure("ADAPTER_NONSEMANTIC_REJECT", "translation", lenient) if lenient is not None
                 else taxonomy.failure("MODEL_MALFORMED", "translation", "REWRITE_" + type(exc).__name__))
        return stands(REJECTED, label, reason=str(exc)[:400], provider=receipt, provider_calls=1)
    if parsed is None:
        return stands(REJECTED, taxonomy.failure("UNVERIFIED_AGREEMENT", "translation", "MODEL_DECLINED_REWRITE"),
                      reason="the proposer returned no rewritten problem", provider=receipt, provider_calls=1)
    rewritten_spec, accepted_object = parsed
    rewritten = problem_view(rewritten_spec)
    if rewritten["sha256"] == original["sha256"]:
        return stands(REJECTED, taxonomy.failure("MODEL_INCORRECT", "translation", "REWRITE_IDENTICAL_TO_ORIGINAL"),
                      reason="the rewritten problem is the original problem", provider=receipt, provider_calls=1)
    saved = record_proposal(base, original_sha256=original["sha256"], rewritten=rewritten,
                            prompt_sha256=str(head["prompt_sha256"]), receipt=receipt,
                            provider_name=proposer_of(provider)["provider"], accepted=accepted_object)
    return {"notice": NOTICE_UNCERTIFIED, "status": UNCONFIRMED, **head,
            "problems": _side_by_side(original, rewritten), "provider": receipt, "provider_calls": 1,
            **_adopted(baseline_record), "rewritten_spec_file": str(saved),
            "reason": "nothing has been run on the rewritten problem; if it is your problem, re-run with "
                      f"--confirmed-spec {saved} and the same --out-dir. The original result for your "
                      "problem stands",
            "original_execution": baseline_record,
            **taxonomy.failure("UNVERIFIED_AGREEMENT", "translation_validation", "REWRITE_UNCONFIRMED")}


def _confirmed(spec: ProblemSpec, confirmed_spec: dict, base: Path, head: dict[str, Any],
               original: Mapping[str, Any], baseline_record: dict[str, Any],
               pipeline_options: Mapping[str, Any]) -> dict[str, Any]:
    """The confirmed run: no proposer is asked; only a recorded S′ is run."""
    confirmed = ProblemSpec.from_dict(confirmed_spec)
    confirmed.validate()
    rewritten = problem_view(confirmed)
    recorded = recorded_proposal(base, original_sha256=original["sha256"], rewritten_sha256=rewritten["sha256"])
    if recorded is None:
        return {"notice": NOTICE_UNCERTIFIED, "status": MISMATCH, **head,
                "problems": _side_by_side(original, None), "confirmed_sha256": rewritten["sha256"],
                "provider_calls": 0, **_adopted(baseline_record),
                "reason": "the confirmed spec is not a rewrite recorded for this problem by an earlier "
                          f"unconfirmed run in {base} (same problem, prompt {PROMPT_VERSION}); nothing was run",
                "original_execution": baseline_record,
                **taxonomy.failure("UNVERIFIED_AGREEMENT", "translation_validation",
                                   "REWRITE_NOT_A_RECORDED_PROPOSAL")}
    shown = {**head, "problems": _side_by_side(original, rewritten), "recorded_proposal": recorded,
             "provider_calls": 0, **_adopted(baseline_record)}
    answer = execution.execute(confirmed, mode="deterministic-only", artifact_dir=base / "rewritten",
                               **pipeline_options)
    answer.problem = "rewrite"
    rewritten_record = answer.to_dict()
    if not execution._certified(answer.selected):
        # Design rule: a confirmed rewrite counts only with a Lean certificate.
        # Otherwise it is "proposal, not certified" and is not an answer; the
        # original result for S (reported first) and its exit stand.
        return {"notice": NOTICE_UNCERTIFIED, "status": NOT_CERTIFIED, **shown,
                "outcome": OUTCOME_NOT_CERTIFIED, "answer": "original", "certified_problem_sha256": None,
                "original_execution": baseline_record, "rewritten_execution": rewritten_record,
                **taxonomy.classify_pipeline_result(rewritten_record["result"])}
    return {"notice": NOTICE_CERTIFIED, "status": CONFIRMED_CERTIFIED, **shown, **_adopted(rewritten_record),
            "outcome": OUTCOME_CERTIFIED, "answer": "rewritten", "certified_problem_sha256": rewritten["sha256"],
            "original_execution": baseline_record, "rewritten_execution": rewritten_record,
            **taxonomy.classify_pipeline_result(rewritten_record["result"])}


# Exit code -------------------------------------------------------------------

#: A confirmed, certified rewrite: the kernel accepted S′, the link S ≡ S′ is
#: undischarged (the meaning exit 12 already has). Never 0.
EXIT_CONFIRMED_CERTIFIED = 12
#: Shown for confirmation / confirmed spec differs (as ``interpret``).
EXIT_UNCONFIRMED = 11


def exit_code(record: Mapping[str, Any]) -> int:
    """The CLI exit of a rewrite record; the original result's exit otherwise."""
    from .execution_cli import _execution_exit

    status = record["status"]
    if status == CONFIRMED_CERTIFIED:
        return EXIT_CONFIRMED_CERTIFIED
    if status in (UNCONFIRMED, MISMATCH):
        return EXIT_UNCONFIRMED
    return _execution_exit(record["original_execution"])


# Report ----------------------------------------------------------------------

def _pretty(record: Mapping[str, Any]) -> list[str]:
    return json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False).splitlines()


def markdown(record: Mapping[str, Any]) -> str:
    """``rewrite-report.md``: the notice first, then S and S′ side by side."""
    problems = record["problems"]
    original, rewritten = problems["original"], problems.get("rewritten")
    lines = [f"# AutoEIF rewrite: {record['status']}", ""]
    if "notice" in record:
        lines += [f"**{record['notice']}**", ""]
    if record.get("assisted"):
        from .assist_provenance import markdown_lines

        lines += markdown_lines({"assisted": True, "provenance": record["provenance"], "refusal": None})
    base = record["original_execution"]
    lines += [f"Original result for your problem S: `{base['status']}`"
              + (f" (refusal: module `{record['refusal']['module']}`, reason `{record['refusal']['reason_code']}`)"
                 if record.get("refusal") else ""), ""]
    executed = record.get("rewritten_execution")
    if executed is not None and record["status"] == CONFIRMED_CERTIFIED:
        lines += [f"Result for the rewritten problem S′: `{executed['status']}` — the certificate is for S′ only.", ""]
    elif executed is not None:
        lines += [f"Rewrite: {OUTCOME_NOT_CERTIFIED} (the run on S′ ended `{executed['status']}`). It is not "
                  "an answer; the original result for your problem stands.", ""]
    elif record["status"] == UNCONFIRMED:
        lines += ["Nothing has been run on S′. If S′ is your problem, re-run with "
                  f"`--confirmed-spec {record.get('rewritten_spec_file')}` and the same `--out-dir`.", ""]
    elif record["status"] == MISMATCH:
        lines += [f"The confirmed spec (`{record.get('confirmed_sha256')}`) is not a rewrite recorded for "
                  "this problem; nothing has been run on it.", ""]
    else:
        lines += [f"No rewritten problem: `{record.get('failure_detail_code')}`. The original result stands.", ""]
        from .failure_taxonomy import provider_rejection, rejection_text

        rejection = provider_rejection({**record, "stage": "rewrite"})
        if rejection is not None:
            lines += [f"The provider refused the request: {rejection_text(rejection)} "
                      f"(reason code `{rejection['failure_category']}` / `{rejection['failure_detail_code']}`).", ""]
    lines += ["| | S (your problem) | S′ (rewritten) |", "|---|---|---|",
              f"| sha256 | `{original['sha256']}` | " + (f"`{rewritten['sha256']}` |" if rewritten else "— |"), ""]
    left = _pretty(original["spec"])
    if rewritten is None:
        lines += ["## S (your problem)", "", "```json", *left, "```", ""]
        return "\n".join(lines)
    right = _pretty(rewritten["spec"])
    width = max(len(line) for line in left)
    pairs = zip_longest(left, right, fillvalue="")
    lines += ["## S and S′ side by side", "", "```text",
              f"{'S (your problem)'.ljust(width)} | S′ (rewritten)",
              f"{'-' * width}-+-{'-' * max(len(line) for line in right)}",
              *[f"{a.ljust(width)} | {b}".rstrip() for a, b in pairs], "```", "",
              "## Differences (S → S′)", "", "```diff",
              *difflib.unified_diff(left, right, "S", "S′", lineterm="", n=2), "```", ""]
    return "\n".join(lines)


# Assist record -----------------------------------------------------------------

def assist_rows(record: Mapping[str, Any], *, proposer: Mapping[str, Any], run_id: str | None = None,
                commit: str | None = None) -> list[dict[str, Any]]:
    """One ``rewrite`` row per proposal (hashes only), and one
    ``rewrite_confirmed`` row when a recorded S′ was run; else ``[]``."""
    from .assist_records import _proposal_hashes, _row

    recorded = record.get("recorded_proposal") if isinstance(record.get("recorded_proposal"), Mapping) else None
    if not record.get("provider_calls") and recorded is None:
        return []
    if commit is None:
        from .bundle import autoeif_commit

        commit = autoeif_commit()
    receipt = record.get("provider") if isinstance(record.get("provider"), Mapping) else None
    _, reply_sha = _proposal_hashes((receipt or {}).get("final_text"))
    if recorded is not None:
        reply_sha = recorded.get("reply_sha256")
        proposer = {**dict(recorded.get("proposer") or {}), **{k: v for k, v in proposer.items() if v}}
    rewritten = record["problems"].get("rewritten")
    executed = record.get("rewritten_execution")
    checked = (executed or {}).get("result") or {}
    scope = checked.get("proof_scope")
    scope = scope if isinstance(scope, Mapping) else {}
    return [_row(run_id=run_id or uuid.uuid4().hex, stage="rewrite_confirmed" if recorded else "rewrite",
                 slot="rewrite",
                 problem_sha256=record["problems"]["original"]["sha256"], why=record.get("refusal"),
                 proposer=proposer, receipt=receipt, prompt_version=PROMPT_VERSION,
                 prompt_sha256=(recorded or record).get("prompt_sha256"),
                 proposal_sha256=rewritten["sha256"] if rewritten else None, reply_sha256=reply_sha,
                 outcome=record, verdict=checked.get("verdict") or record["status"],
                 certification_basis=scope.get("certification_basis"), final_verdict=record["status"],
                 accepted=record["status"] == CONFIRMED_CERTIFIED, commit=commit)]


# CLI -------------------------------------------------------------------------

def run_cli(args) -> int:
    """``autoeif execute --rewrite [--confirmed-spec FILE]``.

    Prints the JSON record (``--output`` saves it), writes
    ``<out-dir>/rewrite-report.md`` and appends the assist-record rows to
    ``<out-dir>/assist-records.jsonl``. The proposing run needs
    ``--mode deterministic-first --provider-config``; the confirmed run asks
    no proposer (a provider configuration, if given, is not used).
    """
    import sys

    from .execution_cli import _provider, _read, _record_assist, _write
    from .runtime_providers import ProviderNotRun, ProviderTransportError
    try:
        if not args.rewrite:
            raise ValueError("--confirmed-spec on execute requires --rewrite")
        if args.mode != "deterministic-first" and not args.confirmed_spec:
            raise ValueError("--rewrite requires --mode deterministic-first and --provider-config")
        if args.mode == "candidate-proposal-track":
            raise ValueError("--rewrite does not combine with candidate-proposal-track")
        if args.candidate_proposal or args.proof_proposal:
            raise ValueError("--rewrite does not combine with --candidate-proposal or --proof-proposal")
        # The confirmed run never asks a proposer.
        provider = None if args.confirmed_spec else _provider(args.provider_config, args.mode)
        spec = ProblemSpec.from_dict(_read(args.spec))
        spec.validate()
        record = rewrite_and_execute(spec, provider=provider,
                                     confirmed_spec=_read(args.confirmed_spec) if args.confirmed_spec else None,
                                     artifact_dir=args.out_dir, skip_formal=args.no_formal)
        _write(record, args.output)
        report = Path(args.out_dir) / "rewrite-report.md"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(markdown(record) + "\n", encoding="utf-8")
        if "notice" in record:
            print(record["notice"], file=sys.stderr)
        from .execution_cli import _note_rejections
        _note_rejections({**record, "stage": "rewrite"})
        from .assist_records import proposer_of
        _record_assist(args.out_dir, lambda: assist_rows(
            record, proposer=proposer_of(provider) if provider is not None else {}))
        return exit_code(record)
    except (ProviderNotRun, ProviderTransportError) as exc:
        _write({"status": "NOT_RUN", "reason": str(exc), "provider_calls": 0}, args.output)
        return 14
    except (ValueError, TypeError, OSError) as exc:
        _write({"status": "INVALID_INPUT", "reason": str(exc)}, args.output)
        return 2
