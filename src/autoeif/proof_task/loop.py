"""The automated proof loop for the target-derivative task (``--target-derivative-proof-assist``).

``autoeif proof-task emit`` writes a FROZEN Lean theorem and ``check`` accepts any
proof of it that the Lean kernel accepts. This module closes the gap for a user
who has no prover at hand: it plugs a configured LLM provider into that same
intake and runs the loop itself,

    prompt -> model reply -> splice into the frozen file -> ``check_proof`` ->
    bounded summary of the Lean errors -> next prompt,

and accepts ONLY on an ACCEPTED result of ``check_proof``, the same check
``proof-task check`` runs.

What the model controls, and what it does not:

* it returns the text of the PROOF REGION (JSON field ``proof_region``) and nothing
  else; the system splices ``frozen prefix + region + frozen suffix`` itself, so
  nothing the model writes can change the statement, the hypotheses, the definition
  of Ψ, the joined theorem, the declared type or the axiom prints;
* the reply is not inspected beyond what the contract of the transport needs (a JSON
  object with a string ``proof_region``) and beyond what ``check_proof`` does anyway
  (byte identity outside the region, the lexical refusals, the runner's audit). The
  echoed ``task_sha256`` is recorded as a diagnostic only. Nothing here reads the
  proof to decide whether it is acceptable.

Rounds are resumable and idempotent: every round has its own directory
(``<task dir>/loop/round-NN/``) holding the prompt, the provider's reply, the
spliced ``Proof.lean``, the check result, the feedback and ``round.json``. A rerun
with the same out-dir reuses a finished round without asking the model or running
Lean; a round that has a reply but no check result re-checks it; a stored
acceptance is NEVER trusted: its ``Proof.lean`` is checked again.

Each round compiles the file with Lean (several minutes and up to about 7 GB of
memory), so the loop needs a machine with that much free memory and the pinned Lean
environment, like ``proof-task check``.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .. import failure_taxonomy as taxonomy
from . import feedback as _feedback
from . import prompt as _prompt
from .task import CheckResult, Task, TaskError

OPTION = "--target-derivative-proof-assist"
ROUND_STAGE_PREFIX = "target_derivative_proof_round_"
LOOP_DIRNAME = "loop"
DEFAULT_ROUNDS = 6
MAX_ROUNDS_CAP = 20
DEFAULT_WALL_S = 7200
DEFAULT_CHECK_TIMEOUT_S = 3600
#: Stop after this many ENDPOINT failures IN A ROW (a dead endpoint would otherwise burn every round).
MAX_CONSECUTIVE_PROVIDER_FAILURES = 3
#: A provider that did not RUN (nothing was sent) for a reason that is about the sandbox start, not about the
#: configuration, is asked again, a few times, before the round is given up: the sandbox proxy can miss its start
#: deadline when several wrappers start at once ("CALLCAP_UNAVAILABLE ... NOT_RUN before the command
#: started"). Each retry is a counted attempt of the provider ledger.
TRANSIENT_NOT_RUN = ("CALLCAP_UNAVAILABLE",)
NOT_RUN_RETRIES = 3
NOT_RUN_BACKOFF_S = 20
#: Provider failures that say something about the model's reply rather than about the endpoint: they never stop
#: the loop early (every round is spent).
MODEL_CAUSED_FAILURES = ("INFRA_OUTPUT_LIMIT", "MODEL_MALFORMED")
#: ... and a reply that did not fit ONE upstream request (the Claude Code CLI asked for a second request, e.g. to
#: continue a response that hit its output limit, and the callcap bound of one inference per call refused it).
MODEL_CAUSED_DETAILS = ("CALLCAP_EXHAUSTED",)
#: A proof region is a few hundred kilobytes at most; the reply is parsed under this bound.
_MAX_REPLY_BYTES = 4 * 1024 * 1024

#: The reply schema handed to the provider (the same strict-JSON mechanism the other slots use).
REPLY_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {"task_sha256": {"type": "string"}, "proof_region": {"type": "string"}},
    "required": ["task_sha256", "proof_region"], "additionalProperties": False,
}

#: Providers whose transport cannot carry the reply schema at ONE upstream request per call. The Claude Code CLI
#: implements a schema through a synthetic tool: when the model answers in text, or after its tool call, the CLI
#: sends a second ``/v1/messages`` request, which the callcap bound of one inference per call refuses (this yields
#: ``CALLCAP_EXHAUSTED`` on a long proof prompt and the reply of the first request is lost). They are asked
#: without a schema; the output contract in the prompt is the same and the reply is parsed the same strict way.
SCHEMALESS_PROVIDERS = ("claude_subscription",)


def reply_schema_for(provider: Any) -> Optional[Dict[str, Any]]:
    name = getattr(getattr(provider, "config", None), "provider", None)
    return None if name in SCHEMALESS_PROVIDERS else REPLY_SCHEMA


# round outcomes ----------------------------------------------------------------------------
ACCEPTED = "ACCEPTED"
NOT_ACCEPTED = "NOT_ACCEPTED"
MALFORMED_REPLY = "MALFORMED_REPLY"
PROVIDER_FAILED = "PROVIDER_FAILED"
NOT_DISPATCHED = "NOT_DISPATCHED"
NOT_DECIDED = "NOT_DECIDED"                       # the check could not decide (toolchain, timeout, no sandbox)


class LoopOptionsError(ValueError):
    """An option of the loop is out of range."""


@dataclass(frozen=True)
class LoopOptions:
    """Limits of one loop. ``max_rounds`` counts the rounds of the out-dir, resumed ones included."""

    max_rounds: int = DEFAULT_ROUNDS
    #: Total wall-clock budget of one invocation (provider calls and Lean checks); a round is not
    #: started once it is spent, and a started round's Lean timeout is cut to what is left.
    wall_s: int = DEFAULT_WALL_S
    check_timeout_s: int = DEFAULT_CHECK_TIMEOUT_S

    def validate(self) -> "LoopOptions":
        if type(self.max_rounds) is not int or not 1 <= self.max_rounds <= MAX_ROUNDS_CAP:
            raise LoopOptionsError(f"--max-proof-rounds must be an integer in 1..{MAX_ROUNDS_CAP}")
        if type(self.wall_s) is not int or self.wall_s < 60:
            raise LoopOptionsError("--proof-loop-wall-s must be an integer >= 60")
        if type(self.check_timeout_s) is not int or self.check_timeout_s < 60:
            raise LoopOptionsError("the Lean check timeout must be an integer >= 60 seconds")
        return self


@dataclass
class RoundRecord:
    """One round, hashes and codes only (the texts are in the round directory)."""

    round: int
    outcome: str
    prompt_sha256: str
    prompt_bytes: int
    task_sha256: str
    headline: str = ""                  # one line: why it was not accepted
    reply_sha256: Optional[str] = None
    region_sha256: Optional[str] = None
    proof_sha256: Optional[str] = None
    task_echo: Optional[str] = None     # "match" | "mismatch" | "absent": diagnostic only
    lean_status: Optional[str] = None
    check_stage: Optional[str] = None
    error_count: Optional[int] = None
    failure: Dict[str, str] = field(default_factory=dict)
    usage: Optional[Dict[str, int]] = None
    requested_model: Optional[str] = None
    resolved_model: Optional[str] = None
    provider_s: Optional[float] = None
    check_s: Optional[float] = None
    resumed: bool = False
    provider_call: bool = False
    not_run_retries: int = 0            # provider asked again after a transient NOT_RUN (nothing had been sent)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LoopOutcome:
    accepted: bool
    stop: str                           # accepted | rounds_exhausted | wall_budget | provider_unavailable |
    #                                    verifier_unavailable | provider_failures | task_error | not_run
    reason: str                         # the last reason (what the not-obtained line quotes)
    rounds: List[RoundRecord] = field(default_factory=list)
    check: Optional[CheckResult] = None
    provider_calls: int = 0
    task_dir: Optional[Path] = None
    loop_dir: Optional[Path] = None
    seconds: float = 0.0

    @property
    def rounds_used(self) -> int:
        return len(self.rounds)


# small helpers -----------------------------------------------------------------------------
def _stderr_log(message: str) -> None:
    import sys

    print(message, file=sys.stderr, flush=True)


def _sha(data: str | bytes) -> str:
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8")).hexdigest()


def _write_atomic(path: Path, data: str | bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    os.replace(tmp, path)


def _read_json(path: Path) -> Optional[dict]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _round_dir(loop_dir: Path, k: int) -> Path:
    return loop_dir / f"round-{k:02d}"


def _headline(text: str, width: int = 200) -> str:
    one = " ".join(str(text).split())
    return one if len(one) <= width else one[: width - 3] + "..."


def provider_label(provider: Any) -> str:
    """``<provider>/<requested model>``, for the not-obtained line (never a credential)."""
    config = getattr(provider, "config", None)
    name = getattr(config, "provider", None) or type(provider).__name__
    model = getattr(config, "requested_model", None)
    return f"{name}/{model}" if model else str(name)


def parse_reply(text: str, task_sha256: str) -> tuple[Optional[str], Optional[str], Optional[dict]]:
    """``(region, task_echo, failure_label)`` of a reply text.

    The contract of the transport and nothing more: a JSON object (no duplicate keys) with a string
    ``proof_region`` and, optionally, ``task_sha256``. The echoed hash is returned as a diagnostic
    (``match`` / ``mismatch`` / ``absent``) and is never a reason to refuse: the region is spliced into the
    task of THIS run, so the echo binds nothing."""
    from ..execution import _closed_json

    try:
        proposal = _closed_json(text, max_bytes=_MAX_REPLY_BYTES)
    except (ValueError, TypeError) as exc:
        return None, None, taxonomy.classify_proposal_parse_failure(text, exc, lambda t: _closed_json(
            t, max_bytes=_MAX_REPLY_BYTES))
    if not set(proposal) <= {"task_sha256", "proof_region"} or "proof_region" not in proposal:
        return None, None, taxonomy.failure("MODEL_MALFORMED", "binding", "PROOF_REGION_KEYS")
    region = proposal["proof_region"]
    if type(region) is not str:
        return None, None, taxonomy.failure("MODEL_MALFORMED", "binding", "PROOF_REGION_NOT_A_STRING")
    try:
        region.encode("utf-8")
    except UnicodeEncodeError:
        return None, None, taxonomy.failure("MODEL_MALFORMED", "binding", "PROOF_REGION_NOT_UTF8")
    echo = proposal.get("task_sha256")
    return region, ("absent" if echo is None else "match" if echo == task_sha256 else "mismatch"), None


def splice(task: Task, region: str) -> tuple[bytes, str]:
    """``(Proof.lean bytes, region as spliced)``: the frozen prefix, the region, the frozen suffix.

    The one normalisation: a final newline is added when the region lacks one (the stub ends with one and
    the frozen suffix starts on a fresh line)."""
    if not region.endswith("\n"):
        region += "\n"
    return task.frozen.prefix + region.encode("utf-8") + task.frozen.suffix, region


# the loop ----------------------------------------------------------------------------------
class ProofLoop:
    """One loop for one task. ``check`` and ``clock`` are injectable for tests."""

    def __init__(self, task: Task, provider: Any, task_dir: Path | str, *, options: LoopOptions,
                 lean_config: Any = None, check: Optional[Callable[..., CheckResult]] = None,
                 clock: Callable[[], float] = time.monotonic,
                 log: Optional[Callable[[str], None]] = None):
        self.log = log if log is not None else _stderr_log
        self.task, self.provider, self.options = task, provider, options.validate()
        self.task_dir = Path(task_dir)
        self.loop_dir = self.task_dir / LOOP_DIRNAME
        self.lean_config, self.clock = lean_config, clock
        self._check_override = check
        self.static = _prompt.static_prompt(task)
        self.prefix_lines = task.frozen.prefix.count(b"\n")

    # -- prompt of a round, from the stored state of the one before ---------------------------
    def _previous(self, k: int) -> tuple[Optional[str], Optional[str], List[str]]:
        """``(region, feedback, history)`` of rounds ``1..k-1`` as stored.

        ``region`` is the most recent region the model produced; ``feedback`` is the summary of round ``k-1``;
        ``history`` has one line for every round before ``k-1``."""
        if k == 1:
            return None, None, []
        history: List[str] = []
        region = None
        for j in range(1, k):
            rd = _round_dir(self.loop_dir, j)
            rec = _read_json(rd / "round.json") or {}
            if (rd / "region.lean").is_file():
                region = (rd / "region.lean").read_text(encoding="utf-8")
            if j < k - 1:
                history.append(f"round {j}: {rec.get('outcome', '?')}; {rec.get('headline', '')}")
        last = _round_dir(self.loop_dir, k - 1) / "feedback.txt"
        feedback = last.read_text(encoding="utf-8") if last.is_file() else None
        return region, feedback, history

    def prompt_for(self, k: int) -> str:
        region, feedback, history = self._previous(k)
        return _prompt.build_prompt(self.task, round_index=k, static=self.static, previous_region=region,
                                    previous_feedback=feedback, history=history)

    # -- one round ------------------------------------------------------------------------------
    def _ask(self, k: int, prompt: str, rd: Path, rec: RoundRecord):
        """The provider's reply for round ``k`` (reused from the round directory when it is there)."""
        from ..runtime_providers import (
            ProviderLimit,
            ProviderNotRun,
            ProviderReply,
            ProviderTransportError,
        )

        stored = _read_json(rd / "reply.json")
        if stored and stored.get("prompt_sha256") == rec.prompt_sha256 and stored.get("reply", {}).get("status") == "PROPOSAL_RETURNED":
            try:
                reply = ProviderReply(**stored["reply"])
            except TypeError:
                reply = None
            if reply is not None:
                return reply, False, None
        _write_atomic(rd / "prompt.txt", prompt)
        t0 = self.clock()
        try:
            reply = self.provider.request(prompt, output_schema=reply_schema_for(self.provider))
            while (reply.status == "NOT_RUN" and reply.blocker in TRANSIENT_NOT_RUN
                   and rec.not_run_retries < NOT_RUN_RETRIES):
                rec.not_run_retries += 1
                time.sleep(NOT_RUN_BACKOFF_S * rec.not_run_retries)
                reply = self.provider.request(prompt, output_schema=reply_schema_for(self.provider))
        except ProviderLimit as exc:
            if exc.last_reply is None:
                rec.provider_s = round(self.clock() - t0, 3)
                return None, False, exc
            reply = exc.last_reply
        except (ProviderNotRun, ProviderTransportError) as exc:
            rec.provider_s = round(self.clock() - t0, 3)
            return None, False, exc
        rec.provider_s = round(self.clock() - t0, 3)
        _write_atomic(rd / "reply.json", json.dumps({"prompt_sha256": rec.prompt_sha256, "reply": asdict(reply)},
                                                    indent=1, sort_keys=True, allow_nan=False))
        return reply, True, None

    def _round(self, k: int, started: float) -> tuple[RoundRecord, Optional[CheckResult], Optional[str]]:
        """Run (or resume) round ``k``. Returns ``(record, check, stop)``: ``stop`` is a stop reason or None."""
        from ..runtime_providers import ProviderLimit

        rd = _round_dir(self.loop_dir, k)
        prompt = self.prompt_for(k)
        rec = RoundRecord(round=k, outcome=NOT_ACCEPTED, prompt_sha256=_sha(prompt),
                          prompt_bytes=len(prompt.encode("utf-8")), task_sha256=self.task.task_sha256,
                          requested_model=getattr(getattr(self.provider, "config", None), "requested_model", None))
        done = _read_json(rd / "round.json")
        if (done and done.get("prompt_sha256") == rec.prompt_sha256 and done.get("task_sha256") == rec.task_sha256
                and done.get("outcome") not in (ACCEPTED, PROVIDER_FAILED, NOT_DISPATCHED, NOT_DECIDED)
                and (rd / "feedback.txt").is_file()):
            # A finished round that was not an acceptance: reused as it is (a stored failure can only cause
            # more questions to the model, never an acceptance).
            fields = {k_: v for k_, v in done.items() if k_ in RoundRecord.__dataclass_fields__}
            fields["resumed"] = True
            fields["provider_call"] = False
            return RoundRecord(**fields), None, None
        rd.mkdir(parents=True, exist_ok=True)
        stored_accept = bool(done and done.get("outcome") == ACCEPTED and done.get("prompt_sha256") == rec.prompt_sha256
                             and (rd / "Proof.lean").is_file())
        reply = None
        proof_path = rd / "Proof.lean"
        region_text: Optional[str] = None
        if stored_accept:
            # Never trust a stored acceptance: the same Proof.lean goes through the check again.
            rec.resumed = True
            rec.proof_sha256 = _sha(proof_path.read_bytes())
            region_text = (rd / "region.lean").read_text(encoding="utf-8") if (rd / "region.lean").is_file() else ""
        else:
            reply, called, exc = self._ask(k, prompt, rd, rec)
            rec.provider_call = called
            if exc is not None:
                label = taxonomy.classify_provider_exception(exc)
                rec.failure = label
                rec.headline = _headline(f"the model request was not dispatched: {exc}")
                if isinstance(exc, ProviderLimit) or label.get("failure_stage") == "dispatch":
                    rec.outcome = NOT_DISPATCHED
                    self._finish(rd, rec, feedback=f"Round {k}: the model could not be asked ({rec.headline}).")
                    return rec, None, "provider_unavailable"
                rec.outcome = PROVIDER_FAILED
                self._finish(rd, rec, feedback=f"Round {k}: the model request failed ({exc}); no proof was checked. "
                                               "Return the complete proof region again.")
                return rec, None, None
            rec.usage, rec.resolved_model = reply.usage, reply.resolved_model
            if reply.status == "NOT_RUN":
                # The provider refused to run (no attestation, no callcap, a limit): nothing was sent, and
                # asking again cannot help.
                rec.outcome = NOT_DISPATCHED
                rec.failure = taxonomy.classify_provider_reply(reply) or {}
                rec.headline = _headline(f"the model was not run ({reply.blocker or 'NOT_RUN'})")
                self._finish(rd, rec, feedback=f"Round {k}: the model could not be asked ({rec.headline}).")
                return rec, None, "provider_unavailable"
            if not reply.ok:
                rec.outcome = PROVIDER_FAILED
                rec.failure = taxonomy.classify_provider_reply(reply) or {}
                code = rec.failure.get("failure_detail_code", reply.blocker or reply.status)
                rec.headline = _headline(f"the model request failed ({code})")
                cut = rec.failure.get("failure_category") == "INFRA_OUTPUT_LIMIT"
                note = ("your reply was CUT OFF by the output-token limit before it was complete, so nothing was "
                        "checked: think and write less, and return a complete, shorter proof region."
                        if cut else f"the model request failed ({code}); no proof was checked. Return the complete "
                                    "proof region again.")
                self._finish(rd, rec, feedback=f"Round {k}: {note}")
                return rec, None, None
            rec.reply_sha256 = _sha(reply.final_text)
            region, echo, bad = parse_reply(reply.final_text, self.task.task_sha256)
            rec.task_echo = echo
            if bad is not None:
                rec.outcome, rec.failure = MALFORMED_REPLY, bad
                rec.headline = _headline(f"the reply broke the output contract ({bad['failure_detail_code']})")
                self._finish(rd, rec, feedback=(
                    f"Round {k}: your reply did not follow the output contract ({bad['failure_detail_code']}): it "
                    "must be ONE JSON object with the string field `proof_region` (and `task_sha256`), nothing "
                    "else, no markdown fence around it. No proof was checked. Return it again."))
                return rec, None, None
            assert region is not None
            data, region_text = splice(self.task, region)
            rec.region_sha256 = _sha(region_text)
            _write_atomic(rd / "region.lean", region_text)
            _write_atomic(proof_path, data)
            rec.proof_sha256 = _sha(data)
        # the check, on the spliced file --------------------------------------------------------
        remaining = int(self.options.wall_s - (self.clock() - started))
        timeout = max(60, min(self.options.check_timeout_s, remaining)) if remaining > 0 else 60
        t1 = self.clock()
        work = rd / "check"
        try:
            check = self._check_fn()(self.task_dir, proof_path, task=self.task, lean_config=self.lean_config,
                                     timeout=timeout, work_dir=work)
        except TaskError as exc:
            rec.outcome, rec.headline = NOT_DECIDED, _headline(f"the task directory is damaged: {exc}")
            rec.check_s = round(self.clock() - t1, 3)
            self._finish(rd, rec, feedback=f"Round {k}: {rec.headline}")
            return rec, None, "task_error"
        rec.check_s = round(self.clock() - t1, 3)
        rec.lean_status, rec.check_stage = check.lean_status or None, check.stage
        _write_atomic(rd / "check.json", json.dumps(check.to_dict(), indent=1, sort_keys=True, ensure_ascii=False))
        shutil.rmtree(work / "_audit", ignore_errors=True)
        if check.accepted:
            rec.outcome, rec.failure = ACCEPTED, taxonomy.failure("CERTIFIED", "formal_check",
                                                                  "TARGET_DERIVATIVE_PROOF_ACCEPTED")
            rec.headline = "accepted by the Lean kernel under the `proof-task check` acceptance check"
            self._finish(rd, rec, feedback=f"Round {k}: ACCEPTED.")
            return rec, check, "accepted"
        res = getattr(check, "lean", None)
        messages = (_feedback.lean_messages(getattr(res, "stdout", ""), getattr(res, "stderr", ""))
                    if res is not None else [])
        rec.error_count = sum(m.severity == "error" for m in messages) if res is not None else None
        text = _feedback.check_feedback(check, prefix_lines=self.prefix_lines, region_text=region_text or "",
                                        round_index=k)
        errors = [m for m in messages if m.severity == "error"]
        if errors:
            rel = errors[0].line - self.prefix_lines
            first = errors[0].text.splitlines()[0] if errors[0].text else "error"
            rec.headline = _headline(f"{rec.error_count} Lean error(s); first at proof-region line {rel}: {first}")
        else:
            rec.headline = _headline(check.reason)
        if check.unavailable:
            rec.outcome = NOT_DECIDED
            rec.failure = taxonomy.failure("VERIFIER_INCOMPLETE", "formal_check", "LEAN_" + (check.lean_status or "UNAVAILABLE")
                                           + "_NOT_COMPLETED")
            self._finish(rd, rec, feedback=text)
            return rec, check, "verifier_unavailable"
        rec.outcome = NOT_ACCEPTED
        rec.failure = _check_failure(check)
        self._finish(rd, rec, feedback=text)
        return rec, check, None

    def _check_fn(self) -> Callable[..., CheckResult]:
        """``check_proof``, looked up when used (so a test can replace it); never anything else."""
        if self._check_override is not None:
            return self._check_override
        from . import task as _task

        return _task.check_proof

    def _finish(self, rd: Path, rec: RoundRecord, *, feedback: str) -> None:
        _write_atomic(rd / "feedback.txt", feedback)
        _write_atomic(rd / "round.json", json.dumps(rec.to_dict(), indent=1, sort_keys=True, allow_nan=False))

    # -- the loop ------------------------------------------------------------------------------
    def run(self) -> LoopOutcome:
        self.loop_dir.mkdir(parents=True, exist_ok=True)
        started = self.clock()
        out = LoopOutcome(False, "rounds_exhausted", "", task_dir=self.task_dir, loop_dir=self.loop_dir)
        consecutive_failures = 0
        for k in range(1, self.options.max_rounds + 1):
            if self.clock() - started >= self.options.wall_s and k > 1:
                out.stop, out.reason = "wall_budget", (f"the wall-time budget of {self.options.wall_s} s of the loop "
                                                       "was spent")
                break
            self.log(f"[proof loop] round {k}/{self.options.max_rounds}: starting"
                     + (" (finished earlier rounds are reused)" if k == 1 and _round_dir(self.loop_dir, 1).exists() else ""))
            rec, check, stop = self._round(k, started)
            self.log(f"[proof loop] round {k}/{self.options.max_rounds}: {rec.outcome}"
                     + (" (resumed)" if rec.resumed else "")
                     + (f"; model {rec.provider_s} s" if rec.provider_s is not None else "")
                     + (f"; check {rec.check_s} s" if rec.check_s is not None else "")
                     + (f"; {rec.headline}" if rec.headline else ""))
            out.rounds.append(rec)
            out.provider_calls += int(rec.provider_call)
            out.reason = rec.headline
            if (rec.outcome == PROVIDER_FAILED and rec.failure.get("failure_category") not in MODEL_CAUSED_FAILURES
                    and rec.failure.get("failure_detail_code") not in MODEL_CAUSED_DETAILS):
                consecutive_failures += 1
            else:
                # A reply cut off by the output limit (a thinking model that spent its whole budget) is the
                # model's failure, not a dead endpoint: the round counts and the loop goes on.
                consecutive_failures = 0
            if stop == "accepted":
                out.accepted, out.stop, out.check, out.reason = True, "accepted", check, ""
                break
            if stop is not None:
                out.stop, out.check = stop, check
                break
            if consecutive_failures >= MAX_CONSECUTIVE_PROVIDER_FAILURES:
                out.stop = "provider_failures"
                out.reason = f"{consecutive_failures} model requests in a row failed: {rec.headline}"
                break
        else:
            out.stop = "rounds_exhausted"
        out.seconds = round(self.clock() - started, 3)
        _write_atomic(self.loop_dir / "loop.json", json.dumps(self.summary(out), indent=1, sort_keys=True,
                                                              allow_nan=False))
        return out

    def summary(self, out: LoopOutcome) -> Dict[str, Any]:
        return {"schema": "autoeif_target_derivative_proof_loop_v1", "prompt_version": _prompt.PROMPT_VERSION,
                "option": OPTION, "task_sha256": self.task.task_sha256, "kind": self.task.frozen.kind,
                "provider": provider_label(self.provider), "max_rounds": self.options.max_rounds,
                "wall_s": self.options.wall_s, "accepted": out.accepted, "stop": out.stop, "reason": out.reason,
                "rounds_used": out.rounds_used, "provider_calls": out.provider_calls, "seconds": out.seconds,
                "rounds": [r.to_dict() for r in out.rounds]}


def _check_failure(check: CheckResult) -> Dict[str, str]:
    """The measurement label of a check that ruled NO (never selects anything)."""
    if check.stage == "task":
        return taxonomy.failure("MODEL_BINDING_ERROR", "binding", "TASK_BINDING")
    if check.stage == "text":
        return taxonomy.failure("MODEL_INCORRECT", "deterministic_check", "TEXT_GATE")
    status = check.lean_status or "NOT_RUN"
    return taxonomy.failure("MODEL_INCORRECT", "formal_check", "LEAN_" + status)


def run_proof_loop(task: Task, provider: Any, task_dir: Path | str, *, options: Optional[LoopOptions] = None,
                   lean_config: Any = None, check: Optional[Callable[..., CheckResult]] = None,
                   log: Optional[Callable[[str], None]] = None) -> LoopOutcome:
    """Run (or resume) the loop for ``task``; see the module docstring."""
    return ProofLoop(task, provider, task_dir, options=options or LoopOptions(), lean_config=lean_config,
                     check=check, log=log).run()


# the line the report carries -----------------------------------------------------------------
def not_obtained_reason(provider: Any, out: LoopOutcome) -> str:
    """``target-derivative proof requested from <provider>, not obtained after N rounds: <last reason>``."""
    return (f"target-derivative proof requested from {provider_label(provider)}, not obtained after "
            f"{out.rounds_used} round{'' if out.rounds_used == 1 else 's'}: {out.reason or out.stop}")


def assist_record(provider: Any, out: LoopOutcome, options: LoopOptions) -> Dict[str, Any]:
    """The ``assist`` block of the request record: who was asked, how many rounds, how it went (no texts)."""
    return {"provider": provider_label(provider), "max_rounds": options.max_rounds, "wall_s": options.wall_s,
            "rounds_used": out.rounds_used, "provider_calls": out.provider_calls, "stop": out.stop,
            "seconds": out.seconds,
            "rounds": [{k: v for k, v in r.to_dict().items() if k in (
                "round", "outcome", "headline", "prompt_sha256", "reply_sha256", "region_sha256", "proof_sha256",
                "lean_status", "error_count", "task_echo", "usage", "provider_s", "check_s", "resumed")}
                for r in out.rounds]}
