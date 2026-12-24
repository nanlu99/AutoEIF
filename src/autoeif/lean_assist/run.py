"""The orchestration of ``autoeif lean-assist``: system first, statement, confirmation, proof, acceptance, report.

Nothing here accepts anything. Stage 1 is the unchanged pipeline; stages 2 and 4 ask a provider; stage 3 is the user;
stage 5 is :mod:`autoeif.lean_assist.accept`. All outside dependencies (the provider, the system run, the Lean compile and
the acceptance) are arguments, so each stage is testable without Lean and without a network.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import pricing, prompts, records
from .accept import AcceptanceResult
from .library import LibraryBlock, LibraryError, elided, frozen_prelude, load_library
from .model import Meter, ModelClient, ProviderUnavailable
from .pricing import Prices
from .proof import (
    DEFAULT_DEFERRAL_ROUNDS,
    DEFAULT_FALSE_ROUNDS,
    DEFAULT_STALL_ROUNDS,
    ProofLoop,
    ProofOptions,
    ProofOutcome,
    StallGuards,
)
from .statement import (
    frozen_definitions,
    headline_signature,
    headline_text,
    hypotheses,
    qualified_headline,
    sha256_text,
    split_declarations,
)
from .statement_stage import CompileFn, StatementOutcome, StatementStage

#: ``derive-report`` verdicts for which the command may run: a candidate the numerical layers did not refute and no system
#: Lean certificate (``NUMERICALLY_VERIFIED_ONLY``; ``FORMAL_VERIFICATION_UNSUPPORTED`` with a candidate).
ELIGIBLE_VERDICTS = ("NUMERICALLY_VERIFIED_ONLY", "FORMAL_VERIFICATION_UNSUPPORTED")

# reason codes of a run that does not run
ALREADY_CERTIFIED = "ALREADY_CERTIFIED"
CANDIDATE_REFUTED = "CANDIDATE_REFUTED"
NO_CANDIDATE = "NO_CANDIDATE"
MODEL_NOT_SUPPORTED = "MODEL_NOT_SUPPORTED"
VERDICT_NOT_ELIGIBLE = "VERDICT_NOT_ELIGIBLE"

_REFUTED = ("NUMERICAL_VERIFICATION_FAILED", "CANDIDATE_NOT_EFFICIENT_FOR_MODEL", "INCONSISTENT_VERIFICATION_RESULTS")
_NO_CANDIDATE = ("DERIVATION_FAILED", "NOT_IDENTIFIED", "WITNESS_REPLAY_FAILED", "REQUIRED_CHECKS_INCOMPLETE")


def model_refusal(spec: Any) -> Optional[tuple[str, str]]:
    """``(code, reason)`` when the statement form of this command does not cover the model, else ``None``.

    The form is the full tangent space L2_0(P): the nonparametric model only. A restricted, factorized, score-span, Cox,
    Gaussian or MDP model, or a declared full-data model, has a different tangent space and is refused."""
    model = spec.model
    if model.kind != "nonparametric":
        return (MODEL_NOT_SUPPORTED, f"the model kind is `{model.kind}`; the statement form of lean-assist (every bounded "
                "mean-zero score path, tangent space = all of L2_0(P)) covers nonparametric models only")
    if getattr(model, "full_data", None) is not None:
        return (MODEL_NOT_SUPPORTED, "the model declares a full-data model observed through a mechanism; lean-assist covers "
                "plain nonparametric models only")
    if getattr(model, "generator", ()) or getattr(model, "conditional_independence", ""):
        return (MODEL_NOT_SUPPORTED, "the model declares a tangent generator or a conditional-independence restriction; "
                "lean-assist covers nonparametric models only")
    return None


def system_refusal(result: Any) -> Optional[tuple[str, str]]:
    """``(code, reason)`` when the system's own result rules the command out, else ``None``."""
    from ..withheld_view import is_withheld

    verdict = result.verdict
    if verdict == "FORMALLY_VERIFIED":
        return (ALREADY_CERTIFIED, "the system obtained a Lean certificate for its candidate; this command is for problems "
                "without one")
    if verdict in _REFUTED:
        return (CANDIDATE_REFUTED, f"the system's verdict is {verdict}: its candidate was refuted or is not efficient for the "
                "model, so there is nothing to formalise")
    if verdict in _NO_CANDIDATE or is_withheld(result) or getattr(result, "candidate_sympy", None) is None:
        return (NO_CANDIDATE, f"the system produced no candidate it releases (verdict {verdict})")
    if verdict not in ELIGIBLE_VERDICTS:
        return (VERDICT_NOT_ELIGIBLE, f"the system's verdict is {verdict}; the command runs for "
                f"{' or '.join(ELIGIBLE_VERDICTS)} only")
    tangent = getattr(result, "tangent", None)
    if tangent is not None and not getattr(tangent, "is_full", True):
        return (MODEL_NOT_SUPPORTED, "the tangent space of the model is not the full L2_0(P)")
    return None


def system_block(result: Any) -> Dict[str, Any]:
    """The system's own result, as the report states it (nothing recomputed, nothing adjusted)."""
    from ..cli import _EXIT, _EXIT_ADJUDICATED, _EXIT_GUARDED
    from ..withheld_view import is_withheld

    verdict = result.verdict
    code = _EXIT_GUARDED.get(verdict, _EXIT_ADJUDICATED.get(verdict, _EXIT.get(verdict)))
    block: Dict[str, Any] = {"verdict": verdict, "derive_report_exit_code": code, "candidate_withheld": bool(is_withheld(result)),
                             "lean_certificate": bool(result.formal is not None and verdict == "FORMALLY_VERIFIED")}
    if getattr(result, "candidate_sympy", None) is not None and not is_withheld(result):
        block["candidate"] = {"sympy": str(result.candidate_sympy), "latex": result.candidate_latex or "",
                              "sha256": result.candidate_sha}
    return block


@dataclass
class Options:
    max_rounds: int = 20
    wall_s: int = 7200
    max_output_tokens: int = 32768
    toolchain: str = ""
    bundle: bool = False
    timeout: int = 3600
    #: Stall guards (:class:`autoeif.lean_assist.proof.StallGuards`); 0 switches one off.
    stall_rounds: int = DEFAULT_STALL_ROUNDS
    deferral_rounds: int = DEFAULT_DEFERRAL_ROUNDS
    false_rounds: int = DEFAULT_FALSE_ROUNDS
    #: Independent proof attempts of the confirmed statement (1..MAX_ATTEMPTS).
    attempts: int = 1
    #: Stop after the statement is written, checked and shown; candidates: statements to produce (1..MAX_CANDIDATES).
    statement_only: bool = False
    statement_candidates: int = 1
    #: Ceiling on the spend of the run directory in USD (needs a price table).
    max_cost_usd: Optional[float] = None

    def guards(self) -> StallGuards:
        return StallGuards(self.stall_rounds, self.deferral_rounds, self.false_rounds)

    def record(self) -> Dict[str, Any]:
        """The flags of the invocation, as the run record states them."""
        return {"max_rounds": self.max_rounds, "proof_wall_s": self.wall_s, "max_output_tokens": self.max_output_tokens,
                "timeout_s": self.timeout, "bundle": self.bundle, **self.guards().record(), "attempts": self.attempts,
                "statement_only": self.statement_only, "statement_candidates": self.statement_candidates,
                "max_cost_usd": self.max_cost_usd}


MAX_ATTEMPTS = 8
MAX_CANDIDATES = 4
#: Stops of one proof attempt that end the whole run (the budget or the statement is the problem, not the attempt).
_RUN_WIDE_STOPS = ("provider_unavailable", "provider_failures", "cost_limit", "verifier_unavailable", "wall_budget",
                   "statement_claimed_false")
_STATEMENT_STOP_CODES = {"provider_unavailable": "PROVIDER_UNAVAILABLE", "provider_failures": "PROVIDER_FAILURES",
                         "lean_unavailable": "LEAN_UNAVAILABLE", "cost_limit": "COST_LIMIT"}
_CARRIED = ("Statement.lean", "statement-part.lean", "headline-type.txt", "reading.txt", "fidelity.txt", "statement.json")


@dataclass
class Outcome:
    exit_code: int
    status: str
    report: Dict[str, Any] = field(default_factory=dict)
    markdown: str = ""


def _read_json(path: Path) -> Optional[dict]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class _Stale(Exception):
    """The out-dir holds a statement made for another candidate or another input, or by other prompts or another library."""


class LeanAssistRun:
    """One invocation. ``system_runner(spec, system_dir) -> PipelineResult`` is the normal pipeline."""

    def __init__(self, spec: Any, *, spec_raw: Any, out_dir: Path | str, provider: Any,
                 system_runner: Callable[[Any, Path], Any], compile_fn: CompileFn,
                 accept_fn: Callable[[str, str, Path, str], AcceptanceResult], options: Options,
                 confirm_sha: Optional[str] = None, yes: bool = False,
                 continue_command: Callable[[str], str] = lambda sha: f"--confirm-statement {sha}",
                 out: Callable[[str], None] = lambda message: print(message, flush=True), log: Optional[Callable[[str], None]] = None, config: Any = None,
                 plain_reading: Optional[Callable[[Any], str]] = None,
                 stage_providers: Optional[Dict[str, Any]] = None, efforts: Optional[Dict[str, str]] = None,
                 library: Optional[LibraryBlock] = None, use_library_manifest: bool = True,
                 prices: Optional[Prices] = None):
        self.spec, self.spec_raw = spec, spec_raw
        self.out_dir = Path(out_dir)
        self.provider = provider
        self.system_runner, self.compile_fn, self.accept_fn = system_runner, compile_fn, accept_fn
        self.options = options
        self.confirm_sha = (confirm_sha or "").strip().lower() or None
        self.yes = yes
        self.continue_command = continue_command
        self.say = out
        self.log = log or (lambda m: print(m, file=sys.stderr, flush=True))
        self.config = config
        self.plain_reading = plain_reading
        self.stage_providers = dict(stage_providers or {})
        self.efforts = dict(efforts or {})
        self.prices = prices
        self.la = self.out_dir / "lean-assist"
        self.meter = Meter(prices=prices, max_cost_usd=options.max_cost_usd, ledger=self.la / "cost-ledger.jsonl")
        self.client: Optional[ModelClient] = None
        self.prior_usage: Dict[str, Any] = {}
        self.prior_calls: List[Dict[str, Any]] = []
        self.cost_estimate: Dict[str, Any] = {}
        self._library_arg, self._use_manifest = library, use_library_manifest
        self.library: Optional[LibraryBlock] = None
        self.prelude = ""

    # -- the run -----------------------------------------------------------------------------------
    def run(self) -> Outcome:
        try:
            self.library = self._library_arg if self._library_arg is not None or not self._use_manifest else load_library()
        except LibraryError as exc:
            self.say(f"error: {exc}")
            return Outcome(records.EXIT_RESOURCE, "RESOURCE", {}, "")
        self.prelude = frozen_prelude(self.library, use_manifest=False)
        refusal = model_refusal(self.spec)
        if refusal:
            return self._not_run(refusal, {"verdict": "NOT_EVALUATED", "derive_report_exit_code": None,
                                           "note": "the system was not run: the model is outside the statement form"})
        if self.yes and self.options.statement_candidates > 1:
            self.say("error: --yes cannot choose between several statement candidates; confirm one with --confirm-statement")
            return Outcome(records.EXIT_USAGE, "USAGE", {}, "")
        self.log("[lean-assist 1/5] system: deriving and checking the candidate (the normal pipeline)")
        result = self.system_runner(self.spec, self.out_dir / "system")
        system = system_block(result)
        refusal = system_refusal(result)
        if refusal:
            return self._not_run(refusal, system)
        ctx = self._context(result)
        self.client = ModelClient(self.provider, self.la / "calls", log=self.log, stage_providers=self.stage_providers,
                                  meter=self.meter)
        try:
            rec = self._load_statement(ctx)
            book = self._load_candidates(ctx) if rec is None else None
        except _Stale as exc:
            self.say(f"error: {exc}")
            return Outcome(records.EXIT_USAGE, "USAGE", {}, "")
        if rec is None and book is not None:
            chosen = [c for c in book["candidates"] if self.confirm_sha and c.get("sha256") == self.confirm_sha]
            if chosen:
                try:
                    rec = self._promote(book, chosen[0])
                except _Stale as exc:
                    self.say(f"error: {exc}")
                    return Outcome(records.EXIT_USAGE, "USAGE", {}, "")
            elif book.get("complete", True):
                return self._candidates_outcome(system, ctx, book, mismatch=bool(self.confirm_sha))
            elif self.confirm_sha:
                return self._candidates_outcome(system, ctx, book, mismatch=True)
        if rec is None:
            if self.confirm_sha:
                self.say("error: --confirm-statement names a statement, but this out-dir has none: run the command without "
                         "it first, read the statement it writes, then confirm that statement")
                return Outcome(records.EXIT_USAGE, "USAGE", {}, "")
            self._announce_estimate(self._estimate(ctx, None, include_statement=True))
            if self.options.statement_candidates > 1 or book is not None:
                book, last = self._produce_candidates(ctx)
                if not any(c.get("sha256") for c in book["candidates"]):
                    return self._statement_failed(system, ctx, last)
                return self._candidates_outcome(system, ctx, book)
            self.log("[lean-assist 2/5] statement: asking the model (statement, sanity check, reading, review)")
            out = StatementStage(ctx, self.client, self.compile_fn, self.prelude, self.la / "statement", log=self.log).run()
            if not out.ok:
                return self._statement_failed(system, ctx, out)
            rec = self._save_statement(ctx, out)
        statement = (self.la / "Statement.lean").read_text(encoding="utf-8")
        reading = (self.la / "reading.txt").read_text(encoding="utf-8") if (self.la / "reading.txt").is_file() else ""
        fidelity = (self.la / "fidelity.txt").read_text(encoding="utf-8") if (self.la / "fidelity.txt").is_file() else ""
        part = (self.la / "statement-part.lean").read_text(encoding="utf-8")
        dump = (self.la / "headline-type.txt").read_text(encoding="utf-8") if (self.la / "headline-type.txt").is_file() else ""
        cand = system.get("candidate") or {}
        base = {"provider": self.client.label(), "prompt_version": prompts.PROMPT_VERSION,
                **({"reasoning_effort": self.efforts} if self.efforts else {}),
                "statement": {k: v for k, v in rec.items() if k not in ("calls", "usage", "run_record")}}
        # stage 3: the user confirms the statement
        self.cost_estimate = {} if self.options.statement_only else self._estimate(ctx, statement, include_statement=False)
        self.log("[lean-assist 3/5] confirmation: the statement is shown"
                 + ("; --statement-only stops here" if self.options.statement_only
                    else "; it is confirmed by its SHA-256 (--confirm-statement) or by --yes"))
        self._show(rec, reading, part, cand)
        confirmation = None if self.options.statement_only else self._confirmation(rec)
        if confirmation is not None:
            self.say("")
            self.say(f"Statement {rec['sha256']} confirmed "
                     + ("by you (--confirm-statement)" if confirmation["confirmed_by_person"] else "by --yes (NOT confirmed by a person)")
                     + ". The proof stage starts after this estimate.")
        if self.cost_estimate:
            self._announce_estimate(self.cost_estimate, proof_only=True)
            base["cost_estimate"] = self.cost_estimate
        if confirmation is None:
            sha = rec["sha256"]
            self.say("")
            if self.options.statement_only:
                self.say("--statement-only: the statement is written and shown; no proof stage was started. To confirm exactly "
                         "this statement and continue, run the command without --statement-only and with --confirm-statement:")
            else:
                self.say("The statement is NOT confirmed. No proof was attempted. To confirm exactly this statement and "
                         "continue, run the same command with --confirm-statement:")
            self.say("  " + self.continue_command(sha))
            if self.options.statement_only:
                code, why = "STATEMENT_ONLY", "--statement-only: the statement was written and shown; no proof was attempted"
            elif self.confirm_sha:
                code, why = "CONFIRMATION_HASH_MISMATCH", "the hash given to --confirm-statement is not the hash of the saved statement"
            else:
                code, why = "NOT_CONFIRMED", "the statement was not confirmed; no proof was attempted"
            llm = dict(base, reason_code=code, reason=why, confirmation=None, usage=self._usage())
            return self._finish(records.STATEMENT_NOT_CONFIRMED, system, llm, reading=reading, fidelity=fidelity, part=part,
                                statement=statement, theorem=rec["headline_qualified"], candidate=cand)
        if confirmation["mode"] == "unattended" and rec["sanity"]["status"] == "DEFECT_UNRESOLVED":
            llm = dict(base, reason_code="SANITY_DEFECT_UNRESOLVED",
                       reason="an unattended run does not prove a statement the counterexample check still flags as false "
                              "or vacuous as written; read the statement and confirm it with --confirm-statement if you judge it sound",
                       confirmation=None, usage=self._usage())
            return self._finish(records.STATEMENT_FAILED, system, llm, reading=reading, fidelity=fidelity, part=part,
                                statement=statement, theorem=rec["headline_qualified"], candidate=cand)
        # stage 4: the proof
        return self._proof_stage(ctx, system, rec, base, confirmation, statement, dump, reading, fidelity, part, cand)

    def summary_line(self, outcome: "Outcome") -> str:
        """One line for the end of an invocation: the status, the exit code and the calls, tokens and cost of this invocation (and of
        the run directory when earlier invocations made calls too)."""
        use = self.meter.usage
        inv: Dict[str, Any] = {"calls": use.calls, "prompt_tokens": use.prompt_tokens, "completion_tokens": use.completion_tokens}
        if self.prices is not None:
            inv["cost_usd"] = round(use.cost_usd, 6)
        if use.unknown_calls:
            inv["calls_with_unknown_usage"] = use.unknown_calls
            if self.prices is not None:
                inv["cost_usd_upper_bound"] = round(use.cost_usd + use.unknown_worst_case_usd, 6)
        total = self.meter.run_total()
        text = f"lean-assist: status {outcome.status}, exit {outcome.exit_code}; "
        text += ("no model call was made" if not use.calls and not use.cached_calls else
                 "this invocation: " + records.describe_total(inv))
        if total["calls"] != use.calls:
            text += "; run directory: " + records.describe_total(total)
        return text

    # -- stage 4: the proof attempts ------------------------------------------------------------------
    def _proof_stage(self, ctx: prompts.ProblemContext, system: Dict[str, Any], rec: Dict[str, Any], base: Dict[str, Any],
                     confirmation: Dict[str, Any], statement: str, dump: str, reading: str, fidelity: str, part: str,
                     cand: Dict[str, Any]) -> Outcome:
        assert self.client is not None
        n = self.options.attempts
        seeds = self._carried_lemmas(rec)
        self._archive_other_model_work()
        self.log("[lean-assist 4/5] proof: asking the model, round after round" + (f" ({n} attempts at most)" if n > 1 else ""))
        started = time.monotonic()
        attempts: List[Dict[str, Any]] = []
        po: Optional[ProofOutcome] = None
        workdir = self.la
        for a in range(1, n + 1):
            left = int(self.options.wall_s - (time.monotonic() - started))
            if a > 1:
                assert po is not None
                if left < 1:
                    po.stop, po.reason = "wall_budget", f"the wall-time budget of {self.options.wall_s} s was spent"
                    po.hint, po.stalled_item = "", ""
                    break
                try:
                    self.meter.check_ceiling()
                except ProviderUnavailable as exc:
                    po.stop, po.reason = "cost_limit", str(exc)
                    po.hint, po.stalled_item = "", ""
                    break
            workdir = self.la if n == 1 else self.out_dir / "attempts" / f"a{a}"
            client = self.client if n == 1 else self.client.sibling(workdir / "calls")
            snap = self.meter.usage.snapshot()
            loop = ProofLoop(
                statement, client, self.compile_fn, lambda stmt, text, wd: self.accept_fn(stmt, text, wd, dump),
                workdir / "proof",
                options=ProofOptions(self.options.max_rounds, max(left, 1) if n > 1 else self.options.wall_s,
                                     self.options.max_output_tokens, self.options.toolchain, self.options.guards()),
                reference_dump=dump, library_section=prompts.library_section(ctx), block_signatures=ctx.library_signatures,
                statement_view=lambda text: prompts.show(text, ctx), log=self.log, seed_lemmas=seeds,
                attempt_label=f"attempt {a} of {n}" if n > 1 else "")
            po = loop.run()
            delta = self.meter.usage.since(snap)
            arec = self._attempt_record(a, po, delta, workdir)
            attempts.append(arec)
            if n > 1:
                _write(workdir / "record.json", json.dumps(arec, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
            if po.proved:
                if n > 1:
                    _write(workdir / "Proof.lean", po.proof_text)
                break
            if po.stop in _RUN_WIDE_STOPS:
                break
        assert po is not None
        if po.stop == "statement_claimed_false":
            return self._false_claim(ctx, system, rec, base, confirmation, statement, dump, reading, fidelity, part, cand, po,
                                     attempts, workdir)
        proof_block = self._proof_block(po)
        llm = dict(base, confirmation=confirmation, proof=proof_block, proof_attempts=attempts, guards=self.options.guards().record(),
                   usage=self._usage())
        proof_text: Optional[str] = None
        verification = ""
        if po.proved and po.acceptance is not None:
            proof_text, verification = po.proof_text, po.acceptance.verification_output
            _write(self.la / "Proof.lean", proof_text)
            _write(self.la / "verification.out", verification)
            llm["acceptance"] = po.acceptance.to_dict()
            status = records.PROVED
        else:
            status = records.NOT_PROVED
            llm["reason_code"] = po.stop.upper()
            reason_text: str = po.reason or {"rounds_exhausted": f"no proof was accepted in {len(po.rounds)} rounds"}.get(po.stop, po.stop)
            if len(attempts) > 1:
                reason_text += f" (attempt {attempts[-1]['attempt']} of {len(attempts)} run; none was accepted)"
            llm["reason"] = reason_text
            if po.hint:
                llm["hint"] = po.hint
            if po.acceptance is not None:
                llm["acceptance"] = po.acceptance.to_dict()
        self.log("[lean-assist 5/5] acceptance: " + ("the Lean kernel accepted a proof" if status == records.PROVED
                                                    else "no proof was accepted") + "; writing the report")
        self.say("")
        self.say(("PROVED: the Lean kernel accepted the proof. " if status == records.PROVED else "NOT PROVED: ")
                 + records.banner(status, confirmation["statement_sha256"], unattended=not confirmation["confirmed_by_person"]))
        if status != records.PROVED:
            self.say(f"stopped: {llm['reason_code']}: {llm['reason']}")
            if po.hint:
                self.say(f"what to do: {po.hint}")
        return self._finish(status, system, llm, reading=reading, fidelity=fidelity, part=part, statement=statement,
                            proof=proof_text, verification=verification, theorem=rec["headline_qualified"], candidate=cand)

    def _proof_block(self, po: ProofOutcome) -> Dict[str, Any]:
        block: Dict[str, Any] = {
            "max_rounds": self.options.max_rounds, "rounds_used": len(po.rounds), "stop": po.stop,
            "accepted_lemmas": po.accepted_lemmas, "open_lemmas": po.open_lemmas, "seconds": po.seconds,
            "rounds": [{k: v for k, v in r.items() if k in ("round", "outcome", "headline", "accepted_new", "open", "failed",
                                                            "error_count", "dropped_repeats", "cycle", "claims_statement_false")}
                       for r in po.rounds]}
        if po.stalled_item:
            block["stalled_item"] = po.stalled_item
        if po.seed:
            block["seed"] = po.seed
        if po.false_claims:
            block["false_claims"] = po.false_claims
        return block

    def _attempt_record(self, a: int, po: ProofOutcome, usage: Any, workdir: Path) -> Dict[str, Any]:
        u: Dict[str, Any] = {"calls": usage.calls, "calls_reused_from_earlier_run": usage.cached_calls,
                             "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens}
        cost = self.meter.cost_of(usage)
        if cost is not None:
            u["cost_usd"] = round(cost, 6)
        if usage.unknown_calls:
            u["calls_with_unknown_usage"] = usage.unknown_calls
        # An attempt that stopped before its first round produced nothing to check: its directory only holds the prompt it sent.
        status = records.PROVED if po.proved else records.NOT_STARTED if not po.rounds else records.NOT_PROVED
        rec: Dict[str, Any] = {"attempt": a, "status": status, "stop": po.stop,
                               "reason_code": "" if po.proved else po.stop.upper(), "reason": po.reason,
                               "rounds_used": len(po.rounds), "accepted_lemmas": po.accepted_lemmas,
                               "open_lemmas": po.open_lemmas, "seconds": po.seconds, "usage": u,
                               "directory": str(workdir.relative_to(self.out_dir)) if workdir != self.la else "lean-assist"}
        if po.stalled_item:
            rec["stalled_item"] = po.stalled_item
        return rec

    # -- a prover that reports the statement false ----------------------------------------------------
    def _false_claim(self, ctx: prompts.ProblemContext, system: Dict[str, Any], rec: Dict[str, Any], base: Dict[str, Any],
                     confirmation: Dict[str, Any], statement: str, dump: str, reading: str, fidelity: str, part: str, cand: Dict[str, Any], po: ProofOutcome,
                     attempts: List[Dict[str, Any]], workdir: Path) -> Outcome:
        """The prover asserted that the statement is false in consecutive rounds: the counterexample check runs once more with
        its reports. A defect makes a new statement, which goes back to the user (exit 20); the confirmed one is kept aside."""
        assert self.client is not None
        reports = [c["reason"] for c in po.false_claims]
        old_sha = rec["sha256"]
        self.say("")
        self.say(f"The prover reported the statement false in {len(reports)} rounds. Sending the statement back to the "
                 "counterexample check once, with its reports.")
        stage_dir = self.la / "recheck" / old_sha[:12]
        calls0 = len(self.meter.calls)
        out = StatementStage(ctx, self.client.sibling(stage_dir / "calls"), self.compile_fn, self.prelude, stage_dir,
                             log=self.log).recheck(statement, part, dump, reports)
        report_block: Dict[str, Any] = {"reports": po.false_claims, "old_statement_sha256": old_sha}
        proof_block = self._proof_block(po)
        if out.ok and not out.unchanged and sha256_text(out.statement) != old_sha:
            lemmas_text = self._accepted_text(attempts, workdir)
            self._supersede(old_sha, out, ctx, lemmas_text, calls0)
            new = _read_json(self.la / "statement.json") or {}
            report_block.update(result="STATEMENT_CHANGED", new_statement_sha256=new.get("sha256", ""), sanity=out.sanity)
            self.say(f"The counterexample check found a defect and a changed statement was written (sha256 {new.get('sha256', '')}). "
                     "The earlier statement is kept under lean-assist/superseded/ and is not proved. Read the new statement "
                     "and confirm it to continue; lemmas accepted so far are carried over where they still compile.")
            self.say("  " + self.continue_command(new.get("sha256", "")))
            new_part = (self.la / "statement-part.lean").read_text(encoding="utf-8")
            new_reading = (self.la / "reading.txt").read_text(encoding="utf-8") if (self.la / "reading.txt").is_file() else ""
            new_fid = (self.la / "fidelity.txt").read_text(encoding="utf-8") if (self.la / "fidelity.txt").is_file() else ""
            self._show(new, new_reading, new_part, cand)
            llm = dict(base, statement={k: v for k, v in new.items() if k not in ("calls", "usage")},
                       reason_code="STATEMENT_CHANGED", confirmation=None, proof=proof_block, proof_attempts=attempts,
                       guards=self.options.guards().record(), prover_report=report_block, usage=self._usage(),
                       reason=("the prover reported the statement false in consecutive rounds, the counterexample check found a "
                               "defect, and the statement was changed; the new statement needs your confirmation"),
                       hint="read the new statement, then confirm it with --confirm-statement " + new.get("sha256", ""))
            return self._finish(records.STATEMENT_NOT_CONFIRMED, system, llm, reading=new_reading, fidelity=new_fid,
                                part=new_part, statement=(self.la / "Statement.lean").read_text(encoding="utf-8"),
                                theorem=new.get("headline_qualified", ""), candidate=cand)
        checks = out.sanity.get("checks", [])
        if not out.ok or any(c.get("call") is None for c in checks):
            report_block.update(result="CHECK_NOT_OBTAINED", reason=out.reason or "the model could not be asked for the check")
            hint = ("the counterexample check could not be made (a provider or cost limit); raise the limit and run the same command "
                    "again, or read the prover's reports and the statement yourself")
        elif out.sanity.get("status") == "DEFECT_UNRESOLVED":
            report_block.update(result="DEFECT_NOT_REPAIRED", sanity=out.sanity)
            hint = ("the counterexample check agrees that the statement is false or vacuous as written and could not repair it: read "
                    "the reports and the statement, and change the statement")
        else:
            report_block.update(result="NO_DEFECT_FOUND", sanity=out.sanity)
            hint = ("the counterexample check found no defect: read the prover's reports (`prover_report` in report.json) and the "
                    "statement; to let the proof loop continue past those reports run the same command with --false-rounds 0")
        self.say(f"Result of the counterexample check with the prover's reports: {report_block['result']}. The statement is "
                 "unchanged and no proof was accepted.")
        llm = dict(base, confirmation=confirmation, proof=proof_block, proof_attempts=attempts,
                   guards=self.options.guards().record(), prover_report=report_block, usage=self._usage(),
                   reason_code="STATEMENT_CLAIMED_FALSE", reason=po.reason, hint=hint)
        return self._finish(records.NOT_PROVED, system, llm, reading=reading, fidelity=fidelity, part=part, statement=statement,
                            theorem=rec["headline_qualified"], candidate=cand)

    def _accepted_text(self, attempts: List[Dict[str, Any]], workdir: Path) -> str:
        """The lemmas accepted in any attempt (the first of a name), for the carry-over to a changed statement."""
        dirs = [self.out_dir / a["directory"] if a["directory"] != "lean-assist" else self.la for a in attempts] or [workdir]
        seen: set = set()
        texts: List[str] = []
        for d in dirs:
            f = d / "proof" / "accepted-lemmas.lean"
            for chunk in split_declarations(f.read_text(encoding="utf-8")) if f.is_file() else []:
                if chunk.name not in seen:
                    seen.add(chunk.name)
                    texts.append(chunk.text)
        return "\n\n".join(texts) + ("\n" if texts else "")

    def _supersede(self, old_sha: str, out: StatementOutcome, ctx: prompts.ProblemContext, lemmas_text: str, calls0: int) -> None:
        """Keep the confirmed statement and its proof work under ``superseded/`` and make ``out`` the saved statement."""
        dest = self.la / "superseded" / old_sha[:12]
        n = 1
        while dest.exists():
            n += 1
            dest = self.la / "superseded" / f"{old_sha[:12]}-{n}"
        dest.mkdir(parents=True, exist_ok=True)
        for name in _CARRIED:
            if (self.la / name).is_file():
                shutil.move(str(self.la / name), str(dest / name))
        for folder in ("proof", "statement", "calls"):
            if (self.la / folder).is_dir():
                shutil.move(str(self.la / folder), str(dest / folder))
        if (self.out_dir / "attempts").is_dir():
            shutil.move(str(self.out_dir / "attempts"), str(dest / "attempts"))
        new = self._save_statement(ctx, out, calls=[c.record() for c in self.meter.calls[calls0:]])
        _write(self.la / "carry-over.json", json.dumps(
            {"from_sha256": old_sha, "to_sha256": new["sha256"], "lemmas": lemmas_text}, indent=1, sort_keys=True,
            ensure_ascii=False) + "\n")

    def _archive_other_model_work(self) -> None:
        """Proof work made by another model (or reasoning effort) is kept under ``earlier-proof-runs/`` and the proof stage starts
        afresh: a reply is never reused across models, and the records of the earlier work stay as they were."""
        assert self.client is not None
        key = f"{self.client.model_key('proof')}"
        marker = self.la / "proof-model.json"
        earlier = _read_json(marker)
        if earlier and earlier.get("model_key") != key:
            root = self.la / "earlier-proof-runs"
            dest = root / f"{(len(list(root.iterdir())) if root.is_dir() else 0) + 1:02d}"
            for src in (self.la / "proof", self.out_dir / "attempts", self.la / "Proof.lean", self.la / "verification.out"):
                if src.exists():
                    dest.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), str(dest / src.name))
            calls = self.la / "calls"
            for folder in sorted(calls.glob("proof-*")) if calls.is_dir() else []:
                (dest / "calls").mkdir(parents=True, exist_ok=True)
                shutil.move(str(folder), str(dest / "calls" / folder.name))
            if dest.is_dir():
                _write(dest / "model.json", json.dumps(earlier, indent=1, sort_keys=True) + "\n")
        _write(marker, json.dumps({"model_key": key}, indent=1, sort_keys=True) + "\n")

    def _carried_lemmas(self, rec: Dict[str, Any]) -> List[str]:
        """The accepted lemmas of an earlier statement of this run directory (offered once; the loop keeps those that compile)."""
        book = _read_json(self.la / "carry-over.json")
        if not book or book.get("to_sha256") != rec["sha256"] or not (book.get("lemmas") or "").strip():
            return []
        return [book["lemmas"]]

    # -- run record and cost ---------------------------------------------------------------------------
    def _run_record(self) -> Dict[str, Any]:
        """The prompt version, library, provider and model, effort, flags and Lean revisions of this invocation."""
        from ..formal.config import DEFAULT_CONFIG

        cfg = self.config or DEFAULT_CONFIG
        pc = getattr(self.provider, "config", None)
        resolved = sorted({c.resolved_model for c in self.meter.calls if c.resolved_model}
                          | {str(c.get("resolved_model")) for c in self.prior_calls if c.get("resolved_model")})
        flags = dict(self.options.record())
        flags["confirmation"] = "yes" if self.yes else "confirm-statement" if self.confirm_sha else "none"
        return {"prompt_version": prompts.PROMPT_VERSION, "library": self.library.record() if self.library else None,
                "provider": {"kind": str(getattr(pc, "provider", type(self.provider).__name__)),
                             "requested_model": str(getattr(pc, "requested_model", "?")), "resolved_models": resolved},
                "reasoning_effort": dict(self.efforts), "flags": flags,
                "prices_usd_per_million_tokens": self.prices.record() if self.prices else None,
                "lean": {"toolchain": cfg.toolchain, "mathlib_rev": cfg.mathlib_rev, "statlean_rev": cfg.statlean_rev}}

    def _estimate(self, ctx: prompts.ProblemContext, statement: Optional[str], *, include_statement: bool) -> Dict[str, Any]:
        """The estimate of the calls, tokens and cost: with the statement text, of the proof stage (exact prompt size); without it,
        of the whole run with a statement of the size of the shipped example."""
        from .prompts import format_example

        stmt_bytes = len(prompts.statement_prompt(ctx, self.prelude).encode("utf-8"))
        example = format_example()
        review_bytes = len(prompts.fidelity_prompt(ctx, example, "x" * 2000).encode("utf-8"))
        shown = prompts.show(statement if statement is not None else self.prelude.rstrip() + "\n\n" + example, ctx)
        proof_bytes = len(prompts.proof_prompt(
            shown, headline="eif_certificate", round_no=1, max_rounds=self.options.max_rounds,
            max_output_tokens=self.options.max_output_tokens, toolchain=self.options.toolchain or "4",
            library_block=prompts.library_section(ctx), block_signatures=ctx.library_signatures).encode("utf-8"))
        return pricing.estimate_run(
            statement_prompt_bytes=stmt_bytes, review_prompt_bytes=review_bytes, proof_prompt_bytes=proof_bytes,
            max_rounds=self.options.max_rounds, max_output_tokens=self.options.max_output_tokens,
            attempts=self.options.attempts, candidates=self.options.statement_candidates,
            include_statement=include_statement, include_proof=not self.options.statement_only, prices=self.prices)

    def _announce_estimate(self, est: Dict[str, Any], *, proof_only: bool = False) -> None:
        self.cost_estimate = est
        what = ("the proof stage (calls and tokens of up to "
                f"{self.options.attempts} attempt(s) of {self.options.max_rounds} rounds)" if proof_only else
                "this run (statement stage"
                + ("" if self.options.statement_only else f" and, after you confirm the statement, up to {self.options.attempts} "
                                                          f"proof attempt(s) of {self.options.max_rounds} rounds") + ")")
        self.say("")
        self.say(f"Estimate for {what}; a planning aid, not a prediction:")
        self.say(pricing.describe(est))
        cap = self.options.max_cost_usd
        if cap is not None and est["worst_case"].get("usd") is not None and est["worst_case"]["usd"] > cap:
            self.say(f"  the ceiling --max-cost-usd {cap:g} is below the worst case: the run stops (COST_LIMIT) once it is reached.")

    # -- helpers ---------------------------------------------------------------------------------------
    def _usage(self) -> Dict[str, Any]:
        """The model usage of the whole run: the statement stage of an earlier invocation plus this one, and the run directory's
        total (every reply obtained from the provider, by any invocation) with its cost when the provider file has prices."""
        assert self.client is not None
        now = self.client.usage.to_dict()
        if not self.prior_usage:
            merged = now
        else:
            by: Dict[str, int] = dict(self.prior_usage.get("calls_by_stage", {}))
            for k, v in now["calls_by_stage"].items():
                by[k] = by.get(k, 0) + v
            merged = {"calls": now["calls"] + self.prior_usage.get("calls", 0),
                      "calls_reused_from_earlier_run": now["calls_reused_from_earlier_run"],
                      "prompt_tokens": now["prompt_tokens"] + self.prior_usage.get("prompt_tokens", 0),
                      "completion_tokens": now["completion_tokens"] + self.prior_usage.get("completion_tokens", 0),
                      "calls_by_stage": dict(sorted(by.items()))}
            unknown = now.get("calls_with_unknown_usage", 0) + self.prior_usage.get("calls_with_unknown_usage", 0)
            if unknown:
                merged["calls_with_unknown_usage"] = unknown
        merged["run_total"] = self.meter.run_total()
        if self.prices is not None:
            merged["prices_usd_per_million_tokens"] = self.prices.record()
        return merged

    def _context(self, result: Any) -> prompts.ProblemContext:
        from ..bundle import spec_record

        raw = self.spec_raw if self.spec_raw is not None else spec_record(self.spec)
        spec_json = json.dumps(raw, indent=2, ensure_ascii=False, sort_keys=True)
        plain = self.plain_reading(raw) if self.plain_reading is not None else "(no plain-language reading was supplied)"
        lib = self.library
        return prompts.ProblemContext(spec_json=spec_json, plain_reading=plain, candidate_sympy=str(result.candidate_sympy),
                                      candidate_latex=result.candidate_latex or "", candidate_sha256=result.candidate_sha,
                                      library_name=lib.name if lib else "", library_version=lib.version if lib else "",
                                      library_signatures=lib.signatures if lib else "",
                                      library_usage=lib.usage if lib else "",
                                      library_text=lib.text if lib else "", library_stub=elided(lib) if lib else "")

    def _record_dir_ok(self, ctx: prompts.ProblemContext, rec: Dict[str, Any]) -> None:
        if rec.get("candidate_sha256") != ctx.candidate_sha256 or rec.get("spec_sha256") != sha256_text(ctx.spec_json):
            raise _Stale(f"{self.la} holds a statement written for another input or another candidate; use a new "
                         "--out-dir (or delete the old one)")
        have_lib = self.library.sha256 if self.library else ""
        was_lib = (rec.get("library") or {}).get("sha256", "")
        if rec.get("prompt_version") != prompts.PROMPT_VERSION or was_lib != have_lib:
            was = f"prompt version {rec.get('prompt_version') or 'unknown'}, library {was_lib or 'none'}"
            now = f"prompt version {prompts.PROMPT_VERSION}, library {have_lib or 'none'}"
            raise _Stale(f"{self.la} was created with {was}; this command uses {now}. A run directory is continued only with "
                         "the prompts and the library it was created with: use a new --out-dir")

    def _load_statement(self, ctx: prompts.ProblemContext) -> Optional[Dict[str, Any]]:
        rec = _read_json(self.la / "statement.json")
        if rec is None:
            return None
        self._record_dir_ok(ctx, rec)
        f = self.la / "Statement.lean"
        if not f.is_file() or sha256_text(f.read_text(encoding="utf-8")) != rec.get("sha256"):
            raise _Stale(f"{f} is not the statement recorded in statement.json (it was edited); use a new --out-dir")
        self.prior_usage = dict(rec.get("usage") or {})
        self.prior_calls = list(rec.get("calls") or [])
        return rec

    def _load_candidates(self, ctx: prompts.ProblemContext) -> Optional[Dict[str, Any]]:
        book = _read_json(self.la / "candidates.json")
        if book is None:
            return None
        self._record_dir_ok(ctx, book)
        self.prior_usage = dict(book.get("usage") or {})
        self.prior_calls = list(book.get("calls") or [])
        return book

    def _save_statement(self, ctx: prompts.ProblemContext, out: StatementOutcome, *, dest: Optional[Path] = None,
                        calls: Optional[List[Dict[str, Any]]] = None, usage: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        dest = dest or self.la
        binders, conclusion = headline_signature(out.statement)
        hyp = {id(b) for b in hypotheses(binders)}
        rec = {
            "schema": "autoeif_lean_assist_statement_v1", "prompt_version": prompts.PROMPT_VERSION,
            "sha256": sha256_text(out.statement), "headline": "eif_certificate",
            "headline_qualified": qualified_headline(out.statement),
            "binders": [{"kind": b.kind, "names": b.names, "type": b.type, "text": b.text, "hypothesis": id(b) in hyp}
                        for b in binders],
            "hypotheses": [b.text for b in binders if id(b) in hyp],
            "conclusion": conclusion, "candidate_sha256": ctx.candidate_sha256, "spec_sha256": sha256_text(ctx.spec_json),
            "sanity": out.sanity, "fidelity_verdict": out.fidelity_verdict, "sufficient": out.sufficient,
            "library": self.library.record() if self.library else None,
            "reading_sha256": sha256_text(out.reading) if out.reading else "",
            "headline_type_sha256": sha256_text(out.headline_dump) if out.headline_dump else "",
            "attempts": [{k: v for k, v in r.items() if k in ("name", "outcome", "problems")} for r in out.rounds],
            "usage": usage if usage is not None else self._usage(),
            "calls": calls if calls is not None else [c.record() for c in (self.client.calls if self.client else [])],
            "run_record": self._run_record(),
        }
        _write(dest / "Statement.lean", out.statement)
        _write(dest / "statement-part.lean", out.part)
        _write(dest / "headline-type.txt", out.headline_dump)
        if out.reading:
            _write(dest / "reading.txt", out.reading)
        if out.fidelity:
            _write(dest / "fidelity.txt", out.fidelity)
        _write(dest / "statement.json", json.dumps(rec, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        return rec

    # -- several statement candidates -----------------------------------------------------------------
    def _produce_candidates(self, ctx: prompts.ProblemContext) -> tuple[Dict[str, Any], StatementOutcome]:
        """Up to ``--statement-candidates`` independent statements that pass the system's checks, each in its own directory."""
        assert self.client is not None
        n = self.options.statement_candidates
        entries: List[Dict[str, Any]] = []
        seen: Dict[str, int] = {}
        last = StatementOutcome(False, stop="statement_failed", reason="no candidate was produced")
        complete = True
        for i in range(1, n + 1):
            d = self.la / "candidates" / f"c{i}"
            self.log(f"[lean-assist 2/5] statement candidate {i} of {n}: asking the model (statement, sanity check, reading, review)")
            snap, calls0 = self.meter.usage.snapshot(), len(self.meter.calls)
            out = StatementStage(ctx, self.client.sibling(d / "calls"), self.compile_fn, self.prelude, d / "statement",
                                 log=self.log, candidate=(i, n)).run()
            last = out
            if not out.ok:
                entries.append({"index": i, "sha256": "", "reason": out.reason, "stop": out.stop})
                if out.stop in ("provider_unavailable", "provider_failures", "cost_limit", "lean_unavailable"):
                    complete = False
                    break
                continue
            delta = self.meter.usage.since(snap)
            rec = self._save_statement(ctx, out, dest=d, calls=[c.record() for c in self.meter.calls[calls0:]],
                                       usage=delta.to_dict())
            entry = {"index": i, "sha256": rec["sha256"], "directory": f"candidates/c{i}", "file": str(d / "Statement.lean"),
                     "hypotheses": rec["hypotheses"], "conclusion": rec["conclusion"], "sanity": rec["sanity"]["status"],
                     "fidelity_verdict": rec["fidelity_verdict"], "sufficient": rec["sufficient"]}
            if rec["sha256"] in seen:
                entry["duplicate_of"] = seen[rec["sha256"]]
            else:
                seen[rec["sha256"]] = i
            entries.append(entry)
        book = {"schema": "autoeif_lean_assist_candidates_v1", "prompt_version": prompts.PROMPT_VERSION,
                "library": self.library.record() if self.library else None, "candidate_sha256": ctx.candidate_sha256,
                "spec_sha256": sha256_text(ctx.spec_json), "requested": n, "complete": complete, "candidates": entries,
                "usage": self._usage(), "calls": [c.record() for c in self.meter.calls]}
        if any(c.get("sha256") for c in entries):
            _write(self.la / "candidates.json", json.dumps(book, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        return book, last

    def _promote(self, book: Dict[str, Any], entry: Dict[str, Any]) -> Dict[str, Any]:
        """The candidate the user named becomes the statement of the run (the others stay under ``candidates/``)."""
        d = self.la / "candidates" / f"c{entry['index']}"
        rec = _read_json(d / "statement.json") or {}
        text = (d / "Statement.lean").read_text(encoding="utf-8") if (d / "Statement.lean").is_file() else ""
        if not text or not (sha256_text(text) == entry["sha256"] == rec.get("sha256")):
            raise _Stale(f"{d / 'Statement.lean'} is not the candidate recorded in candidates.json (it was edited or is missing); "
                         "use a new --out-dir")
        for name in _CARRIED:
            if (d / name).is_file():
                shutil.copyfile(d / name, self.la / name)
        rec["usage"], rec["calls"], rec["candidate_index"] = book.get("usage") or {}, book.get("calls") or [], entry["index"]
        _write(self.la / "statement.json", json.dumps(rec, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        return rec

    def _candidates_outcome(self, system: Dict[str, Any], ctx: prompts.ProblemContext, book: Dict[str, Any], *,
                            mismatch: bool = False) -> Outcome:
        entries = book["candidates"]
        say = self.say
        say("")
        say("=" * 78)
        say("STATEMENT CANDIDATES WRITTEN BY A LANGUAGE MODEL. They are not produced by AutoEIF's deterministic derivation, and AutoEIF has not judged any faithful.")
        say("=" * 78)
        for c in entries:
            if not c.get("sha256"):
                say(f"candidate {c['index']}: no statement ({c.get('reason', '')[:200]})")
                continue
            say("")
            say(f"candidate {c['index']}: sha256 {c['sha256']}" + (f"  (the same text as candidate {c['duplicate_of']})" if c.get("duplicate_of") else ""))
            say(f"  file: {c['file']}")
            say(f"  counterexample check (model; advisory): {c['sanity']}; fidelity review (advisory): {c['fidelity_verdict']}; "
                f"hypotheses sufficient: {c['sufficient']}")
            say("  hypotheses as written:")
            for h in c["hypotheses"]:
                say(f"    {h}")
            say(f"  conclusion as written: {c['conclusion'][:300]}")
        say("")
        say("Read the Lean text of the candidate you prefer (the files above) before you confirm it: only you can judge whether it "
            "says what you mean. Confirm one with --confirm-statement and the hash of that candidate:")
        for c in entries:
            if c.get("sha256") and not c.get("duplicate_of"):
                say(f"  candidate {c['index']}: " + self.continue_command(c["sha256"]))
        base = {"provider": self.client.label() if self.client else "", "prompt_version": prompts.PROMPT_VERSION,
                **({"reasoning_effort": self.efforts} if self.efforts else {})}
        self._show_usage_line()
        llm = dict(base, candidates=entries, confirmation=None, usage=self._usage(),
                   cost_estimate=self.cost_estimate,
                   reason_code="CONFIRMATION_HASH_MISMATCH" if mismatch else
                   ("STATEMENT_ONLY" if self.options.statement_only else "NOT_CONFIRMED"),
                   reason=("the hash given to --confirm-statement is not the hash of any candidate" if mismatch else
                           "several statement candidates were written; confirm one (--confirm-statement HASH); no proof was attempted"))
        return self._finish(records.STATEMENT_NOT_CONFIRMED, system, llm)

    def _show_usage_line(self) -> None:
        self.say("spent on this run directory so far: " + records.describe_total(self.meter.run_total(), no_prices="no price table"))

    def _statement_failed(self, system: Dict[str, Any], ctx: prompts.ProblemContext, out: StatementOutcome) -> Outcome:
        assert self.client is not None
        self.say(f"No statement was obtained: {out.reason}")
        if out.hint:
            self.say(f"what to do: {out.hint}")
        code = _STATEMENT_STOP_CODES.get(out.stop, "STATEMENT_FAILED")
        llm = {"reason_code": code, "reason": out.reason, "provider": self.client.label(),
               "prompt_version": prompts.PROMPT_VERSION, "confirmation": None, "usage": self._usage(),
               "cost_estimate": self.cost_estimate,
               "attempts": [{k: v for k, v in r.items() if k in ("name", "outcome", "problems")} for r in out.rounds]}
        if out.hint:
            llm["hint"] = out.hint
        return self._finish(records.STATEMENT_FAILED, system, llm)

    def _confirmation(self, rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sha = rec["sha256"]
        if self.yes:
            return {"mode": "unattended", "flag": "--yes", "statement_sha256": sha, "confirmed_by_person": False,
                    "note": records.UNATTENDED_NOTE}
        if self.confirm_sha and self.confirm_sha == sha:
            return {"mode": "person", "flag": "--confirm-statement", "statement_sha256": sha, "confirmed_by_person": True,
                    "note": "the user named the hash of the statement shown"}
        return None

    def _show(self, rec: Dict[str, Any], reading: str, part: str, candidate: Dict[str, Any]) -> None:
        import textwrap

        say = self.say
        say("")
        say("=" * 78)
        say("STATEMENT WRITTEN BY A LANGUAGE MODEL. It is not produced by AutoEIF's deterministic derivation, and AutoEIF has not judged it faithful.")
        say("=" * 78)
        say(f"statement sha256: {rec['sha256']}    (file: {self.la / 'Statement.lean'})")
        if candidate:
            say(f"the system's candidate EIF (system output): {candidate.get('sympy', '')}")
        if reading.strip():
            say("")
            say("Plain-language reading (written by the model; advisory):")
            say(reading.strip())
        say("")
        say("Variables and hypotheses as written in Lean (read from the theorem by the system; those marked * are "
            "hypotheses by name):")
        for i, b in enumerate(rec["binders"], 1):
            say(f"  {i:2d}. {'*' if b['hypothesis'] else ' '} {b['text']}")
        say("Conclusion as written:")
        for line in textwrap.wrap(rec["conclusion"], width=100, initial_indent="  ", subsequent_indent="    "):
            say(line)
        say("")
        say(f"Counterexample check (model; advisory): {rec['sanity']['status']}")
        say(f"Fidelity review (a second model call; advisory, never evidence): {rec['fidelity_verdict']}; "
            f"hypotheses sufficient: {rec.get('sufficient', 'not asked')}")
        if rec.get("library"):
            say(f"Frozen library block: {rec['library']['name']} version {rec['library']['version']} "
                f"(sha256 {rec['library']['sha256']}); written by the repository, not by the model.")
        defs = self._frozen_definitions(part, rec)
        if defs:
            say("")
            say("Definitions used by the statement (" + ("frozen prelude" if all(d["source"] == "frozen prelude" for d in defs)
                                                          else "frozen prelude and library block")
                + "; written by the repository, not by the model; the first lines of each):")
            for d in defs:
                say(f"  {d['name']}" + ("" if d["source"] == "frozen prelude" else f"  ({d['source']})"))
                for ln in d["text"].split("\n"):
                    say("    | " + ln)
        say("")
        say("The Lean text the model wrote (after the fixed prelude), which is what you confirm:")
        lines = part.rstrip().split("\n")
        for ln in lines[:400]:
            say("  | " + ln)
        if len(lines) > 400:
            say(f"  | ... ({len(lines) - 400} more lines in {self.la / 'Statement.lean'})")
        say("")
        say("Read the Lean statement itself before you confirm it: only you can judge whether it says what you mean.")

    def _frozen_definitions(self, part: str, rec: Dict[str, Any]) -> List[Dict[str, str]]:
        """The definitions of the frozen prelude and library block that the headline theorem names (which the model's own reading may
        not be able to see): ``name``, ``source`` and the first lines of each."""
        from .statement import prelude_text

        sources = [("frozen prelude", prelude_text())]
        if self.library is not None:
            sources.append((f"frozen library block `{self.library.name}`", self.library.text))
        bound = [name for b in rec.get("binders", []) for name in b.get("names", [])]
        return [{"name": d.name, "source": d.source, "text": d.text}
                for d in frozen_definitions(headline_text(part), sources, exclude=bound)]

    def _not_run(self, refusal: tuple[str, str], system: Dict[str, Any]) -> Outcome:
        code, reason = refusal
        self.say(f"lean-assist did not run: {reason}")
        llm = {"reason_code": code, "reason": reason, "confirmation": None}
        return self._finish(records.NOT_RUN, system, llm)

    # -- outputs -----------------------------------------------------------------------------------
    def _finish(self, status: str, system: Dict[str, Any], llm: Dict[str, Any], *, reading: str = "", fidelity: str = "",
                part: str = "", statement: str = "", proof: Optional[str] = None, verification: str = "",
                theorem: str = "", candidate: Optional[Dict[str, Any]] = None) -> Outcome:
        if status != records.NOT_RUN:
            llm["run_record"] = self._run_record()
        stated = llm.get("statement")
        if isinstance(stated, dict) and part and "frozen_definitions" not in stated:
            llm["statement"] = dict(stated, frozen_definitions=self._frozen_definitions(part, stated))
        report = records.build_report(status=status, system=system, llm_lean=llm)
        md = records.render_markdown(report, reading=reading, fidelity=fidelity, statement_part=part)
        _write(self.out_dir / "report.md", md)
        _write(self.out_dir / "report.json", json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        if self.options.bundle and statement:
            self._bundle(report, md, statement, proof, verification, reading, fidelity, theorem, candidate or {})
        return Outcome(report["llm_lean"]["exit_code"], status, report, md)

    def _bundle(self, report: Dict[str, Any], md: str, statement: str, proof: Optional[str], verification: str,
                reading: str, fidelity: str, theorem: str, candidate: Dict[str, Any]) -> None:
        from ..bundle import spec_record

        ht = self.la / "headline-type.txt"
        headline_type = ht.read_text(encoding="utf-8") if ht.is_file() else ""
        from ..formal.config import DEFAULT_CONFIG

        ledger = getattr(self.provider, "ledger", None)
        rows = records.sanitized_ledger(ledger.records()) if ledger is not None and hasattr(ledger, "records") else []
        recs = [{"schema": "autoeif_lean_assist_record_v1", **c}
                for c in self.prior_calls + [c.record() for c in (self.client.calls if self.client else [])]]
        raw = self.spec_raw if self.spec_raw is not None else spec_record(self.spec)
        records.write_bundle(
            self.out_dir / "bundle", report=report, report_md=md, spec_text=json.dumps(raw, indent=2, sort_keys=True),
            candidate=candidate, statement=statement, proof=proof, verification=verification, reading=reading,
            fidelity=fidelity, ledger_rows=rows, records=recs, theorem=theorem, estimand=self.spec.estimand.describe(),
            library=self.library,
            model=self.spec.model.describe(), config=self.config or DEFAULT_CONFIG,
            headline_type=headline_type, run_record=report["llm_lean"].get("run_record"))
