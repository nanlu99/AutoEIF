"""Stage 2 of ``lean-assist``: the model writes the statement, the system checks it, two more calls review it.

    statement call -> static checks -> Lean compile (exactly one ``sorry``) -> up to ``MAX_STATEMENT_ROUNDS - 1`` repairs
    sanity call ("is it false as written?") -> on a defect, one repair of up to ``MAX_SANITY_REPAIR_TRIES`` tries
        and another check (``MAX_SANITY_ROUNDS`` checks in all)
    reading call (plain language) -> fidelity call (a second review, advisory)

A statement can also be sent back to the counterexample check once more with the reports of a prover that found it false
(:meth:`StatementStage.recheck`): a check that finds a defect repairs the statement and reviews the repaired one.

The sanity check, the reading and the fidelity review are MODEL output. They are shown to the user at confirmation,
labelled as such, and never decide anything: the statement is accepted into the proof stage only because the user
confirms it. The system's own checks here are the static checks and the Lean compile.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import prompts
from .lean_io import LeanRun, errors, format_errors, sorry_warnings
from .model import ModelClient, ProviderUnavailable
from .statement import (
    HEADLINE,
    assemble_statement,
    check_statement,
    dump_suffix,
    fenced_blocks,
    headline_dump,
    own_part,
)

MAX_STATEMENT_ROUNDS = 4          # the first attempt and up to three repairs
MAX_SANITY_ROUNDS = 2             # sanity checks; a defect after the last one stays recorded
MAX_SANITY_REPAIR_TRIES = 3

CompileFn = Callable[[str, Path, str], LeanRun]


@dataclass
class StatementOutcome:
    ok: bool
    stop: str = ""                      # "" | statement_failed | lean_unavailable | provider_unavailable | provider_failures | cost_limit
    reason: str = ""
    hint: str = ""                      # what to change, when the stop names a provider file key
    statement: str = ""                 # the full file: prelude, header, the model's part
    part: str = ""                      # the model's part
    headline_dump: str = ""
    sanity: Dict[str, Any] = field(default_factory=dict)
    reading: str = ""
    fidelity: str = ""
    fidelity_verdict: str = "not asked"
    sufficient: str = "not asked"            # the reviewer's SUFFICIENT answer: yes | no | unclear
    rounds: List[Dict[str, Any]] = field(default_factory=list)
    unchanged: bool = False                  # a recheck that left the statement as it was


def _lean_block(reply: str) -> str:
    blocks = [b for lab, b in fenced_blocks(reply) if lab in ("lean", "lean4", "")]
    return max(blocks, key=len) if blocks else ""


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _statement_compile_ok(run: LeanRun) -> bool:
    return bool(run.ran and run.returncode == 0 and not errors(run.output) and sorry_warnings(run.output) == 1)


class StatementStage:
    def __init__(self, ctx: prompts.ProblemContext, client: ModelClient, compile_fn: CompileFn, prelude: str,
                 out_dir: Path | str, *, log: Optional[Callable[[str], None]] = None, candidate: tuple[int, int] = (1, 1)):
        self.ctx, self.client, self.compile_fn, self.prelude = ctx, client, compile_fn, prelude
        self.candidate = candidate
        self.dir = Path(out_dir)
        self.log = log or (lambda message: None)
        self.rounds: List[Dict[str, Any]] = []

    # one attempt: the model's reply -> a statement that passes the static checks and compiles
    def _attempt(self, name: str, prompt: str) -> tuple[Optional[str], str, str, str]:
        """``(statement, part, feedback, dump)``: ``statement`` is set when the attempt succeeded."""
        call = self.client.ask(name, prompt, stage="statement")
        rec: Dict[str, Any] = {"name": name, "call": call.record()}
        self.rounds.append(rec)
        if not call.ok:
            rec["outcome"] = "MODEL_CALL_FAILED"
            fb = (("your reply was cut off by the output limit; write less" if call.cut_off else
                   f"the model call failed ({call.blocker or call.status})") + "; no statement was received")
            return None, "", fb, ""
        part = _lean_block(call.text)
        if not part.strip():
            rec["outcome"] = "NO_LEAN_BLOCK"
            return None, "", "your reply has no ```lean block; return your part in ONE ```lean fenced block", ""
        text = assemble_statement(part, self.prelude, self.ctx.candidate_sha256, prompts.PROMPT_VERSION)
        _write(self.dir / name / "Statement.lean", text)
        problems = check_statement(text, self.prelude)
        if problems:
            rec["outcome"] = "STATIC_CHECKS_FAILED"
            rec["problems"] = problems
            return None, own_part(text, self.prelude), "STATIC CHECKS FAILED:\n- " + "\n- ".join(problems), ""
        run = self.compile_fn(text + dump_suffix(text), self.dir / name, "Check.lean")
        rec["lean"] = {"status": run.status, "returncode": run.returncode, "seconds": run.seconds}
        _write(self.dir / name / "lean.out", run.output)
        if run.status == "UNAVAILABLE":
            rec["outcome"] = "LEAN_UNAVAILABLE"
            raise _LeanUnavailable(run.reason)
        if _statement_compile_ok(run):
            dump = headline_dump(run.output, text)
            if not dump:
                rec["outcome"] = "NO_HEADLINE_TYPE"
                return None, own_part(text, self.prelude), ("Lean printed no type for the headline theorem "
                                                            f"`{HEADLINE}`: it must be declared exactly once, at the top level"), ""
            rec["outcome"] = "COMPILED"
            return text, own_part(text, self.prelude), "", dump
        rec["outcome"] = "COMPILE_FAILED"
        n = sorry_warnings(run.output)
        fb = (format_errors(run.output, [("statement file", 1, 10 ** 9)])
              or f"exit code {run.returncode}; `declaration uses sorry` count = {n} (expected exactly 1)")
        if run.status == "TIMEOUT":
            fb = run.reason
        return None, own_part(text, self.prelude), fb, ""

    def _produce(self, label: str, first_prompt: str, tries: int, previous: str = "") -> tuple[Optional[str], str, str, str]:
        prompt, part, fb = first_prompt, previous, ""
        for k in range(1, tries + 1):
            stmt, part_k, fb, dump = self._attempt(f"{label}-{k}", prompt)
            if stmt is not None:
                return stmt, part_k, "", dump
            part = part_k or part
            prompt = prompts.statement_repair_prompt(self.ctx, part, fb)
        return None, part, fb, ""

    def _advisory(self, name: str, prompt: str, stage: str):
        """A review call: if the model cannot be asked, the review is simply not obtained (it decides nothing)."""
        try:
            return self.client.ask(name, prompt, stage=stage)
        except ProviderUnavailable as exc:
            if exc.code in ("COST_LIMIT", "PROVIDER_FAILURES"):
                raise                       # the stage stops: a statement saved without its reviews would stay without them
            return None

    def run(self) -> StatementOutcome:
        out = StatementOutcome(False)
        try:
            return self._run(out)
        except ProviderUnavailable as exc:
            out.stop, out.reason, out.hint, out.rounds = _stop_of(exc), str(exc), exc.hint, self.rounds
        except _LeanUnavailable as exc:
            out.stop, out.reason, out.rounds = "lean_unavailable", str(exc), self.rounds
        return out

    def recheck(self, statement: str, part: str, dump: str, reports: List[str]) -> StatementOutcome:
        """Send a statement back to the counterexample check with the reports of a prover (model output). A defect is repaired
        as in the first pass and the repaired statement is reviewed again; with no defect the outcome is ``unchanged``."""
        out = StatementOutcome(False)
        try:
            return self._reviewed(out, statement, part, dump, reports)
        except ProviderUnavailable as exc:
            out.stop, out.reason, out.hint, out.rounds = _stop_of(exc), str(exc), exc.hint, self.rounds
        except _LeanUnavailable as exc:
            out.stop, out.reason, out.rounds = "lean_unavailable", str(exc), self.rounds
        return out

    def _run(self, out: StatementOutcome) -> StatementOutcome:
        index, count = self.candidate
        stmt, part, fb, dump = self._produce("statement", prompts.statement_prompt(self.ctx, self.prelude, index=index, count=count),
                                             MAX_STATEMENT_ROUNDS)
        if stmt is None:
            out.stop, out.reason, out.part, out.rounds = (
                "statement_failed", f"no statement passed the static checks and the Lean compile in "
                f"{MAX_STATEMENT_ROUNDS} attempts; last problem: {fb[:400]}", part, self.rounds)
            return out
        return self._reviewed(out, stmt, part, dump, None)

    def _reviewed(self, out: StatementOutcome, stmt: str, part: str, dump: str,
                  reports: Optional[List[str]]) -> StatementOutcome:
        original = stmt
        # sanity: is the statement false as written?
        sanity: Dict[str, Any] = {"status": "UNCLEAR", "checks": [], "repairs": 0}
        if reports:
            sanity["prover_reports"] = len(reports)
        for k in range(1, MAX_SANITY_ROUNDS + 1):
            call = self._advisory(f"sanity-{k}", prompts.sanity_prompt(self.ctx, part, reports if k == 1 else None), "sanity")
            verdict = prompts.sanity_verdict(call.text) if call is not None and call.ok else "UNCLEAR"
            sanity["checks"].append({"call": call.record() if call is not None else None, "verdict": verdict,
                                     "text_sha256": call.reply_sha256 if call is not None else ""})
            _write(self.dir / f"sanity-{k}.txt", call.text if call is not None else "")
            if verdict != "DEFECT":
                sanity["status"] = "SOUND" if verdict == "SOUND" else "UNCLEAR"
                break
            sanity["status"] = "DEFECT_UNRESOLVED"
            if k == MAX_SANITY_ROUNDS:
                break
            assert call is not None
            issues = prompts.sanity_issue_text(call.text)
            new, new_part, fb, new_dump = self._produce(
                f"sanity-repair-{k}", prompts.statement_repair_prompt(
                    self.ctx, part, "A reviewer judged the statement FALSE or VACUOUS AS WRITTEN:\n" + issues),
                MAX_SANITY_REPAIR_TRIES, previous=part)
            sanity["repairs"] += 1
            if new is None:
                sanity["repair_failed"] = fb[:400]
                break
            stmt, part, dump = new, new_part, new_dump
        out.sanity = sanity
        out.statement, out.part, out.headline_dump = stmt, part, dump
        if reports and stmt == original:
            out.ok, out.unchanged, out.rounds = True, True, self.rounds
            return out
        # the plain reading and the second review, both advisory
        reading = self._advisory("reading", prompts.reading_prompt(self.ctx, part), "reading")
        out.reading = reading.text if reading is not None and reading.ok else ""
        _write(self.dir / "reading.txt", out.reading)
        fid = self._advisory("fidelity", prompts.fidelity_prompt(self.ctx, part, out.reading or "(no reading was produced)"),
                             "fidelity")
        out.fidelity = fid.text if fid is not None and fid.ok else ""
        out.fidelity_verdict = prompts.fidelity_verdict(fid.text) if fid is not None and fid.ok else "not obtained"
        out.sufficient = prompts.fidelity_sufficient(fid.text) if fid is not None and fid.ok else "not obtained"
        _write(self.dir / "fidelity.txt", out.fidelity)
        out.ok, out.rounds = True, self.rounds
        return out


class _LeanUnavailable(RuntimeError):
    pass


def _stop_of(exc: ProviderUnavailable) -> str:
    return {"COST_LIMIT": "cost_limit", "PROVIDER_FAILURES": "provider_failures"}.get(exc.code, "provider_unavailable")
