"""Stage 4 of ``lean-assist``: the proof loop, with accumulation.

State: an ordered list of lemma items, each ACCEPTED (compiled, rests on no open lemma, kept for good) or OPEN (a placeholder
with ``sorry`` that a model planned, or a lemma that compiles but rests on a placeholder). Items keep their order of
introduction unless a dependency requires another order: a lemma is placed after every lemma it mentions and before every
lemma that mentions it (:func:`arrange`); a cycle of mentions refuses the round.

Each round the model may send ``lemmas`` (complete lemmas), ``plan`` (statements with ``sorry``: new open lemmas) and the main
``proof``. The system assembles ``statement + items + new plan statements + new lemmas + main proof`` itself, compiles it once and

* turns every declaration that has no error, no ``sorry`` and no use of an open or failed lemma into an ACCEPTED lemma;
* keeps a placeholder, and a lemma that waits for one, as OPEN;
* returns a new lemma whose name is an open one's to the open text when it failed (a failed replacement reverts);
* drops a failed lemma (the model sees its text and the errors once);
* when the whole file compiles without error and without ``sorry`` (so no open lemma is left), hands it to the acceptance stage
  (:mod:`autoeif.lean_assist.accept`), which alone decides.

The loop also stops early, with a reason code, when it is stalled (:class:`StallGuards`): replies lost at the output limit in
consecutive rounds (``OUTPUT_LIMIT_LOOP``), an open lemma that no reply attempts while other lemmas are accepted
(``DEFERRED_CORE_LEMMA``), or consecutive replies that carry a ``verdict`` block ``STATEMENT_FALSE: ...``
(``STATEMENT_CLAIMED_FALSE``).

The model never sees a verdict beyond Lean's errors (truncated) and the acceptance reason; it cannot change the statement: it only
supplies the text of the two regions.
"""
from __future__ import annotations

import heapq
import json
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import prompts
from .accept import AcceptanceResult
from .lean_io import (
    ALLOWED_AXIOMS,
    LeanRun,
    Message,
    axioms_of,
    errors,
    format_errors,
    sorry_warnings,
)
from .model import ModelClient, ProviderUnavailable
from .statement import (
    HEADLINE,
    Chunk,
    assemble_proof,
    declaration_signature,
    forbidden_hits,
    lemma_context,
    qualified_headline,
    split_declarations,
    strip_comments,
    with_audit,
)

DEFAULT_ROUNDS = 20
MAX_ROUNDS_CAP = 100
DEFAULT_WALL_S = 7200
MAX_CONSECUTIVE_FAILURES = 3
DEFAULT_STALL_ROUNDS = 3
DEFAULT_DEFERRAL_ROUNDS = 8
DEFAULT_FALSE_ROUNDS = 3
MAX_GUARD_ROUNDS = 100
#: A reply that is empty although the call used at least this share of the output limit is a reply lost to hidden reasoning.
LOST_SHARE = 0.9

CompileFn = Callable[[str, Path, str], LeanRun]
AcceptFn = Callable[[str, str, Path], AcceptanceResult]

ACCEPTED, OPEN = "accepted", "open"


@dataclass(frozen=True)
class StallGuards:
    """Early stops of the proof loop; ``0`` switches a guard off.

    ``stall_rounds``: consecutive rounds whose reply is lost at the output limit (``OUTPUT_LIMIT_LOOP``).
    ``deferral_rounds``: rounds in which an open lemma is not attempted while other lemmas are accepted (``DEFERRED_CORE_LEMMA``).
    ``false_rounds``: consecutive rounds whose reply asserts, in a ``verdict`` block, that the statement is false
    (``STATEMENT_CLAIMED_FALSE``)."""

    stall_rounds: int = DEFAULT_STALL_ROUNDS
    deferral_rounds: int = DEFAULT_DEFERRAL_ROUNDS
    false_rounds: int = DEFAULT_FALSE_ROUNDS

    def record(self) -> Dict[str, int]:
        return {"stall_rounds": self.stall_rounds, "deferral_rounds": self.deferral_rounds, "false_rounds": self.false_rounds}


@dataclass(frozen=True)
class ProofOptions:
    max_rounds: int = DEFAULT_ROUNDS
    wall_s: int = DEFAULT_WALL_S
    max_output_tokens: int = 32768
    toolchain: str = ""
    guards: StallGuards = field(default_factory=StallGuards)


@dataclass
class Item:
    """One lemma of the file: its status and its text."""

    status: str
    name: Optional[str]
    text: str


@dataclass
class Part:
    """One declaration of the lemma block of a round: where it came from (``item`` already kept, ``plan`` or ``new``) and, for a
    new lemma that replaces an open one, the open text it reverts to when it fails."""

    kind: str
    chunk: Chunk
    status: str = ""
    old: Optional[str] = None


@dataclass
class ProofOutcome:
    proved: bool = False
    # proved | rounds_exhausted | wall_budget | provider_unavailable | provider_failures | verifier_unavailable | cost_limit |
    # output_limit_loop | deferred_core_lemma | statement_claimed_false
    stop: str = ""
    reason: str = ""
    stalled_item: str = ""           # the open lemma of a deferred_core_lemma stop
    hint: str = ""                   # what to do about a stall
    false_claims: List[Dict[str, Any]] = field(default_factory=list)   # [{"round", "reason"}] of the verdict blocks
    seed: Dict[str, Any] = field(default_factory=dict)                  # lemmas carried over from an earlier statement
    rounds: List[Dict[str, Any]] = field(default_factory=list)
    accepted_lemmas: List[str] = field(default_factory=list)
    open_lemmas: List[str] = field(default_factory=list)
    proof_text: str = ""             # the accepted file (with its audit line), when proved
    acceptance: Optional[AcceptanceResult] = None
    seconds: float = 0.0


@lru_cache(maxsize=4096)
def mention_regex(name: str, namespace: str = "") -> "re.Pattern[str]":
    """The pattern of a mention of the lemma ``name`` declared in ``namespace``: the short name, or a name qualified by the namespace
    or by a tail of it (``_root_.`` before the full name included)."""
    parts = namespace.split(".") if namespace else []
    prefixes = ["_root_." + namespace + "." if namespace else "_root_."]
    prefixes += [".".join(parts[i:]) + "." for i in range(len(parts))]
    alt = "|".join(re.escape(p) for p in prefixes)
    return re.compile(r"(?<![\w.'])(?:" + alt + r")?" + re.escape(name) + r"(?![\w'])")


def mentions(text: str, name: Optional[str], namespace: str = "") -> bool:
    """Whether ``text`` (comments removed) mentions the lemma ``name``."""
    return bool(name) and bool(mention_regex(name, namespace).search(strip_comments(text)))


def uses(text: str, names: set, namespace: str = "") -> Optional[str]:
    """A name of ``names`` that ``text`` mentions (comments removed), or ``None``."""
    code = strip_comments(text)
    for n in sorted(names):
        if mention_regex(n, namespace).search(code):
            return n
    return None


def has_sorry(text: str) -> bool:
    return bool(re.search(r"\bsorry\b", strip_comments(text)))


class PlacementCycle(Exception):
    """The lemmas of a round mention each other in a cycle, so no order of the lemma block compiles them."""

    def __init__(self, names: List[str]):
        super().__init__("; ".join(names))
        self.names = names


def arrange(items: List[Item], new_lemmas: List[Chunk], new_plans: List[Chunk], namespace: str = "") -> List[Part]:
    """The lemma block of a round: the kept items (an open one replaced by a new lemma of the same name), the new plan statements,
    then the other new lemmas, in that base order, with dependencies respected.

    A declaration is placed after every declaration it mentions and before every declaration that mentions it; among the valid
    orders the one closest to the base order is taken (so a replacement keeps the position of its placeholder unless it uses a
    lemma accepted after that position, or an earlier lemma uses it). Kept items never wait for a lemma that is new this round:
    they compiled without it. Raises :class:`PlacementCycle` when the mentions form a cycle."""
    repl = {c.name: c for c in new_lemmas if c.name}
    base: List[Part] = []
    used: set = set()
    for it in items:
        if it.status == OPEN and it.name in repl:
            base.append(Part("new", repl[it.name], "", it.text))
            used.add(it.name)
        else:
            base.append(Part("item", Chunk(it.name, it.text), it.status))
    base += [Part("plan", c) for c in new_plans]
    base += [Part("new", c) for c in new_lemmas if c.name not in used]
    n = len(base)
    deps: List[set] = [set() for _ in range(n)]
    for i, p in enumerate(base):
        for j, q in enumerate(base):
            if i == j or not q.chunk.name or q.chunk.name == p.chunk.name:
                continue
            if p.kind == "item" and (j > i or (q.kind in ("plan", "new") and q.old is None)):
                continue
            if p.kind == "item" and p.status == ACCEPTED and q.old is not None:
                continue                  # an accepted lemma rests on no open lemma, whatever its text seems to mention
            if mentions(p.chunk.text, q.chunk.name, namespace):
                deps[i].add(j)
    waiting = [len(d) for d in deps]
    users: List[List[int]] = [[] for _ in range(n)]
    for i, d in enumerate(deps):
        for j in d:
            users[j].append(i)
    ready = [i for i in range(n) if waiting[i] == 0]
    heapq.heapify(ready)
    order: List[int] = []
    while ready:
        i = heapq.heappop(ready)
        order.append(i)
        for u in users[i]:
            waiting[u] -= 1
            if waiting[u] == 0:
                heapq.heappush(ready, u)
    if len(order) < n:
        raise PlacementCycle(_cycle([i for i in range(n) if i not in set(order)], deps, base))
    return [base[i] for i in order]


def _cycle(stuck: List[int], deps: List[set], base: List[Part]) -> List[str]:
    """The names along one cycle among the ``stuck`` declarations (each mentions the next, the last mentions the first)."""
    rem = set(stuck)
    seen: List[int] = []
    cur = min(rem)
    while cur not in seen:
        seen.append(cur)
        cur = min(d for d in deps[cur] if d in rem)
    ring = seen[seen.index(cur):]
    return [base[i].chunk.name or "(unnamed)" for i in ring]


def evaluate(parts: List[Part], lines: List[Tuple[Chunk, int, int]], errs: List[Message], proof_lines: Tuple[int, int],
             has_proof: bool, namespace: str = "") -> Dict[str, Any]:
    """Classify every declaration of a round from Lean's errors (``lines`` are the chunks' line ranges in the file)."""
    def within(a: int, b: int) -> List[Message]:
        return [m for m in errs if a <= m.line <= b]

    failed: set = set()
    unclosed: set = set()
    items: List[Item] = []
    newly_accepted: List[str] = []
    failed_texts: List[str] = []
    for part, (chunk, a, b) in zip(parts, lines):
        e = within(a, b)
        reason = "error" if e else ""
        if not reason and failed:
            dep = uses(chunk.text, failed, namespace)
            if dep:
                reason = f"uses the failed lemma `{dep}`"
        if reason:
            if chunk.name:
                failed.add(chunk.name)
            if part.kind == "new" and part.old is not None:
                items.append(Item(OPEN, chunk.name, part.old))      # a failed replacement reverts to the placeholder
                unclosed.add(chunk.name or "")
                failed.discard(chunk.name or "")
            if part.kind != "item":
                failed_texts.append(chunk.text)
            continue
        dep = uses(chunk.text, unclosed - {""}, namespace) if unclosed else None
        if has_sorry(chunk.text) or dep:
            items.append(Item(OPEN, chunk.name, chunk.text))
            if chunk.name:
                unclosed.add(chunk.name)
        else:
            items.append(Item(ACCEPTED, chunk.name, chunk.text))
            if part.kind != "item" or part.status == OPEN:
                newly_accepted.append(chunk.name or "(unnamed)")
    pe = within(*proof_lines) if has_proof else []
    covered = {ln for _, a, b in lines for ln in range(a, b + 1)}
    other = [m for m in errs if m.line not in covered and not (proof_lines[0] <= m.line <= proof_lines[1])]
    return {"items": items, "newly_accepted": newly_accepted, "failed_texts": failed_texts, "proof_errors": pe, "other_errors": other}


_UNKNOWN_NAME = re.compile(r"[Uu]nknown (?:identifier|constant)\s+['`]([^'`]+)['`]")


def name_hints(errs: List[Message], items: List[Item], namespace: str) -> List[str]:
    """One hint per unresolved name of Lean's errors that is the name of an accepted or open lemma of the file."""
    known: Dict[str, Tuple[str, str]] = {}
    for it in items:
        if it.name:
            full = prompts.qualified(namespace, it.name)
            known[it.name] = known[full] = (full, it.status)
    hints: List[str] = []
    seen: set = set()
    for m in errs:
        for found in _UNKNOWN_NAME.findall(m.text):
            bare = found[len("_root_."):] if found.startswith("_root_.") else found
            if bare in known and found not in seen:
                seen.add(found)
                full, status = known[bare]
                hints.append(f"`{found}` does not resolve, but the {status} lemma `{full}` is in this file: write `{full}` "
                             "(or its short name inside the namespace), without `_root_.`.")
    return hints


class ProofLoop:
    def __init__(self, statement: str, client: ModelClient, compile_fn: CompileFn, accept_fn: AcceptFn,
                 out_dir: Path | str, *, options: ProofOptions, reference_dump: str = "", library_section: str = "",
                 block_signatures: str = "", statement_view: Optional[Callable[[str], str]] = None,
                 clock: Callable[[], float] = time.monotonic, log: Optional[Callable[[str], None]] = None,
                 seed_lemmas: Sequence[str] = (), attempt_label: str = ""):
        self.statement, self.client, self.compile_fn, self.accept_fn = statement, client, compile_fn, accept_fn
        self.dir = Path(out_dir)
        self.options = options
        self.library_section = library_section
        self.block_signatures = block_signatures
        self.statement_view = statement_view or (lambda text: text)
        self.clock = clock
        self.log = log or (lambda message: None)
        self.theorem = qualified_headline(statement)
        self.context = lemma_context(statement)
        self.seed_lemmas = list(seed_lemmas)
        self.attempt_label = attempt_label

    # one compile, reused when the same source was compiled before (a resumed run)
    def _compile(self, source: str, rd: Path) -> LeanRun:
        meta = _read_json(rd / "compile.json")
        sha = _sha(source)
        if meta and meta.get("source_sha256") == sha and meta.get("status") == "RAN" and (rd / "lean.out").is_file():
            return LeanRun("RAN", meta.get("returncode"), (rd / "lean.out").read_text(encoding="utf-8"),
                           float(meta.get("seconds", 0.0)), bool(meta.get("contained")), str(meta.get("containment", "none")))
        run = self.compile_fn(source, rd, "Check.lean")
        (rd / "lean.out").write_text(run.output, encoding="utf-8")
        (rd / "compile.json").write_text(json.dumps({"source_sha256": sha, "status": run.status, "returncode": run.returncode,
                                                     "seconds": run.seconds, "contained": run.contained,
                                                     "containment": run.containment}), encoding="utf-8")
        return run

    def _seed(self, out: ProofOutcome) -> List[Item]:
        """The lemmas carried over from an earlier statement: those that still compile (no model call) are kept as accepted."""
        chunks = [c for text in self.seed_lemmas for c in split_declarations(text)]
        if not chunks:
            return []
        out.seed = {"offered": [c.name or "(unnamed)" for c in chunks], "kept": [], "dropped": []}
        rd = self.dir / "round-00"
        rd.mkdir(parents=True, exist_ok=True)
        try:
            parts = arrange([], chunks, [], self.context.namespace)
        except PlacementCycle:
            out.seed["dropped"] = list(out.seed["offered"])
            return []
        asm = assemble_proof(self.statement, [p.chunk for p in parts], "sorry")
        source = with_audit(asm.text, self.statement)
        (rd / "Round.lean").write_text(source, encoding="utf-8")
        run = self._compile(source, rd)
        if not run.ran:
            out.seed["dropped"] = list(out.seed["offered"])
            return []
        ev = evaluate(parts, asm.chunk_lines, errors(run.output), (asm.proof_first_line, asm.proof_last_line), False,
                      self.context.namespace)
        kept = [i for i in ev["items"] if i.status == ACCEPTED]
        out.seed["kept"] = [i.name or "(unnamed)" for i in kept]
        out.seed["dropped"] = [n for n in out.seed["offered"] if n not in out.seed["kept"]]
        (rd / "round.json").write_text(json.dumps({"round": 0, "seed": out.seed}, indent=1, sort_keys=True), encoding="utf-8")
        return kept

    @staticmethod
    def _stop_claimed_false(out: ProofOutcome, streak: int) -> None:
        out.stop = "statement_claimed_false"
        out.reason = (f"the prover asserted in {streak} consecutive rounds that the statement is false as written "
                      f"(last report: {out.false_claims[-1]['reason'][:300]})")
        out.hint = "the statement goes back to the counterexample check with the prover's reports"

    def _loss_reason(self, streak: int) -> Tuple[str, str]:
        return (f"{streak} consecutive replies were lost at the output limit (the reply was cut off before it was complete, or hidden "
                "reasoning used the whole output budget), so nothing was checked in those rounds",
                "raise the output limit (--max-output-tokens, up to 64000 with \"allow_large_output\": true in the provider file) "
                "or change the reasoning effort (--proof-effort), then run the same command again")

    def run(self) -> ProofOutcome:
        out = ProofOutcome(stop="rounds_exhausted")
        guards = self.options.guards
        ns = self.context.namespace
        started = self.clock()
        items: List[Item] = self._seed(out)
        failed_texts: List[str] = []
        last_proof, last_errors = "", ""
        consecutive = 0
        loss_streak = 0
        false_streak = 0
        deferred: Dict[str, int] = {}
        claimed_false = False
        for k in range(1, self.options.max_rounds + 1):
            if claimed_false:
                self._stop_claimed_false(out, false_streak)
                break
            if k > 1 and self.clock() - started >= self.options.wall_s:
                out.stop, out.reason = "wall_budget", f"the wall-time budget of {self.options.wall_s} s was spent"
                break
            rd = self.dir / f"round-{k:02d}"
            rd.mkdir(parents=True, exist_ok=True)
            prompt = prompts.proof_prompt(
                self.statement_view(self.statement), headline=HEADLINE, round_no=k, max_rounds=self.options.max_rounds,
                max_output_tokens=self.options.max_output_tokens, toolchain=self.options.toolchain or "4",
                accepted=[(declaration_signature(i.text), i.name) for i in items if i.status == ACCEPTED],
                open_lemmas=[(i.text, i.name) for i in items if i.status == OPEN], failed=failed_texts, proof=last_proof,
                errors=last_errors, library_block=self.library_section,
                block_signatures=self.block_signatures, namespace=ns, opens=self.context.opens, attempt=self.attempt_label)
            self.log(f"[lean-assist proof] round {k}/{self.options.max_rounds}")
            try:
                call = self.client.ask(f"proof-{k:02d}", prompt, stage="proof")
            except ProviderUnavailable as exc:
                out.stop = {"COST_LIMIT": "cost_limit", "PROVIDER_FAILURES": "provider_failures"}.get(exc.code, "provider_unavailable")
                out.reason, out.hint = str(exc), exc.hint
                break
            rec: Dict[str, Any] = {"round": k, "call": call.record(), "accepted_before": sum(i.status == ACCEPTED for i in items),
                                   "open_before": sum(i.status == OPEN for i in items)}
            out.rounds.append(rec)
            failed_texts = []
            lost = (not call.ok and call.cut_off) or (
                call.ok and not call.text.strip() and call.completion_tokens >= LOST_SHARE * self.options.max_output_tokens)
            loss_streak = loss_streak + 1 if lost else 0
            if lost and guards.stall_rounds and loss_streak >= guards.stall_rounds:
                rec["outcome"], rec["headline"] = "OUTPUT_LIMIT_LOOP", "reply lost at the output limit"
                out.reason, out.hint = self._loss_reason(loss_streak)
                out.stop = "output_limit_loop"
                self._finish(rd, rec)
                break
            if not call.ok:
                consecutive += 1
                rec["outcome"] = "MODEL_CALL_FAILED"
                rec["headline"] = "reply cut off by the output limit" if call.cut_off else f"model call failed ({call.blocker or call.status})"
                last_errors = ("Your last reply was CUT OFF by the output-token limit before it was complete, so nothing was "
                               "checked: reason less, write a SMALLER step (one lemma), and return a complete reply." if call.cut_off else
                               f"The model request failed ({call.blocker or call.status}); nothing was checked. Return the reply again.")
                if not call.cut_off and consecutive >= MAX_CONSECUTIVE_FAILURES:
                    out.stop, out.reason = "provider_failures", f"{consecutive} model requests in a row failed: {rec['headline']}"
                    self._finish(rd, rec)
                    break
                self._finish(rd, rec)
                continue
            consecutive = 0
            claim = prompts.parse_verdict(call.text)
            if claim is None:
                false_streak = 0
            else:
                false_streak += 1
                out.false_claims.append({"round": k, "reason": claim[:2000]})
                rec["claims_statement_false"] = True
                claimed_false = bool(guards.false_rounds) and false_streak >= guards.false_rounds     # stops after this round
            parsed = prompts.parse_proof_reply(call.text)
            if all(v is None for v in parsed.values()):
                rec["outcome"], rec["headline"] = "MALFORMED_REPLY", "no ```lemmas, ```plan or ```proof block in the reply"
                last_errors = "Your reply had no ```lemmas, ```plan or ```proof block. Use those fenced blocks."
                self._finish(rd, rec)
                continue
            lem_text, plan_text, proof_text = parsed["lemmas"] or "", parsed["plan"] or "", parsed["proof"] or ""
            (rd / "lemmas.lean").write_text(lem_text, encoding="utf-8")
            (rd / "plan.lean").write_text(plan_text, encoding="utf-8")
            (rd / "proof.lean").write_text(proof_text, encoding="utf-8")
            hits = forbidden_hits(lem_text + "\n" + proof_text, scope_commands=True) + forbidden_hits(
                plan_text, allow_sorry=True, scope_commands=True)
            if hits:
                rec["outcome"], rec["headline"] = "FORBIDDEN_CONSTRUCTS", "forbidden constructs: " + ", ".join(sorted(set(hits)))
                failed_texts = [t for t in (lem_text, plan_text) if t.strip()]
                last_proof = proof_text
                last_errors = "Forbidden constructs in your reply (nothing was compiled): " + ", ".join(sorted(set(hits)))
                self._finish(rd, rec)
                continue
            taken = {i.name for i in items if i.name and (i.status == ACCEPTED)}
            known = {i.name for i in items if i.name}
            new_lemmas: List[Chunk] = []
            dropped: List[Chunk] = []
            for ch in split_declarations(lem_text):
                (dropped if ch.name in taken else new_lemmas).append(ch)
            new_plans = [ch for ch in split_declarations(plan_text) if ch.name not in known and ch.name not in {c.name for c in new_lemmas}]
            rec["dropped_repeats"] = [c.name for c in dropped]
            try:
                parts = arrange(items, new_lemmas, new_plans, ns)
            except PlacementCycle as exc:
                rec["outcome"] = "PLACEMENT_CYCLE"
                rec["headline"] = "the lemmas mention each other in a cycle: " + " -> ".join(exc.names + exc.names[:1])
                rec["cycle"] = exc.names
                failed_texts = [t for t in (lem_text, plan_text) if t.strip()]
                last_proof = proof_text
                last_errors = ("Nothing was compiled: the lemmas of your reply and the kept lemmas mention each other in a cycle ("
                               + " -> ".join(exc.names + exc.names[:1]) + "), so no order of the lemma block can compile them. "
                               "Break the cycle: state one of them without using the other.")
                self._finish(rd, rec)
                continue
            has_proof = bool(proof_text.strip())
            asm = assemble_proof(self.statement, [p.chunk for p in parts], proof_text if has_proof else "sorry")
            source = with_audit(asm.text, self.statement)
            (rd / "Round.lean").write_text(source, encoding="utf-8")
            run = self._compile(source, rd)
            rec["lean"] = {"status": run.status, "returncode": run.returncode, "seconds": run.seconds}
            if run.status == "UNAVAILABLE":
                rec["outcome"], rec["headline"] = "LEAN_UNAVAILABLE", run.reason
                out.stop, out.reason = "verifier_unavailable", run.reason
                self._finish(rd, rec)
                break
            if not run.ran:
                rec["outcome"], rec["headline"] = "LEAN_TIMEOUT", run.reason
                failed_texts = [t for t in (lem_text, plan_text) if t.strip()]
                last_proof = proof_text
                last_errors = run.reason + ": make the proof cheaper (smaller steps, simpler tactics)."
                self._finish(rd, rec)
                continue
            errs = errors(run.output)
            ev = evaluate(parts, asm.chunk_lines, errs, (asm.proof_first_line, asm.proof_last_line), has_proof, ns)
            items = ev["items"]
            failed_texts = ev["failed_texts"]
            last_proof = proof_text
            rec["accepted_new"] = ev["newly_accepted"]
            rec["open"] = [i.name or "(unnamed)" for i in items if i.status == OPEN]
            rec["failed"] = [c.name for p in parts for c in [p.chunk] if c.text in ev["failed_texts"]]
            rec["error_count"] = len(errs)
            regions: List[Tuple[str, int, int]] = [(f"{p.kind} lemma {p.chunk.name or '?'}", a, b)
                                                   for p, (_, a, b) in zip(parts, asm.chunk_lines)]
            if has_proof:
                regions.append(("PROOF block", asm.proof_first_line, asm.proof_last_line))
            last_errors = format_errors(run.output, regions, include_sorry=False)
            hints = name_hints(errs, items, ns)
            if hints:
                last_errors = (last_errors + "\n\nName hints:\n" + "\n".join("- " + h for h in hints)).strip()
            if dropped:
                last_errors = (f"(names already accepted, ignored: {', '.join(c.name or '?' for c in dropped)})\n"
                               + last_errors).strip()
            # the deferral guard: a placeholder that no reply attempts while other lemmas are accepted
            attempted = {c.name for c in new_lemmas}
            introduced = {c.name for c in new_plans}
            placeholders = [i.name for i in items if i.status == OPEN and i.name and has_sorry(i.text)]
            deferred = {n: deferred.get(n, 0) for n in placeholders}
            for n in placeholders:
                if n in attempted:
                    deferred[n] = 0
                elif ev["newly_accepted"] and n not in introduced:
                    deferred[n] += 1
            stalled = next((n for n in placeholders if guards.deferral_rounds and deferred[n] >= guards.deferral_rounds), None)
            if stalled:
                rec["deferred"] = {n: c for n, c in deferred.items() if c}
            clean = not errs and has_proof and not (sorry_warnings(run.output) or "sorryAx" in run.output)
            ax = axioms_of(run.output, self.theorem)
            if clean and not any(i.status == OPEN for i in items) and ax is not None and set(ax) <= ALLOWED_AXIOMS \
                    and run.returncode == 0:
                res = self.accept_fn(self.statement, asm.text, rd / "acceptance")
                rec["acceptance"] = res.to_dict()
                if res.accepted:
                    rec["outcome"], rec["headline"] = "PROVED", "accepted by the system's acceptance stage"
                    out.proved, out.stop, out.reason = True, "proved", ""
                    out.proof_text = source
                    out.acceptance = res
                    self._finish(rd, rec)
                    break
                if res.unavailable:
                    rec["outcome"], rec["headline"] = "ACCEPTANCE_NOT_DECIDED", res.reason
                    out.stop, out.reason, out.acceptance = "verifier_unavailable", res.reason, res
                    self._finish(rd, rec)
                    break
                rec["outcome"], rec["headline"] = "ACCEPTANCE_REJECTED", res.reason
                last_errors = ("Lean accepted the file but the system's acceptance stage rejected it: " + res.reason)[:3000]
                self._finish(rd, rec)
                continue
            if errs:
                rec["outcome"] = "ERRORS"
                first = errs[0].text.splitlines()[0] if errs[0].text else "error"
                rec["headline"] = " ".join(f"{len(errs)} Lean error(s); first: {first}".split())[:200]
            else:
                rec["outcome"] = "OPEN_LEMMAS" if any(i.status == OPEN for i in items) else "LEMMAS_ONLY"
                rec["headline"] = ("open lemmas remain: " + ", ".join(rec["open"])) if rec["open"] else "the main proof was empty"
                if not last_errors:
                    last_errors = ("Everything compiled." + (" Open lemmas remain: " + ", ".join(rec["open"]) + "; prove them and give the "
                                   "main proof." if rec["open"] else " Your proof block was empty, so the main theorem still has "
                                   "`sorry`: provide the main proof, using the accepted lemmas."))
            self._finish(rd, rec)
            if stalled:
                out.stop, out.stalled_item = "deferred_core_lemma", stalled
                out.reason = (f"the open lemma `{stalled}` was not attempted in {deferred[stalled]} rounds in which other lemmas "
                              "were accepted")
                out.hint = ("read the recorded rounds: the lemma is the core of the proof and the model keeps working around it; "
                            "run the same command with --deferral-rounds raised to continue, or confirm a different statement")
                break
        if claimed_false and not out.proved and out.stop == "rounds_exhausted":
            self._stop_claimed_false(out, false_streak)
        out.accepted_lemmas = [i.name or "(unnamed)" for i in items if i.status == ACCEPTED]
        out.open_lemmas = [i.name or "(unnamed)" for i in items if i.status == OPEN]
        out.seconds = round(self.clock() - started, 3)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "accepted-lemmas.lean").write_text(
            "\n\n".join(i.text for i in items if i.status == ACCEPTED) + ("\n" if items else ""), encoding="utf-8")
        (self.dir / "open-lemmas.lean").write_text(
            "\n\n".join(i.text for i in items if i.status == OPEN) + ("\n" if any(i.status == OPEN for i in items) else ""),
            encoding="utf-8")
        (self.dir / "loop.json").write_text(json.dumps(
            {"proved": out.proved, "stop": out.stop, "reason": out.reason, "rounds_used": len(out.rounds),
             "accepted_lemmas": out.accepted_lemmas, "open_lemmas": out.open_lemmas, "seconds": out.seconds,
             "stalled_item": out.stalled_item, "false_claims": out.false_claims, "seed": out.seed,
             "guards": guards.record(), "rounds": out.rounds},
            indent=1, sort_keys=True), encoding="utf-8")
        return out

    def _finish(self, rd: Path, rec: Dict[str, Any]) -> None:
        (rd / "round.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=str), encoding="utf-8")


def _sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_json(path: Path) -> Optional[dict]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None
