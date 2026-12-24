"""What the user can do next with optional LLM assistance, derived from the structured facts of a run.

The report of a run whose situation is in the table below ends with a section "Options with LLM assistance (off by default)",
and ``report.json`` carries the same content under ``next_steps``. Nothing here contacts a model: the section only tells the user which
opt-in commands exist for THIS situation and what each can and cannot do.

Which options apply is decided by one table (:data:`OPTIONS`) over the :class:`Facts` of the run (verdict, refusal module and reason
code, whether a candidate and the retained derivative exist, whether a proof route exists, the model kind, the flags the run was made
with). No message text is read. ``docs/llm-assistance.md`` ("What you can do next") lists the same table.

The section is defined for a certified result (offering ``--simplify``) and for the verdicts ``NUMERICALLY_VERIFIED_ONLY``,
``FORMAL_VERIFICATION_UNSUPPORTED``, ``FORMAL_PROOF_FAILED``, ``DERIVATION_FAILED`` and ``REQUIRED_CHECKS_INCOMPLETE`` (a withheld
candidate included). For every other verdict, and for a certified result with nothing to offer, there is no section and
``next_steps.options`` is empty. Verdicts, exit codes and every other report field are unaffected.
"""
from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

__all__ = ["Facts", "Option", "OPTIONS", "SITUATIONS", "facts_of", "applicable", "next_steps", "markdown_lines",
           "set_context", "PLACEHOLDER_SPEC", "PLACEHOLDER_PROVIDER", "PLACEHOLDER_TEXT", "PLACEHOLDER_MODEL"]

#: Where a command names the specification when the run did not read it from a file (``--spec-json``, ``--ask``).
PLACEHOLDER_SPEC = "SPEC.json"
#: The provider file every option needs (see ``docs/llm-assistance.md#providers``).
PLACEHOLDER_PROVIDER = "provider.json"
#: The translation option's file holding the English description, and its model name.
PLACEHOLDER_TEXT = "ask.txt"
PLACEHOLDER_MODEL = "MODEL"

# The situations of the table: what the structured facts of a run say it is.
CERTIFIED = "certified"
NUMERICAL_ONLY = "numerical_only"
UNSUPPORTED = "unsupported"
PROOF_FAILED = "proof_failed"
DERIVATION_FAILED = "derivation_failed"
REQUIRED_CHECKS_INCOMPLETE = "required_checks_incomplete"

#: situation -> the exit code ``derive-report`` gives it (the table of the documentation).
SITUATIONS: Dict[str, Tuple[str, str]] = {
    CERTIFIED: ("0 (23 with --require-end-to-end when the end-to-end scope is not delivered)",
                "the Lean kernel certified the candidate"),
    NUMERICAL_ONLY: ("10", "the candidate passed the numerical checks and has no Lean certificate"),
    UNSUPPORTED: ("11", "no Lean certificate covers the candidate, and the numerical checks did not corroborate it"),
    PROOF_FAILED: ("20", "a proof route applied and Lean refused the generated certificate"),
    DERIVATION_FAILED: ("22", "the system could not derive a candidate"),
    REQUIRED_CHECKS_INCOMPLETE: ("24", "a required check did not complete; no candidate is released"),
}

#: Refusal reason codes that mean "no Lean was run on purpose or by absence": no model can change them.
_NO_LEAN_CODES = ("FORMAL_CHECKING_DISABLED", "LEAN_UNAVAILABLE")

_VERDICT_SITUATION = {
    "NUMERICALLY_VERIFIED_ONLY": NUMERICAL_ONLY,
    "FORMAL_VERIFICATION_UNSUPPORTED": UNSUPPORTED,
    "FORMAL_PROOF_FAILED": PROOF_FAILED,
    "DERIVATION_FAILED": DERIVATION_FAILED,
    "REQUIRED_CHECKS_INCOMPLETE": REQUIRED_CHECKS_INCOMPLETE,
}


@dataclass(frozen=True)
class Facts:
    """The structured facts of one run that decide which options apply (no message text)."""

    verdict: str
    situation: Optional[str]          # one of SITUATIONS, or None (no section for this verdict)
    certified: bool
    withheld: bool                    # the output gate withheld the candidate
    candidate_present: bool           # a candidate the report releases
    derivative_retained: bool         # the retained derivative DΨ exists (candidate proposals are made against it)
    route: bool                       # a Lean proof route was selected for the problem
    refusal_module: str
    refusal_code: str
    model_kind: str
    rewrite_eligible: bool            # the conditions of `rewrite.eligibility` (docs/llm-assistance.md, slot 2)
    lean_assist_eligible: bool        # the conditions of `lean-assist` (system result and model kind)
    from_text: bool                   # the typed problem was read from English
    assist_used: bool                 # the run was made with --assist
    simplify_used: bool               # the run was made with --simplify
    spec_path: str                    # the specification file, or ""

    @property
    def spec(self) -> str:
        return shlex.quote(self.spec_path) if self.spec_path else PLACEHOLDER_SPEC


@dataclass(frozen=True)
class Option:
    """One opt-in LLM option: when it applies, why, the command, and what the model can and cannot do."""

    id: str
    title: str
    slot: str                                              # the proposal slot(s) of docs/llm-assistance.md
    applies: Callable[[Facts], bool]
    reason: Callable[[Facts], str]
    command: Callable[[Facts], str]
    can: str
    cannot: str


#: The names of the proposal slots of ``docs/llm-assistance.md`` ("Proposal slots"), by number.
SLOT_NAMES: Dict[str, str] = {
    "1": "Translate", "2": "Rewrite", "3": "Candidate", "4": "Simplify", "5": "Proof",
    "6": "Target-derivative proof", "7": "Statement and proof",
}


def slot_label(slot: str) -> str:
    """``"4"`` as 'docs/llm-assistance.md, slot 4: Simplify'; ``"3, 5"`` names both slots."""
    numbers = [n.strip() for n in slot.split(",") if n.strip()]
    names = [SLOT_NAMES.get(n, n) for n in numbers]
    if len(numbers) == 1:
        return f"docs/llm-assistance.md, slot {numbers[0]}: {names[0]}"
    return (f"docs/llm-assistance.md, slots {', '.join(numbers[:-1])} and {numbers[-1]}: "
            f"{', '.join(names[:-1])} and {names[-1]}")


def set_context(result: Any, *, spec_path: str = "", from_text: bool = False, assist: bool = False,
                simplify: bool = False) -> None:
    """Record, on ``result``, how the run was made (not part of any serialised result): the specification file, whether the
    problem was read from English, and the assistance flags. The report reads it back; without it the defaults apply."""
    result.report_context = {"spec_path": spec_path, "from_text": bool(from_text), "assist": bool(assist),
                             "simplify": bool(simplify)}


def facts_of(result: Any) -> Facts:
    """The facts of a ``PipelineResult`` (and the context recorded by :func:`set_context`)."""
    from . import refusal as refusals
    from .execution import _certified
    from .rewrite import eligibility
    from .withheld_view import is_withheld

    ctx = getattr(result, "report_context", None) or {}
    verdict = str(getattr(result, "verdict", ""))
    certified = bool(_certified(result))
    withheld = bool(is_withheld(result))
    record = refusals.from_result(result) or {}
    spec = getattr(result, "spec", None)
    model_kind = str(getattr(getattr(spec, "model", None), "kind", "") or "")
    situation: Optional[str]
    if certified:
        situation = CERTIFIED
    elif verdict == "REQUIRED_CHECKS_INCOMPLETE" or (withheld and verdict in _VERDICT_SITUATION):
        situation = REQUIRED_CHECKS_INCOMPLETE
    else:
        situation = _VERDICT_SITUATION.get(verdict)
    candidate = getattr(result, "candidate_sympy", None) is not None and not withheld
    retained = bool(getattr(result, "derivative_sha", "")) and getattr(result, "derivative_node", None) is not None and not withheld
    rewrite_ok = False
    lean_assist_ok = False
    if situation not in (None, CERTIFIED):
        rewrite_ok = bool(eligibility(result)[0]) and not withheld
        from .lean_assist.run import model_refusal, system_refusal

        lean_assist_ok = (spec is not None and model_refusal(spec) is None and system_refusal(result) is None
                          and record.get("reason_code") not in _NO_LEAN_CODES)
    return Facts(verdict=verdict, situation=situation, certified=certified, withheld=withheld, candidate_present=candidate,
                 derivative_retained=retained, route=bool(getattr(result, "route", "")), refusal_module=str(record.get("module", "")),
                 refusal_code=str(record.get("reason_code", "")), model_kind=model_kind, rewrite_eligible=rewrite_ok,
                 lean_assist_eligible=lean_assist_ok, from_text=bool(ctx.get("from_text")), assist_used=bool(ctx.get("assist")),
                 simplify_used=bool(ctx.get("simplify")), spec_path=str(ctx.get("spec_path") or ""))


# ---------------------------------------------------------------------------
# The table: one row per option, in the order the report lists them.
# ---------------------------------------------------------------------------
def _refusal(f: Facts) -> str:
    return f"{f.refusal_module} {f.refusal_code}".strip()


#: What a ``DERIVATION_FAILED`` refusal says stopped the run, by reason code (an exact code, or a prefix ending in ``_``): the
#: clause of the rewrite option's reason. The code decides; no message text is read.
_DERIVATION_STOPPED: Tuple[Tuple[str, str], ...] = (
    ("FULL_DATA_FUNCTIONAL_NOT_CONSTRUCTED",
     "the system could not construct the target as a functional of the declared full-data model"),
    ("CANDIDATE_OUTSIDE_IR",
     "the candidate the system derived lies outside the expression grammar its checks read"),
    ("DERIVATIVE_OUTSIDE_IR",
     "the derivative the system compiled lies outside the expression grammar its checks read"),
    ("DERIVATION_EXCEPTION_",
     "the system could not differentiate the problem as written"),
)
_DERIVATION_STOPPED_DEFAULT = "the system could not derive a candidate for the problem as written"


def _derivation_stopped(code: str) -> str:
    """The clause for refusal reason ``code`` of a failed derivation."""
    for key, text in _DERIVATION_STOPPED:
        if code == key or (key.endswith("_") and code.startswith(key)):
            return text
    return _DERIVATION_STOPPED_DEFAULT


def _rewrite_reason(f: Facts) -> str:
    if f.situation == DERIVATION_FAILED:
        return (f"{_derivation_stopped(f.refusal_code)} (refusal {_refusal(f)}); a model can propose another typed problem "
                "that the system can handle")
    return (f"the system has no proof route for the problem as written (refusal {_refusal(f)}); a model can propose another "
            "typed problem that has one")


def _proposal_reason(f: Facts) -> str:
    if f.situation == PROOF_FAILED:
        return ("Lean refused the generated certificate, and the retained derivative exists: a model can propose another candidate "
                "or a proof body for the generated theorem")
    return (f"a proof route exists but did not certify this candidate (refusal {_refusal(f)}), and the retained derivative exists: "
            "a model can propose another candidate, for example in an arrangement the route can render")


def _lean_assist_reason(f: Facts) -> str:
    return (f"the system has a candidate that the numerical layers did not refute and no Lean proof route for it (refusal {_refusal(f)}), "
            "and the model is nonparametric: a model can write the Lean statement 'this candidate is the efficient influence "
            "function' and its proof")


def _simplify_reason(f: Facts) -> str:
    return "the result is certified; a model can propose a shorter equal form of the candidate"


def _translation_reason(f: Facts) -> str:
    return ("the typed problem above was read from English text; an uncertified result can come from how the text was read, not only "
            "from the mathematics, and a model can propose another reading")


OPTIONS: Tuple[Option, ...] = (
    Option(
        "rewrite", "Rewrite the problem", "2",
        applies=lambda f: f.situation in (UNSUPPORTED, NUMERICAL_ONLY, DERIVATION_FAILED) and f.rewrite_eligible,
        reason=_rewrite_reason,
        command=lambda f: (f"autoeif execute --spec {f.spec} --rewrite --mode deterministic-first "
                           f"--provider-config {PLACEHOLDER_PROVIDER} --out-dir out-rewrite"),
        can="propose another typed problem S' from your problem, the refusal's module and reason code and the input grammar; "
            "the system then runs unchanged on S' once you confirm it with --confirmed-spec",
        cannot="decide that S' means the same as your problem (only you confirm that), or make the result a certificate for your "
               "problem: a certified S' exits 12, never 0, and an uncertified S' is not adopted"),
    Option(
        "candidate_or_proof_proposals", "Candidate or proof-body proposals", "3, 5",
        applies=lambda f: (f.situation in (PROOF_FAILED, UNSUPPORTED, NUMERICAL_ONLY) and f.derivative_retained and f.route
                           and not f.assist_used and f.refusal_code not in _NO_LEAN_CODES),
        reason=_proposal_reason,
        command=lambda f: (f"autoeif derive-report --spec {f.spec} --assist --assist-provider-config {PLACEHOLDER_PROVIDER} "
                           "--max-proposals 2 --out-dir out-assist"),
        can="propose another candidate (a closed JSON IR, checked by every ordinary check) or a Lean proof body for the generated "
            "theorem, at most --max-proposals of them",
        cannot="change the theorem, the target, the derivative DPsi or the checks, or decide acceptance: a proposal is kept only "
               "if the Lean kernel certifies it; otherwise this result and its exit code stand unchanged"),
    Option(
        "lean_assist", "A model writes the Lean statement and proof", "7",
        applies=lambda f: f.situation in (UNSUPPORTED, NUMERICAL_ONLY) and f.candidate_present and f.lean_assist_eligible,
        reason=_lean_assist_reason,
        command=lambda f: (f"autoeif lean-assist --spec {f.spec} --provider-config {PLACEHOLDER_PROVIDER} "
                           "--out-dir out-lean-assist"),
        can="write the Lean statement (shown to you; you confirm it by its SHA-256 before any proof is attempted) and then a proof "
            "that the Lean kernel checks, for a nonparametric model only; it compiles Lean, so it needs a machine with enough memory and the pinned Lean environment",
        cannot="make its result a deterministic certificate: the statement is written by the model and its fidelity rests on your "
               "confirmation, so the result is reported as an LLM-assisted result; the system's verdict "
               "above stands unchanged and a lean-assist result never replaces it"),
    Option(
        "simplify", "A shorter form of the candidate", "4",
        applies=lambda f: (f.situation == CERTIFIED and f.candidate_present and f.derivative_retained
                           and not f.simplify_used),
        reason=_simplify_reason,
        command=lambda f: (f"autoeif derive-report --spec {f.spec} --assist --assist-provider-config {PLACEHOLDER_PROVIDER} "
                           "--simplify --out-dir out-simplify"),
        can="propose a shorter candidate for the same problem; it is another candidate, checked by every ordinary check and by Lean",
        cannot="change this result, its certificate or its exit code: a shorter form is shown second, and only if Lean certifies it"),
    Option(
        "translation", "Another reading of the English text", "1",
        applies=lambda f: f.from_text and f.situation not in (None, CERTIFIED),
        reason=_translation_reason,
        command=lambda f: (f"autoeif translate --text-file {PLACEHOLDER_TEXT} --provider anthropic "
                           f"--model {PLACEHOLDER_MODEL} --out spec.json"),
        can="propose another typed problem for the same text; it is shown to you, and nothing runs until you confirm it",
        cannot="decide what you meant or confirm the problem for you: a wrong reading is a valid specification of another question"),
)

#: What a ``lean-assist`` result is, whoever confirmed its statement.
_LEAN_ASSIST_NOTE = ("A lean-assist result is an LLM-assisted result: its statement is model-written and confirmed by you "
                     "(with `--confirm-statement`) or, with `--yes`, by nobody.")


def model_uses(result: Any, f: Facts) -> List[str]:
    """How this run involved a language model, read from the run's record and flags; empty for a deterministic run."""
    uses: List[str] = []
    if f.from_text:
        uses.append("the typed problem was translated from English by a model (`--ask`)")
    if f.assist_used:
        uses.append("the run was made with `--assist`" + (" and `--simplify`" if f.simplify_used else "")
                    + ", so the configured proposer could be asked for proposals (the provenance sections say what was used)")
    request = getattr(result, "target_derivative_request", None)
    if isinstance(request, dict) and isinstance(request.get("assist"), dict):
        uses.append("the target-derivative proof was requested through the automated proof loop, which calls a model")
    return uses


def model_use_sentence(result: Any, f: Optional[Facts] = None) -> str:
    """The sentence of the report that says whether a language model took part, derived from the record."""
    uses = model_uses(result, f if f is not None else facts_of(result))
    if not uses:
        return ("Nothing in this report used a language model, and none was contacted: the result above is the "
                "deterministic one.")
    return "This run involved a language model: " + "; ".join(uses) + "."


def _none_reason(f: Facts) -> str:
    """Why no option applies, from the facts (not from messages)."""
    if f.refusal_code in _NO_LEAN_CODES:
        return ("Lean was not run on this input (disabled or unavailable), so no proposal can be certified; run it where Lean is "
                "available, without --no-formal")
    if f.situation == REQUIRED_CHECKS_INCOMPLETE:
        return ("a model is never asked when no candidate was released; complete the required check first "
                "(see the reason codes above)")
    if f.situation == DERIVATION_FAILED:
        return "this problem is not eligible for a rewrite (see refusal " + _refusal(f) + ") and no derivative was retained for a proposal"
    return "the conditions of every option are not met by this result"


def applicable(facts: Facts) -> List[Option]:
    """The options of :data:`OPTIONS` that apply to ``facts`` (empty for a verdict outside the table)."""
    if facts.situation is None:
        return []
    return [o for o in OPTIONS if o.applies(facts)]


def next_steps(result: Any) -> Dict[str, Any]:
    """The ``next_steps`` record of ``report.json``: additive, deterministic, no model contacted."""
    f = facts_of(result)
    opts = applicable(f)
    block: Dict[str, Any] = {
        "llm_assistance": "off by default; every command below is run by you with your own provider file",
        "situation": f.situation,
        "facts": {"verdict": f.verdict, "refusal_module": f.refusal_module, "refusal_code": f.refusal_code, "model_kind": f.model_kind,
                  "candidate_present": f.candidate_present, "derivative_retained": f.derivative_retained, "route": f.route,
                  "withheld": f.withheld},
        "options": [{"id": o.id, "slot": o.slot, "title": o.title, "reason": o.reason(f), "command": o.command(f),
                     "model_can": o.can, "model_cannot": o.cannot} for o in opts],
        "acceptance": "A model never decides acceptance; Lean does. " + _LEAN_ASSIST_NOTE,
    }
    if f.situation not in (None, CERTIFIED) and not opts:
        block["none_apply_reason"] = _none_reason(f)
    return block


def markdown_lines(result: Any) -> List[str]:
    """The report section, or ``[]`` when the situation has no section (a certified result with nothing to offer included)."""
    f = facts_of(result)
    if f.situation is None:
        return []
    opts = applicable(f)
    if f.situation == CERTIFIED and not opts:
        return []
    out = ["## Options with LLM assistance (off by default)", ""]
    out.append(model_use_sentence(result, f) + " "
               "Each option below is opt-in, applies to this result, and is run by you with a provider file "
               f"(`{PLACEHOLDER_PROVIDER}`; see `docs/llm-assistance.md`). A model never decides acceptance; Lean does. "
               + _LEAN_ASSIST_NOTE.replace("A lean-assist", "A `lean-assist`", 1))
    out.append("")
    if not opts:
        out.append(f"No LLM-assisted option applies to this result: {_none_reason(f)}.")
        out.append("")
        return out
    for k, o in enumerate(opts, 1):
        out.append(f"{k}. **{o.title}** ({slot_label(o.slot)}): {o.reason(f)}.")
        out.append(f"   - Command: `{o.command(f)}`")
        out.append(f"   - A model can: {o.can}.")
        out.append(f"   - A model cannot: {o.cannot}.")
    out.append("")
    if f.spec_path == "" and any(PLACEHOLDER_SPEC in o.command(f) for o in opts):
        out.append(f"`{PLACEHOLDER_SPEC}` stands for the file holding your typed specification.")
        out.append("")
    if any(o.id == "translation" for o in opts):
        out.append(f"`{PLACEHOLDER_TEXT}` stands for a file holding your English description, and `{PLACEHOLDER_MODEL}` "
                   "for the model name of the provider you choose.")
        out.append("")
    return out
