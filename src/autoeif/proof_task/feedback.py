"""The bounded summary of a failed check that goes back to the model.

A round of the automated proof loop (:mod:`autoeif.proof_task.loop`) ends in a
:class:`~autoeif.proof_task.task.CheckResult` that is not an acceptance. This
module turns it into the text the next prompt carries: the first few Lean errors
with their line numbers RELATIVE TO THE PROOF REGION (line 1 is the first line of
the region the model wrote), the offending source line of each, and, for the
first error, Lean's own message in full (it holds the goal state: Lean prints the
hypotheses and the ``⊢`` goal in an ``unsolved goals`` / ``linarith failed`` /
type-mismatch message), all squeezed into a token budget.

Nothing here decides anything: it reads the compiler's output after the check
has already ruled, and it never reads the proposer's text for any purpose other
than quoting the line an error points at.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, List, Optional

#: Errors shown to the model (the first ones; later errors are often consequences).
MAX_ERRORS = 5
#: Token budget of the whole summary, estimated as UTF-8 bytes / 3 (Lean source is
#: unicode-heavy, so this over-counts compared with bytes / 4).
TOKEN_BUDGET = 3000
#: Share of the budget the first error (with its goal state) may take.
FIRST_ERROR_SHARE = 0.5
_BYTES_PER_TOKEN = 3

_HEADER = re.compile(
    r"^(?P<file>[^\n]*?\.lean):(?P<line>\d+):(?P<col>\d+): (?P<sev>error|warning|info)"
    r"(?: \([^)\n]*\))?:?[ \t]?(?P<rest>.*)$")


def estimate_tokens(text: str) -> int:
    """Pessimistic token estimate used for the budgets (UTF-8 bytes / 3)."""
    return (len(text.encode("utf-8")) + _BYTES_PER_TOKEN - 1) // _BYTES_PER_TOKEN


@dataclass(frozen=True)
class LeanMessage:
    severity: str          # error | warning | info
    line: int              # 1-based line of the WHOLE file
    col: int
    text: str              # the message body (first line after "error:" and the lines that follow)


def lean_messages(*streams: str) -> List[LeanMessage]:
    """The positioned messages of a Lean run, in order of appearance.

    Lines that are not a ``file:line:col: severity:`` header continue the previous
    message (goal states and multi-line errors)."""
    out: List[LeanMessage] = []
    cur: Optional[dict] = None

    def flush() -> None:
        nonlocal cur
        if cur is not None:
            out.append(LeanMessage(cur["sev"], cur["line"], cur["col"], "\n".join(cur["body"]).rstrip()))
            cur = None
    for stream in streams:
        for raw in (stream or "").splitlines():
            m = _HEADER.match(raw)
            if m:
                flush()
                cur = {"sev": m["sev"], "line": int(m["line"]), "col": int(m["col"]),
                       "body": [m["rest"]] if m["rest"] else []}
            elif cur is not None:
                cur["body"].append(raw)
        flush()
    return out


def squeeze(text: str, limit_bytes: int) -> str:
    """``text`` within ``limit_bytes``, keeping its head and, longer, its TAIL.

    A Lean goal state lists the hypotheses first and the ``⊢`` target last, so the
    middle is what goes."""
    data = text.encode("utf-8")
    if len(data) <= limit_bytes:
        return text
    marker = "\n[... part of the message omitted ...]\n"
    keep = max(limit_bytes - len(marker.encode("utf-8")), 0)
    head = data[: int(keep * 0.35)].decode("utf-8", errors="ignore")
    tail = data[len(data) - int(keep * 0.65):].decode("utf-8", errors="ignore") if keep else ""
    head = head.rsplit("\n", 1)[0] if "\n" in head else head
    tail = tail.split("\n", 1)[1] if "\n" in tail else tail
    return head + marker + tail


def _clip_line(text: str, width: int = 160) -> str:
    text = text.rstrip()
    return text if len(text) <= width else text[: width - 3] + "..."


def summarize_messages(messages: List[LeanMessage], *, prefix_lines: int, region_lines: List[str],
                       max_errors: int = MAX_ERRORS, token_budget: int = TOKEN_BUDGET) -> str:
    """The error part of a feedback text (see the module docstring)."""
    errors = [m for m in messages if m.severity == "error"]
    shown = errors[:max_errors]
    budget = token_budget * _BYTES_PER_TOKEN          # bytes
    first_cap = int(budget * FIRST_ERROR_SHARE)
    other_cap = max((budget - first_cap) // max(len(shown) - 1, 1) - 200, 300)
    lines: List[str] = []
    n_region = len(region_lines)
    for i, m in enumerate(shown, 1):
        rel = m.line - prefix_lines
        if 1 <= rel <= n_region:
            where = f"proof-region line {rel}, column {m.col}"
            src = f"\n    source line: {_clip_line(region_lines[rel - 1])}"
        elif rel < 1:
            where = f"the frozen text BEFORE your region (file line {m.line}), column {m.col}"
            src = ""
        else:
            where = (f"the frozen text AFTER your region (file line {m.line}, {rel - n_region} line(s) "
                     f"past the end of your region), column {m.col}")
            src = ""
        body = squeeze(m.text, first_cap if i == 1 else other_cap)
        body = "\n".join("    " + ln if ln else "" for ln in body.splitlines())
        head = f"[{i}] error at {where}:"
        lines.append(head + src + "\n" + body)
    extra = len(errors) - len(shown)
    tail = f"\n({extra} more error(s) not shown; later errors are often consequences of the first.)" if extra > 0 else ""
    return "\n\n".join(lines) + tail


def check_feedback(check: Any, *, prefix_lines: int, region_text: str, round_index: int,
                   max_errors: int = MAX_ERRORS, token_budget: int = TOKEN_BUDGET) -> str:
    """The model-facing summary of a check that did not accept the proof.

    ``check`` is a :class:`~autoeif.proof_task.task.CheckResult`; ``region_text``
    is the region that was checked (its lines are quoted next to the errors)."""
    reason = " ".join(str(getattr(check, "reason", "") or "").split())
    head = f"Round {round_index}: NOT ACCEPTED. {reason[:600]}"
    res = getattr(check, "lean", None)
    if res is None:
        # Stopped before any compile (lexical refusal, region scan, text gate): the reason is all there is.
        return head
    messages = lean_messages(getattr(res, "stdout", ""), getattr(res, "stderr", ""))
    region_lines = region_text.split("\n")
    if region_lines and region_lines[-1] == "":
        region_lines = region_lines[:-1]
    errors = [m for m in messages if m.severity == "error"]
    if errors:
        n = len(errors)
        body = summarize_messages(messages, prefix_lines=prefix_lines, region_lines=region_lines,
                                  max_errors=max_errors, token_budget=token_budget)
        return (f"{head}\nLean reported {n} error(s). Line numbers are relative to your proof region "
                f"(line 1 = the first line of the region you returned).\n\n{body}")
    warnings = [m for m in messages if m.severity == "warning" and "sorry" in m.text]
    if warnings:
        w = warnings[0]
        rel = w.line - prefix_lines
        place = f"proof-region line {rel}" if 1 <= rel <= len(region_lines) else f"file line {w.line}"
        return f"{head}\nLean printed no error but reported at {place}: {_clip_line(w.text, 300)}"
    tail = " ".join(((getattr(res, "stderr", "") or getattr(res, "stdout", "") or "")[-800:]).split())
    return f"{head}\nNo positioned Lean error was found in the output." + (f" Last output: {tail}" if tail else "")
