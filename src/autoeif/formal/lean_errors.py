"""What Lean said when it rejected a generated certificate.

Lean writes its diagnostics to standard output, and a failed compile leaves the
runner's ``stderr`` empty. A report that shows only "Lean reported errors; the
generated proof does not check" cannot tell its reader why: a resource limit on
a large identity, a name the file could not resolve, two objects of different
types, or a goal the proof left open each call for a different next step.

This module reads that output: it redacts file-system paths, keeps the first
lines, and recognises the four classes of error that account for the failures
seen in practice, with one line of advice for each. It is wording and
bookkeeping only: it reads text the run already produced and decides no verdict.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

#: Lines of the Lean output a report shows.
SHOWN_LINES = 12
#: Characters of the Lean output the machine-readable summary and the bundle keep.
MAX_CHARS = 64_000

_PATH = re.compile(r"(?:/[\w.+@=,~-]+)+/([\w.+@=,~-]+)")
_MESSAGE = re.compile(r"^(?P<where>\S[^\n]*?):(?P<line>\d+):(?P<col>\d+): "
                      r"(?P<severity>error|warning|info)\b[:,]?", re.M)

#: class code -> (pattern on the first line of an error message, advice)
CLASSES: Dict[str, "tuple[re.Pattern[str], str]"] = {
    "HEARTBEAT_LIMIT": (
        re.compile(r"maximum number of heartbeats|\(deterministic\) timeout|"
                   r"maximum recursion depth", re.I),
        "Lean stopped on a resource limit while elaborating a step of the generated proof; "
        "this says the identity is large for the proof route, not that the candidate is "
        "wrong (docs/getting-started.md, \"When Lean exits 20 or 21 on a correct EIF\")."),
    "UNKNOWN_IDENTIFIER": (
        re.compile(r"unknown (identifier|constant)", re.I),
        "A name in the generated file did not resolve: compare it with the names in the "
        "specification and with the library the certificate is stated against, and "
        "rename a coordinate or nuisance that coincides with a name the file uses."),
    "TYPE_MISMATCH": (
        re.compile(r"type mismatch|function expected", re.I),
        "A term has a different type from the one expected: check whether two objects of "
        "the generated file share a name (a coordinate and a binder, for example) and "
        "rename the coordinate."),
    "UNSOLVED_GOALS": (
        re.compile(r"unsolved goals", re.I),
        "A proof step left goals open: the generated proof did not close an identity of the "
        "candidate. This happens for a candidate shape the route does not handle and for a "
        "candidate that is not the efficient influence function."),
}


def redact_paths(text: str) -> str:
    """``text`` with every absolute path replaced by its last component."""
    return _PATH.sub(lambda m: m.group(1), text)


def _messages(output: str) -> List[Dict[str, Any]]:
    """The error messages of ``output``: ``{"first": line, "text": block}``."""
    found = list(_MESSAGE.finditer(output))
    out = []
    for i, m in enumerate(found):
        if m.group("severity") != "error":
            continue
        end = found[i + 1].start() if i + 1 < len(found) else len(output)
        block = output[m.start():end].rstrip()
        out.append({"first": block.splitlines()[0], "text": block})
    return out


def classify(message_line: str) -> str:
    """The class code of one error message's first line, or ``UNRECOGNISED``."""
    for code, (pattern, _advice) in CLASSES.items():
        if pattern.search(message_line):
            return code
    return "UNRECOGNISED"


def error_summary(output: str) -> Optional[Dict[str, Any]]:
    """The summary of the Lean output of a failed check, or ``None`` when it holds
    no error message.

    ``first_lines`` are the first :data:`SHOWN_LINES` lines starting at the first
    error, paths redacted; ``classes`` lists each recognised class once, in order of
    first appearance, with the number of messages and one line of advice.
    """
    if not output or not output.strip():
        return None
    text = redact_paths(output[:MAX_CHARS])
    messages = _messages(text)
    if not messages:
        return None
    start = text.index(messages[0]["text"].splitlines()[0])
    lines = [ln for ln in text[start:].splitlines() if ln.strip()]
    counts: Dict[str, int] = {}
    for message in messages:
        counts[classify(message["first"])] = counts.get(classify(message["first"]), 0) + 1
    return {
        "error_count": len(messages),
        "first_error_class": classify(messages[0]["first"]),
        "first_lines": lines[:SHOWN_LINES],
        "lines_omitted": max(0, len(lines) - SHOWN_LINES),
        "classes": [{"class": code, "count": n, "advice": CLASSES[code][1]}
                    for code, n in counts.items() if code in CLASSES],
        "unrecognised_count": counts.get("UNRECOGNISED", 0),
    }


def error_tail(output: str, limit: int = 2000) -> str:
    """The last ``limit`` characters of the redacted Lean output."""
    return redact_paths(output)[-limit:] if output else ""


def markdown_lines(summary: Optional[Dict[str, Any]]) -> List[str]:
    """The report section for ``summary`` (empty when there is none)."""
    if not summary:
        return []
    L = ["## Lean errors (first lines)", ""]
    n = summary["error_count"]
    L.append(f"Lean reported {n} error{'s' if n != 1 else ''}; the first lines of its output "
             "follow, with file paths removed (a bundle holds the whole output as "
             "`lean_output.txt`).")
    L.append("")
    L.append("```")
    L.extend(summary["first_lines"])
    if summary.get("lines_omitted"):
        L.append(f"... ({summary['lines_omitted']} more lines)")
    L.append("```")
    L.append("")
    if summary["classes"]:
        L.append("What the messages are, and what to try:")
        L.append("")
        for item in summary["classes"]:
            L.append(f"- `{item['class']}` ({item['count']}): {item['advice']}")
        L.append("")
    if summary.get("unrecognised_count"):
        L.append(f"{summary['unrecognised_count']} message(s) are of no class this report "
                 "recognises; read them in the output above.")
        L.append("")
    return L
