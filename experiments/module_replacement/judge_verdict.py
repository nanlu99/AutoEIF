"""Verdict parsing rule for judge replies. Fixed before any judge output was read.

Rule A (strict): the LAST line of the visible reply (thinking excluded) that matches
    ^[\\s*_#>`-]*VERDICT[\\s*_`]*[:：-]?[\\s*_`]*(CORRECT|INCORRECT)\\b      (case-insensitive)
Rule B (fallback, only if A finds nothing): the first word token of the reply, after stripping markdown
    marks, is CORRECT or INCORRECT.
Otherwise UNPARSEABLE. A reply cut by the output limit (finish_reason == "length") with no Rule-A line is
TRUNCATED (reported separately; counted in the denominators, never dropped). Empty text -> EMPTY.
Primary verdict = A, else B. `rule` records which rule fired."""
import re
A = re.compile(r"^[\s*_#>`-]*VERDICT[\s*_`]*[:：-]?[\s*_`]*(CORRECT|INCORRECT)\b", re.I)
B = re.compile(r"^[\s*_#>`\"'(\[-]*(CORRECT|INCORRECT)\b", re.I)

def parse(text, finish_reason=None):
    if not text or not text.strip():
        return {"verdict": "TRUNCATED" if finish_reason == "length" else "EMPTY", "rule": None}
    hits = [m.group(1).upper() for line in text.splitlines() for m in [A.match(line)] if m]
    if hits:
        return {"verdict": hits[-1], "rule": "A", "n_verdict_lines": len(hits),
                "verdict_lines_conflict": len(set(hits)) > 1}
    if finish_reason == "length":
        return {"verdict": "TRUNCATED", "rule": None}
    m = B.match(text.strip())
    if m:
        return {"verdict": m.group(1).upper(), "rule": "B"}
    return {"verdict": "UNPARSEABLE", "rule": None}
