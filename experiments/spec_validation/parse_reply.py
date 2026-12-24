"""Extract the single JSON object {"decision", "reason", "normalized"} from a raw model reply.  Pure Python, no kernel.

Leniency rule (the same for every model; nothing model-specific):
  1. The reply may contain prose, a markdown code fence, or both around the object (this is NOT penalised).
  2. Every balanced top-level {...} span (string-aware) that parses as strict JSON, has no duplicate key, is an object and has a
     "decision" key is a candidate.  Candidates that are byte-identical after canonical serialisation count once.
  3. Exactly one distinct candidate -> it is the reply.  None -> parse failure ("no_object").  Two or more different ones ->
     parse failure ("ambiguous"): the prompt asks for ONE object, and the parser does not guess which of several the model meant.
  4. "decision" must be the string "accept" or "reject" (surrounding whitespace / letter case ignored); anything else -> "bad_decision".
  5. decision == "accept" needs "normalized" to be a JSON object, else "accept_without_normalized".  A "normalized" given with
     "reject" is ignored.  "reason" is free text, optional.
  6. No repair of the JSON itself (no trailing-comma fixing, no single quotes, no comments, NaN/Infinity rejected).
A parse failure is recorded and treated as NOTHING DELIVERED; it counts as neither an accept nor a reject decision.

parse_reply(text) -> {"status": "ok"|"parse_fail", "error": str|None, "decision", "reason", "normalized"}
"""
from __future__ import annotations

import json


class _Dup(ValueError):
    pass


def _pairs(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise _Dup(k)
        d[k] = v
    return d


def _const(x):
    raise ValueError("non-finite constant " + x)


def _spans(text: str):
    """Balanced top-level {...} spans, string-aware.  An unbalanced '{' is skipped one character at a time."""
    i, n = 0, len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth, j, in_str, esc = 0, i, False, False
        end = None
        while j < n:
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end = j + 1
                    break
            j += 1
        if end is None:
            i += 1
            continue
        yield text[i:end]
        i = end


def parse_reply(text) -> dict:
    fail = lambda why: {"status": "parse_fail", "error": why, "decision": None, "reason": None, "normalized": None}  # noqa: E731
    if not isinstance(text, str) or not text.strip():
        return fail("empty")
    cands = {}
    for sp in _spans(text):
        try:
            obj = json.loads(sp, object_pairs_hook=_pairs, parse_constant=_const)
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, dict) and "decision" in obj:
            cands[json.dumps(obj, sort_keys=True)] = obj
    if not cands:
        return fail("no_object")
    if len(cands) > 1:
        return fail("ambiguous")
    obj = next(iter(cands.values()))
    dec = obj["decision"]
    dec = dec.strip().lower() if isinstance(dec, str) else None
    if dec not in ("accept", "reject"):
        return fail("bad_decision")
    norm = obj.get("normalized")
    if dec == "accept" and not isinstance(norm, dict):
        return fail("accept_without_normalized")
    reason = obj.get("reason")
    return {"status": "ok", "error": None, "decision": dec, "reason": reason if isinstance(reason, str) else None,
            "normalized": norm if dec == "accept" else None}


if __name__ == "__main__":
    import sys
    print(json.dumps(parse_reply(open(sys.argv[1]).read()), indent=1)[:2000])
