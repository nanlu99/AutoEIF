"""Parse the raw C2 replies of one model into C2/replies/<model>/<case>.rep<k>.json.

usage: parse_replies.py <model-dir> [<model-dir> ...]      (raw/<model-dir>/ must exist)

Output record (keys fixed by the task: h, status, raw_sha256, seed; extra keys are informational):
  {"h": "<expression string or null>", "status": "ok|invalid|empty|truncated", "raw_sha256": sha256 of the reply text
   (the `content` field of the raw file = the model's visible answer; for Qwen the thinking is kept separately in the raw file and
   is NOT part of the hashed text), "seed": 100 + k, "rep": k, "case": ..., "model": ..., "reason": ..., ...}
Status rules (see parse_lib.py): last JSON object with key "h"; ok / invalid / empty / truncated.
A slot written as `not_collected` is reported with status "not_collected".
`ok` additionally requires: the expression passes an AST whitelist, SymPy parses it, and every name is in the case alphabet.json
(observed NAME_star and plain NAME, nuisance functions, density heads, f_<coordinate>, constants, the syntax constructs Expectation,
Integral, Eq, KroneckerDelta, Heaviside, exp, the constant oo and, for time integrals, `_x`). '^' is read as power (alphabet syntax).
DONE_<model> is written only when all 170 raw replies exist and none is an unfinished request.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import sys
from pathlib import Path

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parse_lib as PL  # noqa: E402

from c2common import C2, DATA  # noqa: E402
RAW = Path(os.environ.get("MR_RAW", "runs")).resolve() / "C2"   # collect.py output: <arm>/<tag>/<case>__r<rep>.json
OUT = C2 / "replies"
SEEDS = [100, 101, 102, 103, 104]
CONSTRUCT_FUNCS = {"Expectation", "Integral", "Eq", "KroneckerDelta", "Heaviside", "exp"}
STD_MATH = {"log", "sqrt", "Abs", "Max", "Min", "Piecewise", "Rational", "sign", "ln", "sin", "cos", "tan", "floor"}
TIME_VAR = re.compile(r"_[a-z]")


class _Timeout(Exception):
    pass


def _alarm(_s, _f):
    raise _Timeout()


def allowed_names(alpha):
    obs = alpha["observed_variables"]
    variables = {o["name"] for o in obs} | {o["bound_name"] for o in obs} | {c["name"] for c in alpha["constants"]} | {"oo"}
    funcs = ({n["name"] for n in alpha["nuisance_functions"]} | {n["name"] for n in alpha["density_heads"]} |
             {f"f_{o['bound_name']}" for o in obs} | CONSTRUCT_FUNCS)
    return variables, funcs


def check_h(h: str, alpha):
    """-> (ok, reason, outside_names)"""
    variables, funcs = allowed_names(alpha)
    text = h.replace("^", "**")
    try:
        names, calls = PL.safe_names(text)
    except ValueError as exc:
        return False, str(exc), []
    outside = sorted({n for n in names if n not in variables and not TIME_VAR.fullmatch(n)} |
                     {c for c in calls if c not in funcs})
    if outside:
        std = all(n in STD_MATH for n in outside)
        return False, "names outside the alphabet: " + ", ".join(outside) + (" (standard SymPy math functions)" if std else ""), outside
    local = {}
    for n in names:
        local[n] = sp.oo if n == "oo" else sp.Symbol(n)
    for c in calls:
        local[c] = {"Integral": sp.Integral, "Eq": sp.Eq, "KroneckerDelta": sp.KroneckerDelta,
                    "Heaviside": sp.Heaviside, "exp": sp.exp}.get(c) or sp.Function(c)
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(20)
    try:
        parse_expr(text, local_dict=local, transformations=standard_transformations, evaluate=False)
    except _Timeout:
        return False, "SymPy parse timeout", []
    except Exception as exc:  # noqa: BLE001
        return False, f"SymPy cannot parse: {type(exc).__name__}: {str(exc)[:200]}", []
    finally:
        signal.alarm(0)
    return True, "", []


def classify(raw: dict, alpha):
    content = raw.get("content") or ""
    fin = raw.get("finish_reason")
    cut = fin in ("length", "max_tokens")
    rec = {"h": None, "reason": "", "outside": []}
    found = PL.last_h_object(content)
    if found is None:
        if cut:
            rec.update(status="truncated", reason=f"finish_reason={fin} and no JSON object with key h")
        elif not content.strip():
            rec.update(status="empty", reason="blank reply")
        else:
            rec.update(status="invalid", reason="no JSON object with key h")
        return rec
    h = found[0]["h"]
    if isinstance(h, (int, float)) and not isinstance(h, bool):
        h = str(h)
        rec["reason"] = "h was a JSON number"
    if h is None or (isinstance(h, str) and not h.strip()):
        rec.update(status="empty", reason="h is null or empty")
        return rec
    if not isinstance(h, str):
        rec.update(status="invalid", reason=f"h is a JSON {type(h).__name__}, not a string")
        return rec
    rec["h"] = h
    ok, why, outside = check_h(h, alpha)
    rec["status"] = "ok" if ok else "invalid"
    rec["reason"] = (rec["reason"] + "; " + why).strip("; ") if why else rec["reason"]
    rec["outside"] = outside
    if cut:
        rec["reason"] = (rec["reason"] + "; finish_reason=" + str(fin) + " but h readable").strip("; ")
    return rec


def parse_model(model: str):
    rawdir = RAW / model
    cases = sorted(p.name for p in (DATA / "cases").iterdir() if p.is_dir())
    outdir = OUT / model
    outdir.mkdir(parents=True, exist_ok=True)
    counts = {}
    missing = []
    for case in cases:
        alpha = json.loads((DATA / "cases" / case / "alphabet.json").read_text())
        for k in range(5):
            f = rawdir / f"{case}__r{k}.json"
            if not f.exists():
                missing.append(f"{case}.rep{k}")
                continue
            raw = json.loads(f.read_text())
            if raw.get("not_collected"):
                st = {"h": None, "status": "not_collected", "reason": raw.get("reason", ""), "outside": []}
            elif not raw.get("complete"):
                missing.append(f"{case}.rep{k}(incomplete)")
                continue
            else:
                st = classify(raw, alpha)
            content = raw.get("content") or ""
            rec = {"h": st["h"], "status": st["status"], "raw_sha256": hashlib.sha256(content.encode()).hexdigest(),
                   "seed": SEEDS[k], "rep": k, "case": case, "model": model, "reason": st["reason"],
                   "names_outside_alphabet": st["outside"], "finish_reason": raw.get("finish_reason"),
                   "raw_file": f"C2/{model}/{case}__r{k}.json",
                   "completion_tokens": (raw.get("usage") or {}).get("completion_tokens") or (raw.get("usage") or {}).get("output_tokens")}
            (outdir / f"{case}.rep{k}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
            counts[st["status"]] = counts.get(st["status"], 0) + 1
    n = sum(counts.values())
    print(f"{model}: {n}/170 parsed {dict(sorted(counts.items()))}; missing {len(missing)}", flush=True)
    done = OUT / f"DONE_{model}"
    if n == 170 and not missing:
        done.write_text(json.dumps({"model": model, "n": n, "counts": counts}, indent=1) + "\n")
        print(f"wrote {done.name}")
    elif done.exists():
        done.unlink()
    return counts, missing


if __name__ == "__main__":
    for m in sys.argv[1:]:
        parse_model(m)
