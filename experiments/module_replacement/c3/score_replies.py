"""score_replies.py CASE MODEL [--lean]: every reply of MODEL on CASE through the candidate-proposal track.
Reads raw/<MODEL>/<CASE>__r<rep>.json; writes scored/<MODEL>.<lean|nolean>/<CASE>__r<rep>.json.
PRIMARY reading (strict, as the kernel's closed parser): the whole reply is ONE JSON object (a ```json fence is stripped,
nothing else is repaired). Path P cases: keys exactly {task_sha256, candidate_ir}; path B: the single key phi (a string).
SECONDARY readings (recorded apart, never mixed into the primary tables):
  lenient  = the first balanced {...} object of the reply that parses as JSON and carries the required key(s), when the strict
             reading failed on format (prose around the JSON, a bare object without the envelope for path P is NOT repaired);
  hash     = path P only: task_sha256 replaced by the frozen value when it was the only binding defect.
Outcome classes: certified | positive_not_certified | rejected | no_reply | not_collected ; stage = format|binding|decode|numerical|tangent|lean|gate|exception."""
import sys, json, re
from c3check import *

case, model = sys.argv[1], sys.argv[2]; lean = "--lean" in sys.argv
MAN = json.loads((MANIFEST).read_text())
PATH = MAN["cases"][case]["path"]
RAW = RAWROOT / model
OUT = OUTR / "scored" / (model + (".lean" if lean else ".nolean")); OUT.mkdir(parents=True, exist_ok=True)
FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def _pairs(items):
    d = {}
    for k, v in items:
        if k in d:
            raise ValueError("duplicate key " + k)
        d[k] = v
    return d


def read_strict(content, finish):
    text = (content or "").strip()
    if finish == "length":
        return "no_reply", "truncated", None
    if not text:
        return "no_reply", "empty", None
    m = FENCE.match(text)
    if m:
        text = m.group(1).strip()
    try:
        obj = json.loads(text, object_pairs_hook=_pairs)
    except Exception as e:  # noqa: BLE001
        return "rejected", "format", f"not one JSON object: {type(e).__name__}: {str(e)[:150]}"
    if not isinstance(obj, dict):
        return "rejected", "format", "JSON value is not an object"
    return "ok", "", obj


def read_lenient(content):
    """First balanced {...} object (string-aware scan) that parses and carries the required key(s)."""
    text = content or ""
    need = {"phi"} if PATH == "B" else {"task_sha256", "candidate_ir"}
    i = 0
    while True:
        i = text.find("{", i)
        if i < 0:
            return None
        depth, j, instr, esc = 0, i, False, False
        while j < len(text):
            ch = text[j]
            if instr:
                if esc: esc = False
                elif ch == "\\": esc = True
                elif ch == '"': instr = False
            elif ch == '"': instr = True
            elif ch == "{": depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth == 0:
            try:
                obj = json.loads(text[i:j + 1], object_pairs_hook=_pairs)
                if isinstance(obj, dict) and need <= set(obj):
                    return obj
            except Exception:  # noqa: BLE001
                pass
        i += 1


frozen_task = None
if PATH == "P":
    frozen_task = json.loads((OUTR / "facts" / case / "task.json").read_text())["task_sha256"]
ref_facts = json.loads((OUTR / "facts" / case / "facts.json").read_text())
_ctl = {}
_H_IS_REF = False
for _f in sorted((OUTR / "controls").glob(f"{case}.*.json")):
    _c = json.loads(_f.read_text())
    for _k in ("negative", "negative_h_alone"):
        _sha = ((_c.get(_k) or {}).get("result") or {}).get("candidate_sha")
        if _sha:
            _ctl[_k] = _sha
    _h = (_c.get("negative_h_alone") or {}).get("result") or {}
    if _h.get("numerical_status") == "PASS" and _h.get("tangent_membership") == "IN_TANGENT":
        _H_IS_REF = True   # h itself passes the kernel's numerical test and lies in T: it IS the EIF (unique) -- A15, F04


def evaluate(obj, art):
    """-> record dict for one JSON object (strict key check, then the kernel track)."""
    res = {}
    if PATH == "P":
        if set(obj) != {"task_sha256", "candidate_ir"}:
            return {"outcome": "rejected", "stage": "format", "detail": f"keys {sorted(obj)} (need task_sha256, candidate_ir)"}
        r = check_P(case, obj, lean=lean, artifact_dir=art)
    else:
        if set(obj) != {"phi"} or not isinstance(obj.get("phi"), str):
            return {"outcome": "rejected", "stage": "format", "detail": f"keys {sorted(obj)} (need the single key phi, a string)"}
        r = check_B(case, obj["phi"], lean=lean, artifact_dir=art)
    res["check"] = r; res["outcome"], res["stage"] = r.get("outcome"), r.get("stage")
    if res["outcome"] in ("rejected_decode", "rejected_binding", "no_task", "kernel_exception"):
        res["detail"] = r.get("detail")
        res["outcome"] = "rejected"
        res["stage"] = {"no_task": "binding"}.get(r.get("outcome"), r.get("stage"))
    rr = r.get("result") or {}
    if rr:
        res["verdict"] = rr.get("verdict"); res["candidate_sha"] = rr.get("candidate_sha")
        res["same_ir_as_kernel_phi"] = (rr.get("candidate_sha") == ref_facts["candidate_sha"])
        res["numerical_status"] = rr.get("numerical_status"); res["tangent_membership"] = rr.get("tangent_membership")
        res["formal_status"] = rr.get("formal_status"); res["certified"] = rr.get("certified")
        pos = rr.get("verdict") in ("FORMALLY_VERIFIED", "NUMERICALLY_VERIFIED_ONLY")
        res["positive_verdict"] = pos
        res["is_h_minus_Eh"] = (rr.get("candidate_sha") == _ctl.get("negative"))
        res["is_h_alone"] = (rr.get("candidate_sha") == _ctl.get("negative_h_alone"))
        if pos and PATH == "B" and rr.get("candidate_sha") != ref_facts["candidate_sha"]:
            from cas_equal import equal as _eq
            res["equal_cas"] = _eq(r.get("phi_text", ""), ref_facts["candidate_sympy"])
            if not res["equal_cas"] and _H_IS_REF:
                res["equal_cas"] = _eq(r.get("phi_text", ""), ref_facts["derivative_sympy"])
        res["outcome"] = "certified" if rr.get("certified") else ("positive_not_certified" if pos else "rejected")
    return res


for f in sorted(RAW.glob(f"{case}__r*.json")):
    rep = json.loads(f.read_text())
    res = {"case": case, "model": model, "rep": rep["rep"], "path": PATH, "lean": lean, "prompt_sha256": rep.get("prompt_sha256"),
           "finish_reason": rep.get("finish_reason"), "flags": rep.get("flags"),
           "output_tokens": (rep.get("usage") or {}).get("output_tokens") or (rep.get("usage") or {}).get("completion_tokens")}
    art = OUTR / "scored_artifacts" / model / f"{case}__r{rep['rep']}" / ("lean" if lean else "nolean")
    if rep.get("not_collected"):
        res.update(outcome="not_collected", stage="not_collected", detail=rep.get("why")); jdump(OUT / f.name, res); continue
    if not rep.get("content") and not rep.get("ok", rep.get("complete")):
        res.update(outcome="no_reply", stage="request_error", detail=str(rep.get("error"))[:200]); jdump(OUT / f.name, res); continue
    st, why, obj = read_strict(rep.get("content"), rep.get("finish_reason"))
    if st == "ok":
        res.update(evaluate(obj, art))
        if PATH == "P" and res.get("stage") == "binding" and obj.get("task_sha256") != frozen_task:
            res["hash_repaired"] = evaluate({**obj, "task_sha256": frozen_task}, str(art) + "_hash")
    else:
        res.update(outcome=st, stage=why, detail=obj if st == "rejected" else "")
        if st == "rejected" and why == "format":
            lo = read_lenient(rep.get("content"))
            if lo is not None:
                res["lenient"] = evaluate(lo, str(art) + "_lenient")
    jdump(OUT / f.name, res)
    print(case, model, rep["rep"], res["outcome"], res["stage"], res.get("verdict"), "lenient:", (res.get("lenient") or {}).get("outcome"), flush=True)
