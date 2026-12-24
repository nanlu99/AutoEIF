"""Turn collected replies into injections + run lists.  usage: prep_replies.py MODEL [MODEL ...]
replies/<model>/<case>.rep<k>.json = {"h": "...", "raw_sha256": "...", "status": "ok|invalid|empty|truncated|not_collected"}
Writes injections/rep.<model>.<case>.rep<k>.json (status ok with a non-empty h), lists/rep_<model>.txt (default + e2e runs; skips runs
whose result file already exists and is complete), and scored/<model>.slots.json (one row per slot incl. those never run)."""
import json, sys, os
from c2common import *
def _done(r):
    return r.get("stage") == "parse" or (r.get("stage") == "kernel" and r.get("formal_status") != "UNAVAILABLE")

EXCL = DATA / "excluded_cases.json"
excluded = json.loads(EXCL.read_text()) if EXCL.exists() else {}
for model in sys.argv[1:]:
    d = C2 / "replies" / model
    slots, lines = [], []
    for case in CASES35:
        for k in range(5):
            f = d / f"{case}.rep{k}.json"
            slot = {"model": model, "case": case, "rep": k, "excluded": case in excluded}
            if not f.exists():
                slot.update(status="missing", run=False); slots.append(slot); continue
            r = json.loads(f.read_text())
            slot.update(status=r.get("status"), raw_sha256=r.get("raw_sha256"), h=r.get("h"))
            h = r.get("h")
            if case in excluded or r.get("status") != "ok" or not isinstance(h, str) or not h.strip():
                slot["run"] = False; slots.append(slot); continue
            key = f"rep.{model}.{case}.rep{k}"
            jdump(C2 / "injections" / f"{key}.json", {"case": case, "kind": "text", "h": h, "centre": True, "meta": {"model": model, "rep": k}})
            slot.update(run=True, key=key)
            for mode in ("default", "e2e"):
                out = C2 / "runs" / f"{key}.{mode}.json"
                if not (out.exists() and _done(json.loads(out.read_text()))):
                    lines.append(f"{case} {key} {mode}")
            slots.append(slot)
    jdump(C2 / "scored" / f"{model}.slots.json", slots)
    (C2 / "lists" / f"rep_{model}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    print(model, "slots", len(slots), "to run", len(lines), "of which valid h", sum(s.get("run", False) for s in slots))
