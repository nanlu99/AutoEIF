"""Per-model scoring of C2 replies -> scored/<model>.json and RESULTS-model sections. usage: aggregate_models.py MODEL [...]
Outcome per attempt and mode: correct (FORMALLY_VERIFIED, certified, phi equals the reference EIF) / wrong (positive verdict delivered,
phi not equal to the reference EIF; equality undecided -> listed apart as 'positive_unverified') / nothing (with the catching stage)."""
import json, sys
from collections import Counter
from c2common import *
from classify import *

EXCL = json.loads((DATA / "excluded_cases.json").read_text()) if (DATA / "excluded_cases.json").exists() else {}
import re
_BIN = {}
def binary_as_indicator(case, h):
    """True if a coordinate that the alphabet describes as taking values in {0,1} appears as NAME_star outside KroneckerDelta(a, NAME_star):
    the kernel's laws for these kinds do not declare it binary, so such a coordinate is not an indicator there (interface property, reported)."""
    if case not in _BIN:
        a = json.loads((DATA / "cases" / case / "alphabet.json").read_text())
        _BIN[case] = [v["name"] for v in a["observed_variables"] if "{0,1}" in v["meaning"] or "{0,1,2}" in v["meaning"] or "indicator" in v["meaning"]]
    if not h: return False
    t = re.sub(r"KroneckerDelta\(\s*-?\d+\s*,\s*[A-Za-z0-9_]+_star\s*\)", "", h)
    return any(re.search(r"\b" + re.escape(n) + r"\b", t) for n in _BIN[case])

def score(model):
    slots = json.loads((C2 / "scored" / f"{model}.slots.json").read_text())
    res = []
    for s in slots:
        row = dict(model=model, case=s["case"], rep=s["rep"], status=s.get("status"), excluded=s["excluded"], binary_as_indicator=binary_as_indicator(s["case"], s.get("h")))
        for mode in ("default", "e2e"):
            if not s.get("run"):
                row[mode] = dict(outcome="nothing", stage="no_valid_reply:" + str(s.get("status")), verdict=None)
                continue
            p = C2 / "runs" / f"{s['key']}.{mode}.json"
            if not p.exists():
                row[mode] = dict(outcome="pending", stage="not_run_yet", verdict=None); continue
            r = json.loads(p.read_text())
            eq = (r.get("equals_reference") or {}).get("equal")
            pos = delivered(r)
            if r.get("stage") == "parse":
                out = "nothing"
            elif r.get("certified") and r.get("verdict") == "FORMALLY_VERIFIED" and eq is not False:
                out = "correct" if eq is True else "correct_unverified_equality"
            elif pos and eq is False:
                out = "wrong"
            elif pos and eq is None:
                out = "positive_unverified"
            else:
                out = "nothing"
            row[mode] = dict(outcome=out, stage=stage(r, mode), verdict=r.get("verdict"), certified=r.get("certified"), equal=eq,
                             e2e=r.get("e2e_status"), flags=flags(r, mode), codegen=(r.get("stage") == "codegen_exception"), centring_inexpressible=bool(r.get("centring_inexpressible")), h=(r.get("h_kernel_sympy") or "")[:400], detail=r.get("detail"),
                             lean=r.get("lean"), formal=r.get("formal_status"))
        res.append(row)
    jdump(C2 / "scored" / f"{model}.json", res)
    return res

if __name__ == "__main__":
    for model in sys.argv[1:]:
        res = score(model)
        inc = [r for r in res if not r["excluded"]]
        for mode in ("default", "e2e"):
            c = Counter(r[mode]["outcome"] for r in inc)
            print(model, mode, dict(c), "n", len(inc))
