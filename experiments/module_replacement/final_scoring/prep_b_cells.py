"""Notation bridge, stage 1 (no kernel run): bridge every constructed candidate of data/judge_pool.json to the kernel's alphabet
(bridge variant `cells`) and deduplicate. Used by experiments/checker_comparison (its internal candidate objects start from this map).
usage: prep_b_cells.py pool
Writes raw/b/candidates.json  {key: {case, variant, canonical, kernel_str}}   (key = sha256(case|srepr(kernel expr))[:20])
       raw/b/answer_map.pool.json  [{source, id, case, variant, key | status, detail}]
Statuses : no_formula, not_bridged_case, not_expressible, parse_error. Nothing is dropped."""
import sys, json, hashlib
import sympy as sp
from bridge_lib import *

VARIANTS = ["cells"]
sources = sys.argv[1:] or ["pool"]
cand_path = BJ / "raw/b/candidates.json"
cands = json.loads(cand_path.read_text()) if cand_path.exists() else {}
# only cases whose bridge is validated and FROZEN (data/b/frozen_cases.txt) are run; others are pending
bridged = [l.strip() for l in (DATA_B / "frozen_cases.txt").read_text().split() if l.strip()]
import signal
class _Timeout(Exception):
    pass
def _alarm(signum, frame):
    raise _Timeout()
signal.signal(signal.SIGALRM, _alarm)
CANCEL_TIMEOUT = 60  # seconds for sympy.cancel on one bridged expression (variant cells+cancel)
excluded = json.loads((DATA_B / "excluded_cases.json").read_text()) if (DATA_B / "excluded_cases.json").exists() else {}

def items(source):
    if source == "pool":
        for o in json.loads((DATA / "judge_pool.json").read_text()):
            yield {"source": source, "id": o["cand_id"], "case": o["case"], "sympy": o["sympy"]}

_cache = {}
for source in sources:
    amap = []
    for it in items(source):
        base = {"source": source, "id": it["id"], "case": it["case"]}
        if not it["sympy"]:
            amap.append({**base, "variant": "*", "status": "no_formula"}); continue
        if it["case"] in excluded or it["case"] not in bridged:
            amap.append({**base, "variant": "*", "status": "not_bridged_case",
                         "detail": excluded.get(it["case"], "no reference problem / no bridge")}); continue
        for v in VARIANTS:
            ck = (it["case"], v, it["sympy"])
            if ck in _cache:
                hit = _cache[ck]
                amap.append({**base, **hit}); continue
            try:
                signal.alarm(CANCEL_TIMEOUT)
                try:
                    kexpr, _ = to_kernel_sympy(it["case"], it["sympy"], v)
                finally:
                    signal.alarm(0)
            except _Timeout:
                _cache[ck] = {"variant": v, "status": "not_expressible", "detail": f"sympy.cancel did not finish in {CANCEL_TIMEOUT}s"}
                amap.append({**base, "variant": v, "status": "not_expressible", "detail": f"sympy.cancel did not finish in {CANCEL_TIMEOUT}s"}); continue
            except NotExpressible as e:
                amap.append({**base, "variant": v, "status": "not_expressible", "detail": str(e)[:500]}); continue
            except Exception as e:
                amap.append({**base, "variant": v, "status": "parse_error", "detail": f"{type(e).__name__}: {e}"[:500]}); continue
            key = hashlib.sha256((it["case"] + "|" + sp.srepr(kexpr)).encode()).hexdigest()[:20]
            cands.setdefault(key, {"case": it["case"], "variant": v, "canonical": it["sympy"], "kernel_str": str(kexpr)})
            _cache[ck] = {"variant": v, "key": key}
            amap.append({**base, "variant": v, "key": key})
    jdump(BJ / f"raw/b/answer_map.{source}.json", amap)
    from collections import Counter
    print(source, "rows", len(amap), Counter(a.get("status", "candidate") for a in amap))
jdump(cand_path, cands)
keys = sorted(cands)
(BJ / "raw/b/keys.txt").write_text("\n".join(keys) + "\n")
print("unique candidates", len(keys))
