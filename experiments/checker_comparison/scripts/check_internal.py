"""Checker comparison, system check: the system checks the internal objects directly (no text re-parse), real Lean, release system.
correct: the system's own candidate node, checked via run(candidate_override=node, skip_formal=False) (positive control: by construction).
wrong:   a constructed control whose IR is byte-identical to the object the pool run checked -> that pool result is reused (verified by IR equality);
         otherwise (IR differs only by sympy re-parse of the stored bridged string) it is re-checked here.
usage: check_internal.py CASE -> $M/v2/kernel/<CASE>.json"""
import sys, os, json, time
from pathlib import Path
sys.path.insert(0, os.environ["R"] + "/experiments/module_replacement/b")
from bridge_lib import *
from autoeif.ir import from_sympy, serialize, candidate_hash
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec
M = Path(os.environ["O"]) / "checker_work"
case = sys.argv[1]
KDIR = os.environ.get("KDIR", "v2/kernel")
internal = json.load(open(M / f"v2/internal/{case}.json"))
out = {"case": case, "correct": None, "wrong": {}}

def capture(spec, tag):
    cap = Capture().install()
    try:
        base = run(spec, skip_formal=True, artifact_dir=f"/tmp/m4chk_{case}_{tag}")
    finally:
        cap.uninstall()
    return cap.calls[0][1], base

def check(spec, node, tag):
    t0 = time.time()
    res = run(spec, candidate_override=node, skip_formal=False, artifact_dir=str(M / (KDIR + "_artifacts") / case / tag))
    rr = result_record(res)
    return {"outcome": classify(rr, True), "seconds": time.time() - t0, "result": rr, "candidate_sha": candidate_hash(node)}

specE = ProblemSpec.from_dict(json.load(open(M / f"specs/{case}.json"))); specE.validate()
kwE, baseE = capture(specE, "E")
nodeE = baseE.candidate_node
if nodeE is None or serialize(nodeE) != internal['correct']['ir']:
    sE = json.load(open(M / f'E/runs/{case}/summary.json')); nodeE = from_sympy(kparse(sE['candidate_sympy']), **kwE)
same_frozen = serialize(nodeE) == internal["correct"]["ir"]
out["kernel_head"] = os.popen("git -C " + os.environ["R"] + " rev-parse HEAD").read().strip()
out["correct"] = {"cand_id": internal["correct"]["cand_id"], "own_node_same_as_frozen_text_object": same_frozen, **check(specE, nodeE, "correct")}
if not same_frozen:
    sE = json.load(open(M / f"E/runs/{case}/summary.json")); fz = from_sympy(kparse(sE["candidate_sympy"]), **kwE)
    out["correct_frozen_object"] = check(specE, fz, "correct_frozen")
todo = [w for w in internal["wrong"] if "ir" in w and (os.environ.get("NOREUSE") or not w.get("ir_matches_pool_run"))]
for w in internal["wrong"]:
    if "ir" in w and w.get("ir_matches_pool_run") and not os.environ.get("NOREUSE"):
        r = json.load(open(M / f"work-W/b/raw/b/results/{w['key']}.json"))
        out["wrong"][w["cand_id"]] = {"outcome": r["outcome"], "reused_pool_run": True, "result": r.get("result")}
if todo:
    spec = load_spec(case)
    kw, _b = capture(spec, "W")
    cands = json.load(open(M / "work-W/b/raw/b/candidates.json"))
    for w in todo:
        node = from_sympy(kparse(cands[w["key"]]["kernel_str"]), **kw)
        assert serialize(node) == w["ir"]
        out["wrong"][w["cand_id"]] = {**check(spec, node, "w_" + w["key"]), "reused_pool_run": False}
(M / KDIR).mkdir(parents=True, exist_ok=True)
json.dump(out, open(M / KDIR / f"{case}.json", "w"), indent=1, default=str)
print(case, out["correct"]["outcome"], {k: v["outcome"] for k, v in out["wrong"].items() if not v["reused_pool_run"]})
