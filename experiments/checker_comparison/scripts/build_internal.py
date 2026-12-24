"""Checker comparison, internal objects (one case per task): internal candidate objects (IR nodes) and their rendering.
correct = the system's own arm-E candidate (sympy of the final certified run) -> IR node via the system's own from_sympy with the
          keyword arguments the pipeline itself used for that spec (captured from a pass-1 run); check: candidate_hash == the run's candidate_sha.
wrong   = the constructed controls, converted through the existing candidate interface (bridge, 'cells') into kernel sympy -> the SAME from_sympy;
          check: serialize(node) == the IR the system checked in the pool run (work-W, candidate_ir_in).
Rendering (one printer for all): sp.sstr(to_sympy(node)) is the judged text (build_v2.py); sp.latex(to_sympy(node)) is recorded alongside.
usage: build_internal.py CASE  -> $M/v2/internal/<CASE>.json"""
import sys, os, json, hashlib
from pathlib import Path
sys.path.insert(0, os.environ["R"] + "/experiments/module_replacement/b")
from bridge_lib import *
from autoeif.ir import from_sympy, to_sympy, serialize, candidate_hash
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec
import sympy as sp
M = Path(os.environ["O"]) / "checker_work"
case = sys.argv[1]
out = {"case": case, "correct": None, "wrong": []}

def capture(spec, tag):
    cap = Capture().install()
    try:
        base = run(spec, skip_formal=True, artifact_dir=f"/tmp/m4int_{case}_{tag}")
    finally:
        cap.uninstall()
    return cap.calls[0][1], base

def render(node):
    e = to_sympy(node)
    return sp.latex(e), sp.sstr(e)

# correct
s = json.load(open(M / f"E/runs/{case}/summary.json"))
specE = ProblemSpec.from_dict({k: v for k, v in json.load(open(M / f"specs/{case}.json")).items()}); specE.validate()
kwE, baseE = capture(specE, "E")
nodeE = baseE.candidate_node
src = "the system's own candidate node (arm-E run on the release system)"
if nodeE is None or candidate_hash(nodeE) != s["candidate_sha"]:
    nodeE = from_sympy(kparse(s["candidate_sympy"]), **kwE); src = "from_sympy of the arm-E candidate sympy (fallback)"

lat, st = render(nodeE)
out["correct"] = dict(node_source=src, cand_id=f"{case}#sys", ir=serialize(nodeE), ir_sha=candidate_hash(nodeE), run_candidate_sha=s["candidate_sha"],
                      same_as_run_candidate=(candidate_hash(nodeE) == s["candidate_sha"]), latex=lat, sstr=st,
                      text_sha256=hashlib.sha256(lat.encode()).hexdigest(), kernel_certified_arm_E=bool(s["certified"]))
# wrong
am = json.load(open(M / "work-W/b/raw/b/answer_map.pool.json"))
cands = json.load(open(M / "work-W/b/raw/b/candidates.json"))
ctl = [a for a in am if a["case"] == case and "#ctl:" in a["id"]]
if ctl:
    spec = load_spec(case)
    kw, _b = capture(spec, "W")
for a in ctl:
    rec = {"cand_id": a["id"], "key": a.get("key"), "status": a.get("status", "bridged")}
    if "key" in a:
        r = json.load(open(M / f"work-W/b/raw/b/results/{a['key']}.json"))
        rec["kernel_outcome"] = r["outcome"]; rec["kernel_stage"] = r.get("stage")
        if r.get("stage") == "checked":
            node = from_sympy(kparse(cands[a["key"]]["kernel_str"]), **kw)
            rec["ir_matches_pool_run"] = (serialize(node) == r["candidate_ir_in"])
            lat, st = render(node)
            rec.update(ir=serialize(node), ir_sha=candidate_hash(node), latex=lat, sstr=st, text_sha256=hashlib.sha256(lat.encode()).hexdigest())
    out["wrong"].append(rec)
(M / "v2/internal").mkdir(parents=True, exist_ok=True)
json.dump(out, open(M / f"v2/internal/{case}.json", "w"), indent=1)
print(case, "correct same-as-run:", out["correct"]["same_as_run_candidate"], "wrong converted:", sum(1 for w in out["wrong"] if "ir" in w), "of", len(out["wrong"]))
