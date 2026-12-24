"""controls.py CASE [--lean]: deterministic positive and negative control of arm C3 (no model).
POSITIVE: the kernel's own phi through the candidate-proposal path of the case (P: candidate-proposal JSON via execution.execute /
          checked_candidate; B: notation bridge from the kernel's own SymPy text). Must certify (with --lean); without Lean the
          reported facts are: decodes, same candidate hash as the kernel's own, numerics PASS, IN_TANGENT.
NEGATIVE: the unprojected h - E[h]. Must not certify; the catching stage is recorded.
Writes controls/<case>[.lean|.nolean].json"""
import sys, json, traceback
from c3check import *

case = sys.argv[1]; lean = "--lean" in sys.argv
OUT = OUTR / "controls"; OUT.mkdir(parents=True, exist_ok=True)
facts = json.loads((OUTR / "facts" / case / "facts.json").read_text())
PATH = json.loads((MANIFEST).read_text())["cases"].get(case, {}).get("path")
rec = {"case": case, "lean": lean, "path": PATH}
art = OUTR / "controls_artifacts" / case / ("lean" if lean else "nolean")

if PATH == "P":
    from autoeif import execution as X
    from autoeif.ir import raw_to_json, Add, Mul, Const, Expectation, candidate_hash
    spec, base, _ = baseline(case, skip_formal=True, artifact_dir=art / "bl")
    task = X.candidate_task(base)
    phi_ir = task["candidate_ir"]
    rec["task_sha256"] = str(task["task_sha256"]); rec["kernel_phi_sha"] = base.candidate_sha
    rec["positive"] = check_P(case, {"task_sha256": task["task_sha256"], "candidate_ir": phi_ir}, lean=lean, artifact_dir=art / "pos")
    h = base.derivative_node
    neg_node = Add((h, Mul((Const(-1), Expectation(h)))))
    rec["negative_node_sha"] = candidate_hash(neg_node)
    neg_ir = json.loads(raw_to_json(neg_node))
    rec["negative"] = check_P(case, {"task_sha256": task["task_sha256"], "candidate_ir": neg_ir}, lean=lean, artifact_dir=art / "neg")
    rec["negative_is_kernel_phi"] = (candidate_hash(neg_node) == base.candidate_sha)
    # the unprojected h itself (A15: h = phi)
    rec["negative_h_alone"] = check_P(case, {"task_sha256": task["task_sha256"], "candidate_ir": json.loads(raw_to_json(h))}, lean=lean, artifact_dir=art / "negh")
else:
    phi = facts["candidate_sympy"]; h = facts["derivative_sympy"]
    rec["positive_own_node"] = check_own_node(case, lean=lean, artifact_dir=art / "posnode")
    rec["positive"] = check_B(case, phi, lean=lean, artifact_dir=art / "pos")
    hd = h.replace("_star", "")
    neg = f"({h}) - Expectation({hd})"
    rec["negative_text"] = neg
    rec["negative"] = check_B(case, neg, lean=lean, artifact_dir=art / "neg")
    rec["negative_h_alone"] = check_B(case, h, lean=lean, artifact_dir=art / "negh")
jdump(OUT / f"{case}.{'lean' if lean else 'nolean'}.json", rec)
def line(k):
    r = rec.get(k) or {}
    if not r: return k + ": -"
    rr = r.get("result") or {}
    return f"{k}: stage={r.get('stage')} outcome={r.get('outcome')} same={r.get('same_as_kernel_candidate')} verdict={rr.get('verdict')} num={rr.get('numerical_status')} tan={rr.get('tangent_membership')} lean={rr.get('formal_status')} {str(r.get('detail',''))[:200]}"
print(case, "lean" if lean else "nolean"); [print(" ", line(k)) for k in ("positive_own_node", "positive", "negative", "negative_h_alone")]
