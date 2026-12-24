"""facts.py CASE [--lean]: lift (if needed), run the unchanged kernel once on the reference problem, and record
h (retained compiled derivative), phi (kernel candidate), the tangent description, and the candidate task.
Writes facts/<case>/{spec.json, facts.json, task.json | task_error.txt}.  One process per case.
Run from the repository root: PYTHONPATH=$PWD/src:$PWD:$PWD/experiments/module_replacement/c3 python experiments/module_replacement/c3/facts.py CASE [--lean]"""
import sys, json, time, traceback
import sympy as sp
from c3common import *

case = sys.argv[1]; lean = "--lean" in sys.argv
OUT = OUTR / "facts" / case
OUT.mkdir(parents=True, exist_ok=True)
rec = {"case": case, "lean": lean, "commit": os.environ.get("C3_COMMIT", "the frozen kernel")}
from autoeif.pipeline import run
from autoeif.spec import ProblemSpec
from autoeif.ir import to_sympy, serialize, raw_to_json
from autoeif.execution import candidate_task, _certified
if case in TYPED:
    spec = load_spec(case)
    sd = load_spec_dict(case)
else:
    sd, spec = lift_case(case)
    jdump(OUT / "spec.json", sd)
rec["spec_dict"] = sd
t0 = time.time()
res = run(spec, skip_formal=not lean, artifact_dir=str(OUT / ("artifact" if lean else "artifact_nolean")))
rec["seconds"] = time.time() - t0
rec["verdict"] = str(res.verdict); rec["certified"] = bool(_certified(res))
rec["route"] = res.route
rec["candidate_sha"] = res.candidate_sha; rec["derivative_sha"] = res.derivative_sha
rec["candidate_sympy"] = str(res.candidate_sympy) if res.candidate_sympy is not None else None
rec["candidate_ir"] = res.candidate_ir
rec["derivative_ir"] = res.derivative_ir
try:
    rec["derivative_sympy"] = str(to_sympy(res.derivative_node)) if res.derivative_node is not None else None
except Exception:
    rec["derivative_sympy_error"] = traceback.format_exc()[-600:]
rec["projected_from_ir"] = res.projected_from_ir
rec["projected"] = (res.contract_binding or {}).get("projected")
rec["warnings"] = [str(w) for w in res.warnings]
t = res.tangent
if t is not None:
    rec["tangent"] = {"status": t.status, "describe": t.describe, "is_full": t.is_full,
                      "membership": t.membership, "obligations": list(t.obligations or ())}
rec["numerical_status"] = getattr(res.numerical, "status", None) if res.numerical is not None else None
rec["numerical_continuous_status"] = getattr(res.numerical_continuous, "status", None) if res.numerical_continuous is not None else None
rec["formal_status"] = getattr(res.formal, "status", None) if res.formal is not None else None
sc = res.proof_scope
try:
    rec["proof_scope"] = sc.to_dict() if sc is not None else None
except Exception:
    rec["proof_scope"] = None
rec["candidate_withheld"] = res.candidate_withheld
try:
    task = candidate_task(res)
    rec["task_schema"] = task["schema"]; rec["task_sha256"] = str(task["task_sha256"])
    rec["registered_functions"] = [{k: r[k] for k in r if k != "definition"} | {"definition": r["definition"]}
                                   for r in task.get("registered_functions", [])]
    rec["kernel_phi_in_task_ir"] = task["candidate_ir"] is not None
    jdump(OUT / ("task.json" if lean else "task_nolean.json"), {k: (str(v) if k == "task_sha256" else v) for k, v in task.items()})
except Exception as e:
    rec["task_error"] = f"{type(e).__name__}: {e}"[:1500]
    rec["task_traceback"] = traceback.format_exc()[-2500:]
jdump(OUT / ("facts.json" if lean else "facts_nolean.json"), rec)
print(json.dumps({k: rec.get(k) for k in ("case", "verdict", "certified", "route", "seconds", "candidate_sha", "task_schema", "task_sha256", "kernel_phi_in_task_ir", "task_error")}, default=str))
