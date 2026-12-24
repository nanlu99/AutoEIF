"""Run the unchanged kernel (autoeif.pipeline.run, real Lean) on ONE typed spec and record the outcome.

usage: python -m experiments.module_replacement.d_kernel_run SPEC.json OUT_DIR   (needs Lean; heavy: run on a compute node)
Idempotent: an OUT_DIR that already holds a complete summary.json is left alone.
"""
import json
import sys
import time
import traceback
from pathlib import Path

def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    spec_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    summ = out / "summary.json"
    if summ.exists():
        try:
            if json.loads(summ.read_text()).get("complete"):
                print("already done", out); return
        except Exception:  # noqa: BLE001
            pass

    rec = {"spec_file": str(spec_path), "complete": False}
    try:
        from autoeif.pipeline import run
        from autoeif.spec import ProblemSpec
        from autoeif.execution import _certified
        d = json.loads(spec_path.read_text())
        rec["spec"] = d
        spec = ProblemSpec.from_dict(d)
        spec.validate()
        t0 = time.time()
        res = run(spec, skip_formal=False, artifact_dir=out / "artifact")
        rec["seconds"] = time.time() - t0
        rec["verdict"] = str(res.verdict)
        rec["certified"] = bool(_certified(res))
        rec["route"] = res.route
        rec["candidate_sha"] = res.candidate_sha
        rec["derivative_sha"] = res.derivative_sha
        rec["candidate_sympy"] = str(res.candidate_sympy) if res.candidate_sympy is not None else None
        rec["candidate_latex"] = res.candidate_latex
        rec["candidate_withheld"] = res.candidate_withheld
        rec["eif_established"] = res.eif_established
        rec["error"] = res.error
        rec["route_unsupported_reason"] = res.route_unsupported_reason
        rec["formal_not_completed_reason"] = res.formal_not_completed_reason
        rec["target_obstruction"] = res.target_obstruction
        rec["warnings"] = [str(w) for w in (res.warnings or [])][:20]
        f = res.formal
        if f is not None:
            rec["formal"] = {k: getattr(f, k, None) for k in ("theorem", "status", "type_checked", "candidate_bound",
                                                              "derivative_bound", "reason", "axioms")}
        sc = res.proof_scope
        if sc is not None:
            try:
                rec["scope"] = sc.to_dict()
            except Exception:  # noqa: BLE001
                rec["scope"] = repr(sc)
        try:
            from autoeif.report import to_markdown
            (out / "report.md").write_text(to_markdown(res))
        except Exception:  # noqa: BLE001
            rec["report_error"] = traceback.format_exc()[-2000:]
        rec["complete"] = True
    except Exception as exc:  # noqa: BLE001
        rec["exception"] = traceback.format_exc()[-6000:]
        rec["exception_type"] = type(exc).__name__
        rec["complete"] = True   # a deterministic refusal/exception is an outcome, not a retry
    summ.write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: rec.get(k) for k in ("verdict", "certified", "route", "candidate_sha", "exception_type")}))


if __name__ == "__main__":
    main()
