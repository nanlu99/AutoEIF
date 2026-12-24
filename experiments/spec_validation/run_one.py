"""Run ONE collected reply (model, input, rep) through the hooked pipeline: M1 replaced by the LLM's "normalized" dict,
M2-M5 unchanged on the release system, real Lean.   Must run with the HOOKED kernel on PYTHONPATH (see make_hooked_kernel.sh) via sbatch.

usage: python -m experiments.spec_validation.run_one MODEL INPUT_ID REP [--no-kernel]
       python -m experiments.spec_validation.run_one --list FILE [--no-kernel]        (FILE: one "MODEL INPUT_ID REP" per line)
Reads  the collector record RAW/<model>/<input_id>.rep<REP>.json (field "content") or REPLIES/<model>/<input_id>/rep<REP>.txt ; writes WORK/results/<model>/<input_id>/rep<REP>.json (the one result per attempt).
Kernel runs are shared by identical normalized dicts: WORK/kernel/specs/<key>.json, WORK/kernel/runs/<key>/summary.json.
Resumable: a complete result is left alone; --no-kernel only fills in results whose kernel run already exists
(status "pending_kernel" otherwise).
stage: parse_fail | rejected | construct_fail (normalized dict cannot be parsed structurally) | run (kernel ran; crash recorded in
the kernel summary) | pending_kernel."""
from __future__ import annotations

import json
import sys
import time
import traceback

from .common import WORK, key_of, read_reply
from .parse_reply import parse_reply


def kernel_summary_path(key):
    return WORK / "kernel" / "runs" / key / "summary.json"


def load(p):
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None


def run_kernel(normalized: dict, key: str) -> dict:
    """The hooked pipeline on a normalized dict.  Idempotent per key."""
    from .hook import m1_off
    out = WORK / "kernel" / "runs" / key
    out.mkdir(parents=True, exist_ok=True)
    sp = WORK / "kernel" / "specs" / f"{key}.json"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(normalized, indent=1, sort_keys=True))
    summ = out / "summary.json"
    old = load(summ)
    if old and old.get("complete"):
        return old
    rec = {"key": key, "complete": False, "stage": "construct", "skipped": [], "spec": normalized}
    try:
        from autoeif.execution import _certified
        from autoeif.pipeline import run
        from autoeif.spec import ProblemSpec, SpecError
        from .common import canonical_dict
        with m1_off() as hook:
            try:
                spec = ProblemSpec.from_dict(normalized)
            except SpecError as exc:
                rec["construct_error"] = str(exc)[:600]
                rec["exception_type"] = "SpecError(structural)"
                rec["skipped"] = [list(x) for x in hook.skipped]
                raise
            except Exception:
                rec["skipped"] = [list(x) for x in hook.skipped]
                raise
            try:
                rec["recanon"] = canonical_dict(spec)       # what M1's parser makes of the LLM's dict
            except Exception as exc:  # noqa: BLE001
                rec["recanon_error"] = f"{type(exc).__name__}: {exc}"[:300]
            rec["stage"] = "run"
            t0 = time.time()
            try:
                res = run(spec, skip_formal=False, artifact_dir=out / "artifact")
            finally:
                rec["skipped"] = [list(x) for x in hook.skipped]
        rec["seconds"] = time.time() - t0
        rec["verdict"] = str(res.verdict)
        rec["certified"] = bool(_certified(res))
        for k in ("route", "candidate_sha", "derivative_sha", "candidate_latex", "candidate_withheld", "eif_established", "error",
                  "route_unsupported_reason", "formal_not_completed_reason", "target_obstruction"):
            rec[k] = getattr(res, k, None)
        rec["candidate_sympy"] = str(res.candidate_sympy) if res.candidate_sympy is not None else None
        rec["warnings"] = [str(w) for w in (res.warnings or [])][:20]
        f = res.formal
        if f is not None:
            rec["formal"] = {k: getattr(f, k, None) for k in ("theorem", "status", "type_checked", "candidate_bound",
                                                              "derivative_bound", "reason", "axioms")}
    except Exception as exc:  # noqa: BLE001
        rec.setdefault("exception_type", type(exc).__name__)
        rec["exception"] = traceback.format_exc()[-6000:]
    rec["complete"] = True      # a deterministic refusal / crash is an outcome, not a retry
    summ.write_text(json.dumps(rec, indent=1, default=str))
    return rec


def attempt(model, input_id, rep, kernel=True):
    res_p = WORK / "results" / model / input_id / f"rep{rep}.json"
    old = load(res_p)
    if old and old.get("complete"):
        return old
    text, why = read_reply(model, input_id, rep)
    r = {"model": model, "input": input_id, "rep": int(rep), "complete": False}
    if text is None:
        r.update(stage="parse_fail", parse_error=why, decision=None, key=None)
    else:
        p = parse_reply(text)
        r.update(parse_status=p["status"], parse_error=p["error"], decision=p["decision"], reason=p["reason"], key=None)
        if p["status"] != "ok":
            r["stage"] = "parse_fail"
        elif p["decision"] == "reject":
            r["stage"] = "rejected"
        else:
            norm = p["normalized"]
            key = key_of(norm)
            r["key"] = key
            r["normalized"] = norm
            ks = load(kernel_summary_path(key))
            if (not ks or not ks.get("complete")) and kernel:
                ks = run_kernel(norm, key)
            if not ks or not ks.get("complete"):
                r["stage"] = "pending_kernel"
            else:
                r["stage"] = "construct_fail" if ks.get("stage") == "construct" else "run"
                r["verdict"], r["certified"] = ks.get("verdict"), ks.get("certified")
                r["candidate_sha"] = ks.get("candidate_sha")
                r["skipped"] = [x[0] for x in ks.get("skipped", [])]
                r["exception_type"] = ks.get("exception_type")
    r["complete"] = r["stage"] != "pending_kernel"
    res_p.parent.mkdir(parents=True, exist_ok=True)
    res_p.write_text(json.dumps(r, indent=1, default=str))
    return r


def main():
    a = sys.argv[1:]
    kernel = "--no-kernel" not in a
    a = [x for x in a if x != "--no-kernel"]
    if a and a[0] == "--list":
        items = [tuple(l.split()) for l in open(a[1]).read().splitlines() if l.strip()]
    elif len(a) == 3:
        items = [tuple(a)]
    else:
        sys.exit(__doc__)
    for m, i, k in items:
        r = attempt(m, i, k, kernel)
        print(m, i, k, r["stage"], r.get("verdict"), flush=True)


if __name__ == "__main__":
    main()
