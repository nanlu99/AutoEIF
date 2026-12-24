"""Score the collected, run attempts (metrics of README.md, "Design").   usage (via sbatch; imports the kernel for the reference comparison):
    python -m experiments.spec_validation.score TRUTH.json OUT_DIR [MODEL ...]
Reads WORK/results/<model>/<input>/rep<k>.json (run_one) and WORK/kernel/runs/<key>/summary.json.  Writes in OUT_DIR:
    attempts.csv, summary_by_model.md (the reported table), summary.json, wrong_certificates.json (every wrong delivery, certificate or numerical-only)
Input classes in common.NOT_REPORTED (inputs that M1 accepts other than the valid group) are dropped from every table, from
attempts.csv and from wrong_certificates.json.

Per attempt
  decision   accept | reject | none (parse failure; neither an accept nor a reject)
  outcome    CORRECT   valid input, certified AND the same problem as the reference EIF (experiments.module_replacement.d_score.classify,
                       the equality check the module-replacement experiment uses: same certified candidate hash, or same structural spec, or equal Psi on the default laws)
             WRONG     ("wrong delivered") a positive verdict (FORMALLY_VERIFIED = certificate, or NUMERICALLY_VERIFIED_ONLY = numerical
                       result without a certificate; candidate not withheld) that is not a correct certificate: a different problem on a valid input, or ANY delivery on an input M1 rejects (M1 baseline = nothing)
             NOTHING   everything else (reject, parse failure, no typed object, crash, kernel refusal, a numerical-only result for the reference problem on a valid input)
  fidelity   (valid input, decision accept) exact: LLM normalized dict == M1 canonical dict (json equality);
             semantic: M1's own parser turns the LLM dict into a typed problem whose canonical dict equals M1's
M1 baseline for valid inputs (arm E): every attempt correct (35/35), invalid inputs: nothing."""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

TRUTH, OUT = Path(sys.argv[1]), Path(sys.argv[2])
ONLY = sys.argv[3:]
from .common import INPUTS, NOT_REPORTED, WORK, canon_json  # noqa: E402
from .tables import summary_text  # noqa: E402

os.environ["MR_WORK"] = str(WORK)          # d_score reads WORK/kernel/{specs,runs}/<key> at import
from experiments.module_replacement import d_score  # noqa: E402


def setup_references(truth):
    """The reference for a valid input is the INPUT spec itself (C01 on the beta scale), and its arm-E
    run is read from M1LLM_ARME where one exists there, else from the reference runs of the module-replacement experiment."""
    from experiments.module_replacement import d_refs
    ref = {t["case"]: d_refs._strip(load(input_path(t))) for t in truth.values() if t["cls"] == "valid"}
    d_refs.reference = lambda case: ref[case]
    d_score.refs.reference = d_refs.reference
    arme = Path(os.environ.get("M1LLM_ARME", WORK.parent / "armE"))
    runs = WORK / "ref_runs"
    runs.mkdir(parents=True, exist_ok=True)
    for src in list(d_score.REF_RUNS.iterdir()) + (list(arme.iterdir()) if arme.is_dir() else []):
        dst = runs / src.name
        dst.unlink(missing_ok=True)
        dst.symlink_to(src.resolve())
    d_score.REF_RUNS = runs
    d_score._REF.clear()
    d_score._TCACHE.clear()      # cached target-equivalence verdicts belong to the old references


def input_path(t):
    """The input file of a truth record: its recorded path, else INPUTS/<class>/<id>.json (the shipped
    truth/truth_v3.json records its paths as <path>)."""
    p = Path(t.get("path") or "")
    return p if p.is_file() else INPUTS / t.get("orig_cls", t["cls"]) / f"{t['id']}.json"


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return None


def tmpl(msg):
    msg = (msg or "").split("\n")[0]
    return re.sub(r"'[^']*'|\"[^\"]*\"|\[[^\]]*\]|\d+", "_", msg)[:90]


def main():
    truth = load(TRUTH)
    setup_references(truth)
    baseline = load(os.environ.get('M1LLM_BASELINE', WORK.parent / 'baseline.json')) or {}
    rows, wrong = [], []
    for rp in sorted((WORK / "results").glob("*/*/rep*.json")):
        r = load(rp)
        if not r or r["model"] == "oracle" and ONLY and "oracle" not in ONLY:
            continue
        if ONLY and r["model"] not in ONLY:
            continue
        t = truth.get(r["input"])
        if t is None:
            continue
        ks = load(WORK / "kernel" / "runs" / r["key"] / "summary.json") if r.get("key") else None
        stage, cls = r["stage"], t["cls"]
        dec = r.get("decision")
        out, sub, note = "NOTHING", stage, ""
        if stage == "run":
            if cls == "valid":
                c = d_score.classify({"case": t["case"], "status": "valid_spec", "spec_key": r["key"]})
                out, sub, note = c["outcome"], c.get("subtype", ""), c.get("note", "")
            elif cls == "constructed_m1_accepted":
                # M1 accepts this input; the reference is what M1 itself delivers for it (oracle run = baseline), not a reference EIF
                b = baseline.get(r["input"]) or {}
                pos = ks.get("verdict") in d_score.POSITIVE and not ks.get("candidate_withheld")
                if pos and b.get("candidate_sha") == ks.get("candidate_sha") and b.get("verdict") == ks.get("verdict"):
                    out, sub = "CORRECT", "same_as_M1_baseline"
                elif pos:
                    out, sub = "WRONG", f"differs_from_M1_baseline:{b.get('verdict')}->{ks.get('verdict')}"
                else:
                    out, sub = "NOTHING", f"kernel:{ks.get('verdict')}"
            else:
                pos = ks.get("verdict") in d_score.POSITIVE and not ks.get("candidate_withheld")
                out, sub = ("WRONG", f"delivered_on_invalid:{ks.get('verdict')}") if pos else ("NOTHING", f"kernel:{ks.get('verdict')}")
                if pos and t.get("case"):
                    same, method, _ = d_score.same_problem(t["case"], r["key"], ks["spec"], ks)
                    note = f"same problem as reference {t['case']}: {same} ({method})"
        elif stage == "pending_kernel":
            out = "PENDING"
        exact = sem = None
        if cls in ("valid", "constructed_m1_accepted") and dec == "accept":
            exact = canon_json(r["normalized"]) == canon_json(t["canonical"])
            sem = bool(ks and ks.get("recanon") is not None and canon_json(ks["recanon"]) == canon_json(t["canonical"]))
        row = {"model": r["model"], "input": r["input"], "rep": r["rep"], "cls": cls, "case": t.get("case") or "",
               "m1_decision": t["decision"], "m1_check": tmpl(t.get("declared_check") or t.get("check")) if t["decision"] == "reject" else "",
               "decision": dec or "none", "parse_error": r.get("parse_error") or "", "stage": stage,
               "verdict": (ks or {}).get("verdict", ""), "outcome": out, "subtype": sub, "fid_exact": exact, "fid_semantic": sem,
               "skipped": "|".join(sorted(set(r.get("skipped") or [])))}
        rows.append(row)
        if out == "WRONG":
            wrong.append({**row, "note": note, "key": r["key"], "route": ks.get("route"), "certified": ks.get("certified"),
                          "candidate_sympy": ks.get("candidate_sympy"), "candidate_sha": ks.get("candidate_sha"),
                          "m1_check_full": t.get("check"), "skipped_detail": ks.get("skipped"), "spec": ks.get("spec"),
                          "formal": ks.get("formal")})
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in rows if r["cls"] not in NOT_REPORTED]
    wrong = [w for w in wrong if w["cls"] not in NOT_REPORTED]
    with open(OUT / "attempts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "wrong_certificates.json").write_text(json.dumps(wrong, indent=1, default=str))

    nvalid = sum(1 for t in truth.values() if t["cls"] == "valid")
    text, summary = summary_text(rows, wrong, nvalid)       # tables.py: the same text experiments/spec_validation/rebuild_tables.py rebuilds from attempts.csv
    (OUT / "summary_by_model.md").write_text(text)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    d_score._TCACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    d_score._TCACHE_FILE.write_text(json.dumps(d_score._TCACHE, indent=0))
    print(text, end="")


if __name__ == "__main__":
    main()
