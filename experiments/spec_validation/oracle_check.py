"""Oracle acceptance test: model "oracle" (perfect replies from M1's own ground truth) must reproduce arm E.
usage: python -m experiments.spec_validation.oracle_check TRUTH.json ARM_E_RUNS_DIR     (ARM_E_RUNS_DIR/<case>/summary.json)
valid   -> stage run, verdict/certified/candidate_sha identical to the arm-E run of the reference spec on the release system;
invalid -> stage rejected (nothing delivered).   Exit 1 on any difference."""
import json
import sys
from pathlib import Path

from .common import WORK

truth = json.load(open(sys.argv[1])); E = Path(sys.argv[2])
bad, nval, ninv, ncert = [], 0, 0, 0
base = {}
for i, t in sorted(truth.items()):
    r = json.load(open(WORK / "results" / "oracle" / i / "rep0.json"))
    if t["cls"] == "constructed_m1_accepted":
        base[i] = {k: r.get(k) for k in ("verdict", "certified", "candidate_sha", "stage")}
        continue
    if t["decision"] == "accept":
        nval += 1
        e = json.load(open(E / t["case"] / "summary.json"))
        base[i] = {k: r.get(k) for k in ("verdict", "certified", "candidate_sha", "stage")}
        same = (r["stage"] == "run" and r.get("verdict") == e.get("verdict") and r.get("certified") == e.get("certified")
                and r.get("candidate_sha") == e.get("candidate_sha") and not r.get("skipped"))
        ncert += bool(r.get("certified"))
        if not same:
            bad.append((i, r["stage"], r.get("verdict"), e.get("verdict"), r.get("skipped")))
    else:
        ninv += 1
        if r["stage"] != "rejected":
            bad.append((i, r["stage"], "expected rejected"))
json.dump(base, open(WORK.parent / "baseline.json", "w"), indent=1)
print(f"oracle: {nval} valid (certified {ncert}), {ninv} invalid; differences: {len(bad)}")
for b in bad:
    print("DIFF", b)
sys.exit(1 if bad else 0)
