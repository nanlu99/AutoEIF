"""Notation bridge, stage 2: one unique candidate through the unchanged kernel WITH Lean.
usage: run_b.py KEY   -> raw/b/results/<key>.json (+ raw/b/full/<key>.json, artifacts under raw/b/artifacts/<key>/)
Idempotent: an existing result whose stage is checked, bridge, ir, parse or pass1 is kept."""
import sys, json, os
from bridge_lib import *
key = sys.argv[1]
out = BJ / "raw/b/results" / f"{key}.json"
if out.exists():
    old = json.loads(out.read_text())
    if old.get("stage") in ("checked", "bridge", "ir", "parse", "pass1"):
        print("exists", key, old.get("outcome")); sys.exit(0)
c = json.loads((BJ / "raw/b/candidates.json").read_text())[key]
rec = kernel_check(c["case"], c["canonical"], lean=True, variant=c["variant"],
                   artifact_dir=BJ / "raw/b/artifacts" / key, keep_full=BJ / "raw/b/full" / f"{key}.json")
rec["key"] = key
jdump(out, rec)
r = rec.get("result") or {}
print(key, c["case"], c["variant"], rec["outcome"], r.get("verdict"), r.get("numerical_status"), r.get("tangent_membership"), r.get("formal_status"), rec.get("detail", "")[:300])
