"""Rebuild controls_summary.csv from the five `<case>.lean.json` records of this directory.

usage (repository root): python experiments/module_replacement/c3/controls/controls_table.py [--check]

One row per case and control. Controls: `positive` (the system's own final candidate submitted through the candidate interface of the
case), `positive_own_node` (Markov-form cases only: the kernel's own candidate node checked directly), `negative` (the unprojected
h - E[h]) and `negative_h_alone` (h without centring). `outcome` and `stage` are those of the candidate interface (`certified`, or the first
stage that stopped the candidate: `tangent` or `lean`). The script also checks that every `formal_artifact_path` is a relative path to an
existing file of `artifacts/`. `same_candidate_as_kernel` is filled for the candidate-proposal cases (A15, A16) only, where the record stores the kernel's candidate hash. No model, no kernel run, no Lean; standard library only. `--check` compares the table with the shipped file.
"""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = ["A15_score_span_mean", "A16_factorized_known_propensity", "F02_finite_h2_mdp", "F03_finite_h3_mdp", "F04_infinite_discounted"]
CONTROLS = ["positive", "positive_own_node", "negative", "negative_h_alone"]
FIELDS = ["case", "path", "control", "outcome", "stage", "verdict", "tangent_membership", "formal_status", "same_candidate_as_kernel", "artifact"]


def _artifacts(node, found):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "formal_artifact_path" and v:
                found.append(v)
            else:
                _artifacts(v, found)
    elif isinstance(node, list):
        for v in node:
            _artifacts(v, found)


def build() -> list[dict]:
    rows = []
    for case in CASES:
        rec = json.loads((HERE / f"{case}.lean.json").read_text(encoding="utf-8"))
        found: list[str] = []
        _artifacts(rec, found)
        for rel in found:
            if rel.startswith("/") or ".." in Path(rel).parts or not (HERE / rel).is_file():
                raise SystemExit(f"{case}: artifact path {rel!r} is not a relative path to a shipped file")
        for ctl in CONTROLS:
            r = rec.get(ctl)
            if not r:
                continue
            res = r.get("result") or {}
            rows.append({
                "case": case, "path": rec["path"], "control": ctl, "outcome": r.get("outcome", ""), "stage": r.get("stage", ""),
                "verdict": res.get("verdict", ""), "tangent_membership": res.get("tangent_membership", ""),
                "formal_status": res.get("formal_status", ""),
                "same_candidate_as_kernel": (res.get("candidate_sha") == rec["kernel_phi_sha"]) if res.get("candidate_sha") and rec.get("kernel_phi_sha") else "",
                "artifact": res.get("formal_artifact_path", ""),
            })
    return rows


def main(argv: list[str]) -> int:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(build())
    out = HERE / "controls_summary.csv"
    if "--check" in argv:
        if out.read_text(encoding="utf-8") != buf.getvalue():
            print("DIFF controls_summary.csv")
            return 1
        print("ok controls_summary.csv")
        return 0
    out.write_text(buf.getvalue(), encoding="utf-8", newline="")
    print("wrote controls_summary.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
