"""Verify the archived proof runs of the four fixed tasks and rebuild runs.csv and statement-diffs/ from the shipped files.

usage (repository root): python experiments/proof_tasks/runs/collect_runs.py [--check]

Twelve proofs: for each task (D01, E01, A09, A16), the two runs through the proof interface (rep1, rep2) and the
feasibility proof adapted to the interface statement (feasibility-bridged). Each <task>/<run>/Proof.lean is the
statement that `autoeif proof-task emit` writes (../<task>/Statement.lean) with the prover-written proof region filled
in, and <task>/<run>/check.json is the `autoeif proof-task check --json` output for that file. <task>/Statement.lean is
the statement the prover was given.

The script checks, for every proof: Proof.lean is the emitted statement outside its proof region (the prefix and
suffix hashes of ../<task>/statement.sha256); the region, placed into the statement the prover was given, reproduces
the submitted file (submitted_proof_sha256 in runs.csv); check.json describes Proof.lean. It then rebuilds runs.csv
(the recorded columns are kept, the others are recomputed from the files) and, per task, the unified diff (one line
of context) from the statement the prover was given to the emitted statement. It does not run Lean. With --check it
only compares runs.csv and the diffs with the shipped files.
"""
from __future__ import annotations

import csv
import difflib
import hashlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = ["D01", "E01", "A09", "A16"]
RUNS = ["rep1", "rep2", "feasibility-bridged"]
RECORDED = ["run", "case", "kind", "replicate", "prover", "submitted_statement_sha256", "submitted_proof_sha256",
            "submitted_task_sha256", "submitted_result", "official_check_jobs", "dev_lean_jobs", "dev_jobs_failed",
            "minutes_reported", "minutes_file_time_span"]
DERIVED = ["proof_region_sha256", "proof_region_lines", "statement_sha256", "proof_sha256", "task_sha256", "accepted",
           "stage", "scope", "axioms", "proof_file"]
FIELDS = RECORDED[:5] + DERIVED[:2] + RECORDED[5:] + DERIVED[2:]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hashes(path: Path) -> dict:
    """``{"prefix": ..., "suffix": ..., "Statement.lean": ...}`` of a statement.sha256 file."""
    return {name: digest for digest, name in (ln.split() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())}


def frozen_parts(statement: bytes, digests: dict, proof: bytes) -> tuple[bytes, bytes]:
    """The prefix and suffix of ``statement`` whose sha256 are listed in ``digests`` and with which ``proof`` starts and
    ends; the proof region is what lies between them."""
    if sha(statement) != digests["Statement.lean"]:
        raise SystemExit("statement.sha256 does not list the hash of the statement")
    common = 0
    while common < min(len(statement), len(proof)) and statement[common] == proof[common]:
        common += 1
    h = hashlib.sha256()
    start = None
    for i in range(common + 1):
        if h.copy().hexdigest() == digests["prefix"]:
            start = i
            break
        if i < common:
            h.update(statement[i:i + 1])
    tail = 0
    while tail < min(len(statement), len(proof)) - (start or 0) and statement[-1 - tail] == proof[-1 - tail]:
        tail += 1
    for end in range(len(statement) - tail, len(statement) + 1):
        if start is not None and end >= start and sha(statement[end:]) == digests["suffix"]:
            return statement[:start], statement[end:]
    raise SystemExit("the proof file is not the statement outside its proof region")


def build() -> list[dict]:
    recorded = {r["run"]: r for r in csv.DictReader((HERE / "runs.csv").open(newline="", encoding="utf-8"))}
    rows = []
    for task in TASKS:
        given = (HERE / task / "Statement.lean").read_bytes()
        given_digests = hashes(HERE / task / "statement.sha256")
        emitted = (HERE.parent / task / "Statement.lean").read_bytes()
        emitted_digests = hashes(HERE.parent / task / "statement.sha256")
        for sub in RUNS:
            name = f"{task}-{sub}"
            d = HERE / task / sub
            proof = (d / "Proof.lean").read_bytes()
            prefix, suffix = frozen_parts(emitted, emitted_digests, proof)
            region = proof[len(prefix):len(proof) - len(suffix)]
            rec = recorded[name]
            if rec["submitted_statement_sha256"] != sha(given):
                raise SystemExit(f"{name}: runs.csv names another statement given to the prover")
            gprefix, gsuffix = frozen_parts(given, given_digests, given)
            if sha(gprefix + region + gsuffix) != rec["submitted_proof_sha256"]:
                raise SystemExit(f"{name}: the proof region does not reproduce the submitted proof file")
            chk = json.loads((d / "check.json").read_text(encoding="utf-8"))
            if chk["proof_sha256"] != sha(proof):
                raise SystemExit(f"{name}: check.json describes another proof file")
            row = {k: rec[k] for k in RECORDED}
            row.update({
                "proof_region_sha256": sha(region), "proof_region_lines": str(region.count(b"\n")),
                "statement_sha256": sha(emitted), "proof_sha256": sha(proof), "task_sha256": chk["task_sha256"],
                "accepted": "yes" if chk["accepted"] else "no", "stage": chk["stage"], "scope": chk["scope"],
                "axioms": ", ".join(chk["axioms"]), "proof_file": f"{task}/{sub}/Proof.lean",
            })
            rows.append({k: row[k] for k in FIELDS})
    return rows


def statement_diff(task: str) -> str:
    """Unified diff from the statement the prover was given to the statement in ``../<task>/`` (empty if equal)."""
    old = (HERE / task / "Statement.lean").read_text(encoding="utf-8").splitlines(keepends=True)
    new = (HERE.parent / task / "Statement.lean").read_text(encoding="utf-8").splitlines(keepends=True)
    return "".join(difflib.unified_diff(old, new, f"runs/{task}/Statement.lean (statement given to the prover)",
                                        f"{task}/Statement.lean (emitted by `autoeif proof-task emit`)", n=1))


def main(argv: list[str]) -> int:
    rows = build()
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    files = {"runs.csv": buf.getvalue()}
    files.update({f"statement-diffs/{t}.diff": statement_diff(t) for t in TASKS})
    if "--check" in argv:
        stale = [name for name, text in files.items() if (HERE / name).read_text(encoding="utf-8") != text]
        for name in stale:
            print(f"DIFF {name}")
        if not stale:
            print(f"ok runs.csv ({len(rows)} proofs), statement-diffs/ ({len(TASKS)} tasks)")
        return 1 if stale else 0
    for name, text in files.items():
        (HERE / name).write_text(text, encoding="utf-8", newline="")
    print(f"wrote runs.csv ({len(rows)} proofs) and statement-diffs/ ({len(TASKS)} tasks)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
