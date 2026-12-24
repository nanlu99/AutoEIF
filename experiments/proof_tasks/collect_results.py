"""Rebuild results.csv and README.md of this directory from <case>/check.json.

usage (repository root): python experiments/proof_tasks/collect_results.py [--check]
Each <case>/ holds spec.json, Statement.lean (emitted by `autoeif proof-task emit`), statement.sha256, Proof.lean and
check.json (the `autoeif proof-task check --json` output for that proof). The script re-hashes the files and fails if
check.json does not describe the shipped Proof.lean; it does not run Lean (see README.md for the check command).
With --check it writes nothing and exits 1 if results.csv or README.md differ from what it would write.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = {
    "D01": "incremental propensity score intervention, mean (nonparametric)",
    "E01": "single-time modified treatment policy mean (nonparametric)",
    "A09": "quantile (estimating-equation threshold root), nonparametric",
    "A16": "factorized model with a known mechanism, mean",
}

README = """# The four fixed target-derivative proof tasks (D01, E01, A09, A16)

For these four targets the system states the target-derivative theorem and an external prover (a person, an LLM
agent, another prover) supplies the proof. `autoeif proof-task emit` writes the frozen statement; `autoeif proof-task
check` accepts a `Proof.lean` only if everything outside the proof region is byte-identical to the statement and the Lean
kernel accepts the file under the repository's audit (restricted language, one compile, kernel replay, declared type
re-elaborated outside the file, axiom allow-list `propext`, `Classical.choice`, `Quot.sound`).

## Results

{table}

`scope` is the proof scope the checker records: `PROVED_BOUNDED_SCORE_PATH_CLASS` (nonparametric model; bounded-score
affine paths dP_t = (1 + t g) dP) or `PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL` (restricted model; the paths that stay
inside the declared model; maximality of that path class is not proved, so
`autoeif derive-report --require-end-to-end` accepts this scope only with `--accept-in-model-path-class`).

The statement hash is the sha256 of `<task>/Statement.lean`, the file that `autoeif proof-task emit --spec spec.json`
writes with this release. It is determined by the specification, the statement template of the task's kind
(`src/autoeif/proof_task/templates/` and `src/autoeif/proof_task/statements.py`), the default certificate the pipeline
generates for the specification and the preludes inlined from `lean/proofs/`; a change to any of them changes the
hash.

## Files of each task directory

`spec.json` (the specification), `Statement.lean` and `statement.sha256` (the emitted frozen statement: sha256 of the
part before the proof region, of the part after it and of the file), `Proof.lean` (the proof file: the frozen text with
the proof region filled in), `check.json` (output of `autoeif proof-task check --json`).

## Reproduce

```bash
cd experiments/proof_tasks/<task>
autoeif proof-task emit --spec spec.json --out-dir task          # task/Statement.lean must equal Statement.lean
autoeif proof-task check --spec spec.json --task task --proof Proof.lean --json
```

Each check compiles with Lean (several minutes, about 7 GB of memory) with the pinned toolchain (see
`docs/reproduction.md`). The check exits 0 when the proof is accepted, 1 when it is not accepted and 3 when nothing
was decided (Lean toolchain missing, timeout, no sandbox).
`python experiments/proof_tasks/collect_results.py` rebuilds `results.csv` and this file from the shipped
files (`--check` compares only).

## Archived runs

[`runs/`](runs/README.md) holds the eight runs through the proof interface (two per task, Claude Sonnet agents) and the
four proofs of the feasibility test adapted to the interface statement: each proof region placed in the statement
emitted here, the `check.json` that `autoeif proof-task check` writes for it (all 12 accepted), the prover logs and the
feasibility `check.sh`. The `Proof.lean` of each task directory here is the proof of run 1 of that task
(`runs/<task>/rep1/Proof.lean`, byte-identical).
"""


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict:
    """``{file name: text}`` of the two generated files."""
    rows = []
    for task in TASKS:
        d = HERE / task
        chk = json.loads((d / "check.json").read_text(encoding="utf-8"))
        proof_sha = sha(d / "Proof.lean")
        if chk["proof_sha256"] != proof_sha:
            raise SystemExit(f"{task}: check.json describes another proof file")
        stmt_sha = sha(d / "Statement.lean")
        if stmt_sha not in (d / "statement.sha256").read_text(encoding="utf-8"):
            raise SystemExit(f"{task}: statement.sha256 does not list the statement hash")
        rows.append({
            "task": task, "target": TASKS[task], "accepted": "yes" if chk["accepted"] else "no", "scope": chk["scope"],
            "axioms": ", ".join(chk["axioms"]), "statement_sha256": stmt_sha, "proof_sha256": proof_sha,
            "task_sha256": chk["task_sha256"],
        })
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    lines = ["| task | target | accepted | scope | statement sha256 | proof sha256 |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['task']} | {r['target']} | {r['accepted']} | {r['scope']} | `{r['statement_sha256'][:16]}...` | "
                     f"`{r['proof_sha256'][:16]}...` |")
    return {"results.csv": buf.getvalue(), "README.md": README.format(table="\n".join(lines))}


def main(argv: list[str]) -> int:
    files = build()
    if "--check" in argv:
        stale = [name for name, text in files.items() if (HERE / name).read_text(encoding="utf-8") != text]
        for name in stale:
            print(f"DIFF {name}")
        if not stale:
            print("ok results.csv README.md")
        return 1 if stale else 0
    for name, text in files.items():
        (HERE / name).write_text(text, encoding="utf-8", newline="")
    print(f"wrote {', '.join(files)} ({len(TASKS)} tasks)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
