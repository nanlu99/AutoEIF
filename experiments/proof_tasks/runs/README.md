# Archived proof runs of the four fixed tasks

Proofs of the four fixed tasks D01, E01, A09 and A16 written by Claude Sonnet agents with Lean compile feedback: two runs
per task through the proof interface (`autoeif proof-task emit`, a prover, `autoeif proof-task check`), each accepted at
its first official submission, and per task the proof of the feasibility test adapted to the interface statement.

## Proof files and checks

Each `<task>/<run>/Proof.lean` is the statement that `autoeif proof-task emit` writes (`../<task>/Statement.lean`) with
the prover's proof region filled in. `<task>/<run>/check.json` is the output of `autoeif proof-task check --json` for that
file: all 12 proofs are accepted, with scope `PROVED_BOUNDED_SCORE_PATH_CLASS` (A16: `..._IN_MODEL`) and the axiom list
`propext`, `Classical.choice`, `Quot.sound`. The proof of run 1 of each task is also the proof in `../<task>/`
(byte-identical).

`<task>/Statement.lean` is the statement the prover was given. It differs from the emitted statement only outside the
proof region (`statement-diffs/<task>.diff`). The proof region of each `Proof.lean` is the region the prover submitted,
byte for byte: placed into the statement the prover was given, it reproduces the submitted proof file
(`submitted_proof_sha256` in `runs.csv`).

## Files

| path | content |
|---|---|
| `runs.csv` | one row per proof (12): run, kind (interface run or feasibility proof), replicate, prover, sha256 and line count of the proof region; the statement given to the prover, the submitted proof file and its task (sha256), the result at submission, the number of official checks and of development compilations (and how many of them failed), the minutes the prover reported and the time span of its files; the emitted statement, the proof file, the task (sha256) and the result of `autoeif proof-task check` (accepted, stage, scope, axioms) |
| `<task>/Statement.lean`, `statement.sha256` | the statement given to the prover (sha256 of the part before the proof region, of the part after it and of the file) |
| `<task>/rep1/`, `<task>/rep2/` | `Proof.lean`, `check.json`, `LOG.md` (the prover's own log, verbatim) |
| `<task>/feasibility-bridged/` | `Proof.lean` and `check.json` of the feasibility proof adapted to the interface statement |
| `<task>/feasibility/` | the feasibility test: the prover `LOG.md` (A16: three provers and the assembly) and `checker/`: the archived checking script `check.sh` of that test, the helper files that hold its checking logic (`check.py`, `frozen/`, `Audit.lean`, `tools/*.py`) and its accepted check output (`accepted-check-output.txt` or `accepted-check-run/`). `check.sh` checks the frozen feasibility statement, compilation without placeholders, axiom dependencies and kernel replay. The scripts are a record and do not run from this directory: they also call Lean and Slurm wrapper scripts (for example `tools/lean.sh`, `tools/submit.sh`, `lean_slurm.sh`) and the hand-written feasibility statement of that test (`Statement.lean`, `statement.sha256`), which are not part of the repository. Their Slurm partition is written `YOUR_PARTITION`. The D01 `check.sh` runs `tools/AuditDriver.lean`, the repository's audit driver `lean/audit/AuditDriver.lean`, and pins its sha256 (`6e16e5ec2d7f2e6d...`). The feasibility proofs are re-checked through the proof interface: `autoeif proof-task check` wrote `<task>/feasibility-bridged/check.json` (see "Re-check") |
| `statement-diffs/` | unified diffs (one line of context) from the statement given to the prover to the statement in `../<task>/`; rebuilt by `collect_runs.py` |
| `collect_runs.py` | checks that every `Proof.lean` is the emitted statement outside its proof region, that the region reproduces the submitted proof file and that `check.json` describes `Proof.lean`; rebuilds `runs.csv` (recorded columns kept, the others recomputed from the files) and `statement-diffs/` (`--check` compares only); runs no Lean |

The `Proof.lean` files carry no machine-specific paths. In the logs and the accepted check outputs, file paths are replaced by `<path>` and host names by `<node>`. The logs are the provers' own notes, verbatim; the job ids and scratch files they name (for example `logs/v1.log`, `start.txt`) are not shipped.

## Re-check

```bash
python experiments/proof_tasks/runs/collect_runs.py --check
cd experiments/proof_tasks/<task>
autoeif proof-task emit --spec spec.json --out-dir task
autoeif proof-task check --spec spec.json --task task --proof ../runs/<task>/<run>/Proof.lean --json
```

The check exits 0 when the proof is accepted, 1 when it is not accepted and 3 when nothing was decided (Lean toolchain missing, timeout, no sandbox). Each check compiles with Lean (several minutes, about 7 GB of memory) with
the pinned toolchain (see `docs/reproduction.md`).
