# The four fixed target-derivative proof tasks (D01, E01, A09, A16)

For these four targets the system states the target-derivative theorem and an external prover (a person, an LLM
agent, another prover) supplies the proof. `autoeif proof-task emit` writes the frozen statement; `autoeif proof-task
check` accepts a `Proof.lean` only if everything outside the proof region is byte-identical to the statement and the Lean
kernel accepts the file under the repository's audit (restricted language, one compile, kernel replay, declared type
re-elaborated outside the file, axiom allow-list `propext`, `Classical.choice`, `Quot.sound`).

## Results

| task | target | accepted | scope | statement sha256 | proof sha256 |
|---|---|---|---|---|---|
| D01 | incremental propensity score intervention, mean (nonparametric) | yes | PROVED_BOUNDED_SCORE_PATH_CLASS | `16ad5b72ca3716e8...` | `378e8486ede4cad9...` |
| E01 | single-time modified treatment policy mean (nonparametric) | yes | PROVED_BOUNDED_SCORE_PATH_CLASS | `cade5a4641455394...` | `9be0c57b0cf6d606...` |
| A09 | quantile (estimating-equation threshold root), nonparametric | yes | PROVED_BOUNDED_SCORE_PATH_CLASS | `ba0734a78be8b695...` | `35c3261859bada7f...` |
| A16 | factorized model with a known mechanism, mean | yes | PROVED_BOUNDED_SCORE_PATH_CLASS_IN_MODEL | `45c5926fa0dfd15b...` | `7d3546de9810c34d...` |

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
