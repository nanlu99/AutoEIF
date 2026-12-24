# experiments/

Code and data of the language-model experiments reported in the evaluation: harnesses, frozen prompts, per-attempt
data, raw replies, scoring scripts and final tables. Nothing here calls a model unless you ask it to, and no key
ships; providers read keys from environment variables. The results tables of each experiment rebuild from the shipped
data without a model, a system run, Lean or a network.

This directory is not part of the source distribution; use a git clone to reproduce the experiments. The `*.sbatch`
files are generic Slurm examples with placeholder partition names (`YOUR_PARTITION`, `YOUR_GPU_PARTITION`): set the
partition, memory, time and environment for your site. System runs need
Lean and are heavy: run them as batch jobs, never on a login node.

Run every command from the repository root. The Python of the package environment is assumed (`pip install ".[dev]"`).

## Experiments

Each row is one experiment: its directory, the command that rebuilds its tables from the shipped data, the command
that reruns it, and the matching pages of the evaluation records in [`docs/evaluation/`](../docs/evaluation/README.md).

| Experiment | Directory (README) | Rebuild the tables from the shipped data | Rerun (needs a provider and, for most, Lean) | Evaluation records |
|---|---|---|---|---|
| Specification validation: a model replaces the validation and normalization module M1 when the input is a specification | [`spec_validation/`](spec_validation/README.md) | `python experiments/spec_validation/rebuild_tables.py --check` | `python -m experiments.spec_validation.prepare`, `run_array.sbatch`, `run_one`, `score` (README, "Run") | [prompt templates](../docs/evaluation/README.md#prompt-templates), [records](../docs/evaluation/README.md#experimental-records) |
| System alone on the 35 reference problems (arm E, no model) | [`module_replacement/`](module_replacement/README.md), `data/E_per_case.csv` | `python experiments/module_replacement/analysis/regenerate_tables.py --out /tmp/combined_seven_models_counts.md` | `d_kernel_run` on `data/ref_specs/*.json` (README) | [benchmark timing](../docs/evaluation/evaluation-details.md#benchmark-timing) |
| Target differentiation: a model writes the derivative (arm C2) | [`module_replacement/`](module_replacement/README.md), `c2/`; controls in [`c2/controls/`](module_replacement/c2/controls/README.md); DeepSeek finish reasons of the truncated slots in [`data/deepseek_finish_reasons_C2.csv`](module_replacement/data/deepseek_finish_reasons_C2.csv) (`python experiments/module_replacement/analysis/deepseek_finish_reasons.py`) | `python experiments/module_replacement/analysis/regenerate_tables.py --out /tmp/combined_seven_models_counts.md` | `python experiments/module_replacement/c2/c2_driver.py refs\|slots\|run\|table` (README, "Arm C2") | [outcome partition](../docs/evaluation/evaluation-details.md#derivative-replacement-full-outcome-partition) |
| Tangent-space projection: a model projects (arm C3) | [`module_replacement/`](module_replacement/README.md), `c3/`; F04 replies in [`c3/f04_replies/`](module_replacement/c3/f04_replies/README.md); positive and negative controls through the candidate interface in [`c3/controls/`](module_replacement/c3/controls/README.md); DeepSeek finish reasons in [`data/deepseek_finish_reasons_C3.csv`](module_replacement/data/deepseek_finish_reasons_C3.csv) | `python experiments/module_replacement/analysis/regenerate_tables.py --out /tmp/combined_seven_models_counts.md` | `python experiments/module_replacement/c3/score_replies.py CASE MODEL --lean`, then `c3/c3_table.py` (README, "Arm C3") | [outcome partition](../docs/evaluation/evaluation-details.md#projection-replacement-full-outcome-partition) |
| Projection ablation: the projection module M3 bypassed on the 35 reference specifications (no model) | [`projection_ablation/`](projection_ablation/README.md) | `python experiments/projection_ablation/compare.py` | `run.sbatch`, then `compare.py experiments/module_replacement/data RUNS OUT_DIR` (README, "Run") | [projection with and without M3](../docs/evaluation/evaluation-details.md#projection-with-and-without-m3) |
| Candidate verification: the system versus language-model judges | [`checker_comparison/`](checker_comparison/README.md) | `python experiments/checker_comparison/rebuild_tables.py --check` | README, "Rerun" | [eligibility](../docs/evaluation/evaluation-details.md#eligibility-for-candidate-verification), [prompt templates](../docs/evaluation/README.md#prompt-templates) |
| Specification translation: a model writes the typed specification from English (arm D) | [`module_replacement/`](module_replacement/README.md) | `python experiments/module_replacement/analysis/regenerate_tables.py --out /tmp/combined_seven_models_counts.md` | `python -m experiments.module_replacement.collect --arm D-P5R --case A12_ate --rep 0 ...`, then `d_prepare`, `d_kernel_run`, `d_score` (see the README, "Run one arm on one case"); D-P5R is the reported variant, D-P1 is also shipped | [prompt templates](../docs/evaluation/README.md#prompt-templates), [model identifiers](../docs/evaluation/evaluation-details.md#model-identifiers-and-revisions) |
| Direct answers: a model derives the EIF from the English problem, without the system or a reference; Claude Opus 5.5 transcribes each formula and a mechanical grader compares it with the reference | [`direct_answers/`](direct_answers/README.md) | `python experiments/direct_answers/rebuild_tables.py --check` | `python experiments/direct_answers/regrade.py --work DIR` grades the shipped answers again (needs `zstd`); the transcription needs the Claude Code CLI (README, "Transcription") | [model identifiers](../docs/evaluation/evaluation-details.md#model-identifiers-and-revisions), [prompt](../docs/evaluation/README.md#prompt-templates) |
| Proof tasks: the system states the target-derivative theorem of D01, E01, A09 and A16, a language-model agent writes the proof | [`proof_tasks/`](proof_tasks/README.md); the eight archived runs with their `check.json` files, prover logs and the feasibility `check.sh` in [`runs/`](proof_tasks/runs/README.md) | `python experiments/proof_tasks/collect_results.py --check`; `python experiments/proof_tasks/runs/collect_runs.py --check` | `autoeif proof-task emit` and `autoeif proof-task check` per task (README, "Reproduce") | [proof records](../docs/evaluation/proof-records.md#four-fixed-tasks) |
| Proofs end to end: language models write the statement and the proof (15 cases) | [`proof_end_to_end/`](proof_end_to_end/README.md) | `python scripts/check_llm_example.py` | `PYTHONPATH=src python scripts/check_llm_example.py --lean --level sonnet CASE` (pinned Lean environment) | [proof records](../docs/evaluation/proof-records.md#fifteen-external-statements-and-proofs) |

`tests/test_experiments_rebuild_tables.py` checks the rebuilds of `spec_validation`, `projection_ablation` and
`checker_comparison` against the shipped tables; `tests/test_direct_answer_counts.py` checks the direct-answer counts
and the E04 amendment; `tests/test_experiment_evidence_complete.py` checks the archived proof runs, the C3 controls and
the DeepSeek finish reasons; `tests/test_proof_tasks_results.py` and `tests/test_proof_end_to_end_examples.py` check
the two proof experiments.
The 40 cases used by the experiments are listed in `benchmarks/llm_alone_lit40/cases.v1.yaml`.

## Archived records and related results

Records that sit inside the experiment directories above, and results without a model that the evaluation reports
next to them.

| path | what |
|---|---|
| [`module_replacement/c2/controls/`](module_replacement/c2/controls/README.md) | archived records of the derivative-replacement controls: 208 incorrect-derivative controls (107 + 35 + 62 + 4; none certified in either proof setting), the centring fallback (9 of 32 problems pass), the positive control; two runs, one on the release `src/` |
| [`module_replacement/c3/f04_replies/`](module_replacement/c3/f04_replies/README.md) | the 35 F04 (discounted policy value) replies of arm C3 with `F04_verdicts.csv`; `c3/classify_f04.py` classifies each reply: 15 verbatim copies and 22 replies equal to the system's phi among the 25 replies of the five stronger models |
| [`results/target_derivative_proofs/`](../results/target_derivative_proofs/README.md) | automatic target-derivative proofs (no model): per-case record and certificate index (15 cases, with 14 distinct specifications, and the constant target A01); rebuilt by `python results/target_derivative_proofs/collect_index.py`, checked by `tests/test_target_derivative_proof_index.py`; rerun with `python -m autoeif derive-report --spec SPEC --out-dir OUT` per case (README, "What was run") |
| [`benchmarks/regression_suite/`](../benchmarks/regression_suite/README.md) | matrix and sampling regression suite (no model): 16 matrix + 16 sampling + 8 boundary cases, runner, and the results of its execution on the release tree (40 of 40); rerun with `sbatch --array=0-39 benchmarks/regression_suite/runner/run_frozen_array.sh`, summarised by `runner/collect_results.py`, checked by `tests/test_regression_suite.py` |
| [`examples/matrix_and_adaptive/`](../examples/matrix_and_adaptive/README.md) | two worked examples (no model): rank-one Gaussian matrix mean, target 301/6; two-round adaptive experiment, target 4/27; typed requests, exact-rational drivers, recorded executions with and without the conditional Lean certificate; checked by `python -m pytest -q tests/test_matrix_and_adaptive_examples.py` |

## Frozen prompts

The prompts of an experiment are frozen before its first model call, so that the replies can be traced to exact
inputs. Where a freeze record exists, a small text file next to the prompts, `FROZEN_AT.txt` (checker comparison) or
`FROZEN_AT.v2.txt` (specification validation), states when the prompts were frozen and which files and checks the freeze covers.
The checker comparison pins the sha256 of its freeze record and of the prompt files in `prompts/SHA256SUMS`, which
`cd experiments/checker_comparison/prompts && sha256sum -c SHA256SUMS` verifies; for the module-replacement prompts,
`python -m experiments.module_replacement.verify_frozen` checks that every frozen prompt is byte-identical to the
original. The frozen prompts and the freeze records are data: they keep the names and bytes they had when they
were frozen (for example `spec_validation/prompts/m1_llm.v2.txt`).
