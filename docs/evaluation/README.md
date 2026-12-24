# Evaluation records

These pages collect the records of the AutoEIF evaluation that are too detailed for the experiment READMEs: benchmark timings, formula comparisons, recorded model versions, validation controls, outcome partitions, proof records, worked implementation examples and an index of the prompt templates. Every number comes from data shipped in the repository. `experiments/README.md` lists, for each experiment, the directory, the command that rebuilds its tables from the shipped data without a model, and the command that reruns it.

- [Evaluation tables](evaluation-details.md): benchmark timings, the effect of switching off projection, recorded model versions, eligibility for candidate verification, literature formula comparisons and the outcome partitions of derivative and projection proposals.
- [Proof records](proof-records.md): the four feasibility tests, the runs through the proof-task interface and the fifteen externally formulated tasks. Each table defines how to read its timings, compilations and line counts.
- [Implementation examples](implementation-examples.md): the ATE derivation, numerical checking and estimation, projection under independence, sequential policy values and the Lean declaration index.

## Prompt templates

The `experiments/` directory contains the exact inputs used for each operation. The specification-validation experiment starts from a structured specification. The translation experiment starts from an English question. The paths below are relative to the repository root; `experiments/` is in the git repository, not in the source distribution.

| Operation | Materials |
|---|---|
| Specification validation (module M1) | instructions `experiments/spec_validation/prompts/m1_llm.v2.txt` and format table `experiments/spec_validation/prompts/v2_format_table.json` |
| Differentiation (module M2) | template and case inputs, `experiments/module_replacement/prompts/c2/` |
| Projection (module M3) | template and five filled prompts, `experiments/module_replacement/prompts/c3/` |
| Verification (module M4) | system message `experiments/checker_comparison/prompts/J_system.txt`, standard prompt `experiments/checker_comparison/prompts/J2_plain_P1G0_user_template.txt` and checklist prompt `experiments/checker_comparison/prompts/J2_checklist_P2G0_user_template.txt` |
| Direct-answer baseline | task instruction `experiments/direct_answers/prompts/A_task_instruction.v1.txt` with the system message [`benchmarks/llm_alone_lit40/configs/system.v1.txt`](../../benchmarks/llm_alone_lit40/configs/system.v1.txt); the transcriber's prompt is in `experiments/direct_answers/transcriber/` |
| Translation | standard `experiments/module_replacement/prompts/templates/D_P1_user_template.txt`, detailed `experiments/module_replacement/prompts/templates/D_P5_user_template.txt` and repair templates (`experiments/module_replacement/prompts/templates/`) |

## Experimental records

- System-only benchmark: `experiments/module_replacement/data/E_per_case.csv`; projection disabled, by case: `experiments/projection_ablation/data/M3_off_per_case.csv`
- Validation decisions: `experiments/spec_validation/`
- Module replacement and translation (`experiments/module_replacement/`) and candidate verification (`experiments/checker_comparison/`)
- Direct-answer counts: `experiments/direct_answers/data/counts_per_model.csv` (`experiments/direct_answers/`, see its README): the 1,400 answers, their transcripts, the grader, the stored grading records and the per-model counts of correct answers
- Proof tasks, archived runs: `experiments/proof_tasks/runs/runs.csv` (`experiments/proof_tasks/runs/`): the twelve archived proofs (eight interface runs and four feasibility-bridged proofs), their `check.json` files, the prover logs and the feasibility `check.sh`
- Projection controls through the candidate interface: `experiments/module_replacement/c3/controls/controls_summary.csv` (`experiments/module_replacement/c3/controls/`): the system's own candidates certify on all five problems
- Finish reasons and token counts of the truncated DeepSeek replies: `experiments/module_replacement/data/deepseek_finish_reasons_C2.csv`: 19 of the 170 derivative reply records (the 19 `truncated` slots of the 165 scored slots) and 10 of the 25 projection replies reached the 32,000-token output limit
- Per-file verification of the fifteen end-to-end proofs: `experiments/proof_end_to_end/VERIFICATION.csv` (`experiments/proof_end_to_end/`)

The 40 cases that the experiments use are listed in [`benchmarks/llm_alone_lit40/cases.v1.yaml`](../../benchmarks/llm_alone_lit40/cases.v1.yaml); the case identifiers in the tables (for example A15, F05) are those of that file.

The repository root is two levels up (`README.md`).
