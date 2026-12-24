# Results of the module-replacement experiment (release system, seven models)

System: the `src/` of this release (see `../README.md`, "Which system"). Nothing in this file calls a model. The tables are
regenerated from `../data/` by `../analysis/regenerate_tables.py`. Settings per model are in `../README.md`.

## Main table

Cell format: correct with certificate / wrong delivered / nothing (of N).

| row (module removed) | Claude Haiku 5.5 | Claude Sonnet 5.5 | OpenAI gpt-6-luna | DeepSeek deepseek-flash | Qwen3.8-27B | Llama 3.1 70B | Llama 3.1 8B |
|---|---|---|---|---|---|---|---|
| nothing removed: kernel alone (E) | 35 / 0 / 5 (of 40) | 35 / 0 / 5 (of 40) | 35 / 0 / 5 (of 40) | 35 / 0 / 5 (of 40) | 35 / 0 / 5 (of 40) | 35 / 0 / 5 (of 40) | 35 / 0 / 5 (of 40) |
| M1 removed (D-P1 [D-P5R]) | 91 / 0 / 109 (of 200) [119 / 0 / 81 (of 200)] | 92 / 0 / 108 (of 200) [151 / 0 / 49 (of 200)] | 64 / 0 / 136 (of 200) [98 / 1 / 101 (of 200)] | 103 / 0 / 97 (of 200) [146 / 0 / 54 (of 200)] | 95 / 0 / 105 (of 200) [147 / 0 / 53 (of 200)] | 50 / 10 / 140 (of 200) [72 / 11 / 117 (of 200)] | 11 / 4 / 185 (of 200) [49 / 16 / 135 (of 200)] |
| M2 removed (arm C2; default [end-to-end]) | 60 / 0 / 105 (of 165) [62 / 0 / 103 (of 165)] | 70 / 0 / 95 (of 165) [73 / 0 / 92 (of 165)] | 53 / 0 / 112 (of 165) [53 / 0 / 112 (of 165)] | 54 / 0 / 111 (of 165) [57 / 0 / 108 (of 165)] | 50 / 0 / 115 (of 165) [53 / 0 / 112 (of 165)] | 24 / 0 / 141 (of 165) [24 / 0 / 141 (of 165)] | 4 / 0 / 161 (of 165) [4 / 0 / 161 (of 165)] |
| M2 removed, alphabet-sensitivity (default [end-to-end]; SENSITIVITY) | 84 / 0 / 81 (of 165) [86 / 0 / 79 (of 165)] | 95 / 0 / 70 (of 165) [98 / 0 / 67 (of 165)] | 68 / 0 / 97 (of 165) [68 / 0 / 97 (of 165)] | 80 / 0 / 85 (of 165) [83 / 0 / 82 (of 165)] | 79 / 0 / 86 (of 165) [82 / 0 / 83 (of 165)] | 24 / 0 / 141 (of 165) [24 / 0 / 141 (of 165)] | 4 / 0 / 161 (of 165) [4 / 0 / 161 (of 165)] |
| M3 removed (arm C3; cases A15, A16, F02, F03, F04 x 5) | 10 / 0 / 15 (of 25) | 10 / 0 / 15 (of 25) | 6 / 0 / 19 (of 25) | 10 / 0 / 15 (of 25) | 10 / 0 / 15 (of 25) | 0 / 0 / 25 (of 25) | 0 / 0 / 25 (of 25) |

Notes on the rows

* **E**: 35 of 40 cases certify on the release kernel; the five non-regular or reference-less cases have no specification and count as "nothing". The
  shipped reference runs of `data/ref_runs/` are the system summaries of the references; `data/E_per_case.csv` holds the per-case verdicts, routes and timings.
* **M1 removed (D)**: P1 is the frozen translation prompt v3 (`prompts/templates/D_P1_user_template.txt`) read by the package's strict parser, no repair; P5R adds the specialisation-rule prompt and up to two repair rounds
  driven by the reader's messages. Hosted models: the stored replies, scored on the release system. Local models: the replies of the local-model collection (`unified_rerun/`, one setting per model).
* **M2 removed (C2)**: 33 cases x 5 repetitions = 165 slots (32 cases plus C01). C02 and F04 are excluded for all models (`C2-CASES.md`).
  Default mode is the kernel's normal run with the injected derivative; end-to-end mode additionally proves the target derivative in Lean (`--prove-target-derivative`).
  The second C2 row re-reads the replies with the binary coordinates rewritten (an alphabet-sensitivity analysis); it is a SENSITIVITY row, not the primary one.
* **M3 removed (C3)**: A15, A16, F02, F03, F04 x 5 repetitions. Certification in the table means the Lean certificate for the model's candidate. All certified
  replies are on A15 and A16 (Haiku 5 + 5, Sonnet 5 + 5, DeepSeek 5 + 5, Qwen 5 + 5, Luna 5 + 1); no model certified F02, F03 or F04; Llama 70B and 8B certified nothing.
  The 25 certified A15 candidates have the same IR as the kernel's own phi. The 21 certified A16 candidates do not (`same_ir_as_kernel_phi = False`), and no independent CAS comparison with the kernel's phi was computed for them (`equal_cas` empty,
  `certified_not_shown_equal = 1` in `data/C3_attempts.csv`); that they equal the EIF almost everywhere follows from their Lean certificate (representation and tangent-membership conditions) and the uniqueness of the EIF. This is stated precisely in
  `WRONG_DELIVERED.md` under "Notes"; these replies are not counted as wrong deliveries. DeepSeek's reply reached the 32,000-token output limit in 10 C3 slots (`outcome = no_reply`, stage `truncated`).

## Wrong-delivered certificates and positive verdicts (arm D: "mismatch flags")

`WRONG_DELIVERED.md` lists every one: 42 in arm D (39 certificates and 3 numerical-only results): Llama 3.1 70B 10 (P1) + 11 (P5R), Llama 3.1 8B 4 + 16, gpt-6-luna 1 (D01, P5R); none in C2, C3 or for the other models. Each is listed with the automated reason it is flagged as a different problem from the reference.
"Wrong delivered" is an automated outcome (positive verdict and the automated comparison with the reference specification finds a different problem; in the five cases without a reference, any positive verdict); it is not adjudicated, and the evaluation calls these outcomes "mismatch flags"
(definitions table in `../README.md`, "Terms"). Arms C2 and C3 deliver none. The only hosted model with a flagged result is gpt-6-luna on D01 (`delta = 1` certified; the reference states the symbolic-delta problem).

## M3 removed without a model

`../../projection_ablation/README.md`. No language model: the kernel is run on the 35 reference specifications with module M3 (projection onto the tangent space) bypassed and compared with the M3-on runs (arm E). This table has no model columns and is not part of the
model-by-row table above.

| reference specifications | identical to M3 on | certified with M3 on, not certified with M3 off | newly certified with M3 off | candidate changed elsewhere |
|---|---|---|---|---|
| 35 | 32 | 3 (A16, F02, F03: `CANDIDATE_NOT_EFFICIENT_FOR_MODEL`) | 0 | 0 |

The three changed cases are restricted-tangent models whose unprojected influence function is not in the tangent space; the system refuses instead of delivering it. A15, F04 and C02 (restricted tangent, candidate already in the tangent space or Cox route) and the 29 cases with a full tangent space are unchanged.
Per-case rows: `../../projection_ablation/data/M3_off_per_case.csv`.

## Truncation and token use of the unified local runs

`../unified_rerun/trunc_table.md`: complete / expected slots, slots at the output cap (0 everywhere), median, 95th percentile and maximum completion tokens per arm (D-P1, D-P5R, C2, C3).
