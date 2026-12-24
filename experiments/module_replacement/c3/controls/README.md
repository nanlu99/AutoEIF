# Arm C3: controls through the candidate interface (no model)

The positive and negative controls of the projection experiment (arm C3, `../../results/C3-CASES.md`). No model is involved. The
positive control submits the system's own final candidate for each of the five C3 problems (A15, A16, F02, F03, F04) through the same
candidate interface that the model replies of arm C3 go through, and the interface must certify it. The negative controls submit two
candidates that are not the efficient influence function: the unprojected derivative h with its mean subtracted, `h - E[h]`
(`negative`), and h itself (`negative_h_alone`). `../controls.py CASE --lean` writes one record per case.

Interface per case (`path` in the records): `P` (A15, A16) is the candidate-proposal JSON with the task hash and the candidate IR, checked by
`execution.execute`; `B` (F02, F03, F04) is the text bridge that turns the candidate formula into the internal expression (the `idiom`
map for the Markov-form conditional-expectation atoms) and checks it. On the three `B` cases AutoEIF's own candidate node is also checked
directly (`positive_own_node`).

## Result

The system's own candidate certifies through the interface on all five problems (`controls_summary.csv`, rows `positive`):

| case | interface | positive control | `h - E[h]` | `h` alone |
|---|---|---|---|---|
| A15_score_span_mean | P | certified | stopped by Lean | certified (here h equals AutoEIF's own candidate) |
| A16_factorized_known_propensity | P | certified | stopped by the tangent check | stopped by the tangent check |
| F02_finite_h2_mdp | B | certified (own node also) | stopped by the tangent check | stopped by the tangent check |
| F03_finite_h3_mdp | B | certified (own node also) | stopped by the tangent check | stopped by the tangent check |
| F04_infinite_discounted | B | certified (own node also) | stopped by Lean | stopped by Lean |

So the positive control is 5 of 5; the positive-control entries of the evaluation's candidate-interface row refer to this record. The negative controls are
not certified, except `h` alone on A15, where h is AutoEIF's own candidate.

## Files

| file | content |
|---|---|
| `<case>.lean.json` | the record of one case, with Lean on: per control, the candidate and its hash, the interface outcome and stage, the verdict of the system and the path of the Lean file |
| `controls_summary.csv` | one row per case and control (outcome, stage, verdict, tangent membership, Lean status, whether the candidate hash is AutoEIF's own, for the cases A15 and A16 where the record stores it) |
| `controls_table.py` | rebuilds `controls_summary.csv` from the five records (`--check` compares) and checks that every artifact path exists |
| `artifacts/<case>/lean/<control>/check/` | the generated Lean file of each control that reached Lean (`AutoEIF*.lean`) and its phase record (`.lean.phases.json`) |

`formal_artifact_path` in the records is a path relative to this directory (`artifacts/...`). The records are those the script wrote; only the path fields differ (the script's own output directory is called `controls_artifacts`; it is `artifacts` here, and the absolute prefix of the working directory is removed); the hash of AutoEIF's own candidate of each case is the field `kernel_phi_sha`. Rerun:
`python experiments/module_replacement/c3/controls.py CASE --lean` for each of the five cases (needs Lean; run it on a compute node).
