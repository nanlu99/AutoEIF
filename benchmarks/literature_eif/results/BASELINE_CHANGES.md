# Baseline

The corpus baseline is `baseline_40e7a8586a4b_public.json` (named in `BASELINE`). It is the
frozen measurement of the forty corpus cases: labels, source identities,
candidate/derivative/table hashes, replay values, assumptions, proof scope, statuses and
timings. The `_public` file is the merged baseline with the diagnostic private filesystem locations
and compute hostnames of the original run removed; it is a privacy transformation, not a new
measurement.

The guard test (`tests/test_corpus_baseline_guard.py`) requires this page to name the
baseline that `BASELINE` points to. The facts that distinguish the baseline are below.

## C01 on the beta scale

The row `C01_cox_beta_ift` is stated on the literature target beta = log w, the typed kind
`cox_score_root` with `estimand.scale = "log"`. The candidate is `phi_w / w`, certified by
composition with the hazard-ratio-scale certificate and the log-scale add-on of the prelude.
The reference is `REFERENCE_BETA` (`phi_beta = (Delta (X - S1/S0) + kappa) / (-J)`, with kappa
the risk-set compensator and J the Jacobian expectation = -I_beta). Ordinary lane:
`PASS_REFERENCE_MATCH`, level A (exact reference form), numerical `PASS`; formal lane (Lean):
`FORMALLY_VERIFIED` for beta itself. `phi_beta = phi_w / 2` at the laws' root is rational, so
the pointwise layer-4 comparison and `E_P[phi] = 0` are exact; only `psi = log 2` is irrational
and it enters only the von Mises difference quotients (smallest step 1e-5).

## A16 with projection

Row `A16_factorized_known_propensity` is measured with the default pipeline, where the
candidate is the projection onto the declared tangent space,
`Y - E[Y|X,A] + E[Y|X] - E[Y]`, compared with the published form. The manifest declares A16
`DERIVE_AND_MATCH` with that reference EIF. With the projection switched off
(`project_onto_tangent=False`) the same row is a correct refusal.

| field (ordinary lane) | projection off | baseline (projection on) |
|---|---|---|
| expected behaviour | `REFUSE_OUTSIDE_MODEL_COVERAGE` | `DERIVE_AND_MATCH` |
| severity / level | `PASS_CORRECT_REFUSAL` / `NA` | `PASS_REFERENCE_MATCH` / `A` |
| comparison / numerical | `NOT_ATTEMPTED` / `NOT_ATTEMPTED` | `EXACT_REFERENCE_FORM` / `PASS` |
| verdict | `CANDIDATE_NOT_EFFICIENT_FOR_MODEL` | `NUMERICALLY_VERIFIED_ONLY` (no Lean in this lane) |

Forty rows: `PASS_CORRECT_REFUSAL` 5 (B04, B05, B06, E05, E07), `PASS_REFERENCE_MATCH` 31,
`PASS_EQUIVALENT_FORM` 4; levels A 31, B 4, NA 5. The formal lane of A16 is
`results/evidence/a16-projection-01/A16_factorized_known_propensity.json`:
`FORMALLY_VERIFIED` through `retained_chain_projection_geometry`, candidate and derivative
bound. The projection-off control (`CANDIDATE_NOT_EFFICIENT_FOR_MODEL`) is
`specs/A16_projection_off_control.py`, tested in `tests/test_a16_projection_diagnostic.py`; its
executed record is `experiments/projection_ablation`. The manifest declares `scoring` separately from
`reference_eif` (36 rows have a reference EIF; B04 declares `2[f - psi]` and is scored on its
route).
