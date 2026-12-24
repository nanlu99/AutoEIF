# Automatic target-derivative proofs: per-case record and certificate index

This directory records, for each of the 15 nonparametric benchmark targets that have an automatic
target-derivative proof (A02-A08, A10-A13, B02, B03, B07, F01) and for the constant target A01 (proved
separately, over the declared model), one real execution of the current command-line default with the end-to-end
target-derivative proof requested and Lean required.

## What was run

All 16 runs are executions on the release tree (the commit is recorded in each `manifest.json`; Lean toolchain
`leanprover/lean4:v4.29.1`, mathlib `5e932f97dd25`, StatLean `0e16c01ad98b`), each as one Slurm task
(4 cores, 32 GB), with exactly this command (run from the repository root; `<case>` is the case name in the first column of
`per_case.csv`):

```
python -m autoeif derive-report --spec experiments/module_replacement/data/ref_specs/<case>.json \
    --out-dir out --bundle --require-end-to-end --prove-target-derivative
```

`--prove-target-derivative` is the CLI default for `derive-report` and is given explicitly so that the record shows the request;
`--require-end-to-end` makes the command exit 23 unless the certificate proves the whole chain from the declared estimand
to the candidate; `--no-formal` is not given, so Lean runs; `--bundle` additionally writes the certificate, the axiom list and the
manifest. The input specification of each case is `experiments/module_replacement/data/ref_specs/<case>.json`.

## Files

- `per_case.csv`: one row per case (16 rows): spec file and sha256, verdict, route, `functional_derivative_lean`,
  theorem, certificate sha256, candidate sha256, exit code, wall seconds, Lean seconds, status.
- `index.json`: case -> spec file, spec sha256, certificate file (`raw/<case>/certificate.lean`) with sha256, theorem names
  (`theorem`, `type_witness_theorem`, every `#print axioms` target of the certificate), axioms, candidate sha256, status;
  plus the groups of cases that share a specification.
- `collect_index.py`: rebuilds `per_case.csv` and `index.json` from `raw/` (no Lean needed).
- `raw/<case>/`: `command.txt`, `exit_code.txt`, `wall_seconds.txt`, `stdout.txt`, `stderr.txt`, `report.md`, `report.json`,
  `manifest.json`, `axioms.txt`, `certificate.lean` (byte-identical to the file under `out/lean/`), `candidate.json`,
  `canonical_ir.txt`, `spec.json` (the bundle's copy of the input), `phases.json` (Lean phase timings). Every file is the
  unmodified output of the run, so each file of `raw/<case>/` that is listed under `files` in
  `manifest.json` has the SHA-256 recorded there.
- `tests/test_target_derivative_proof_index.py` checks the index (16 rows, status values, file hashes, 14 distinct specifications among the 15 non-constant cases).

## Results

| case | spec sha256 | route | functional_derivative_lean | theorem | certificate sha256 | candidate sha256 | wall s | exit |
|---|---|---|---|---|---|---|---|---|
| A01_constant | f280cb124699 | constant_functional_full_tangent | PROVED_DECLARED_MODEL | autoeif_certificate | 2f0771decf07 | c763009b0d0f | 124 | 0 |
| A02_mean | 765008599def | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_certificate | d73a84f0a022 | 074a0c5213dc | 241 | 0 |
| A03_second_moment | 1f054c6d490e | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_certificate | 1699a63ed7fc | 642c49913e2d | 241 | 0 |
| A04_third_moment | 07fa5c221d57 | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_certificate | 768fe9542c7a | 5d96f8be1b59 | 241 | 0 |
| A05_variance | 39e9bd10a7ad | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_certificate | e89a2567ec07 | baf18057666f | 241 | 0 |
| A06_covariance | e9325cc8741a | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_certificate | 24f14f2db61e | f7d866b8cd9d | 241 | 0 |
| A07_ratio_of_means | 29bd33c2a68c | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_certificate | 830084464bdf | 5716635950f4 | 179 | 0 |
| A08_cdf_at_point | 17b8295cadc6 | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_certificate | 2af336a8d59f | f919eb29fdf7 | 179 | 0 |
| A10_mar_mean | 3c7762b20c3f | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_certificate | 8bf0fb9de22b | 50d2b4a963c0 | 344 | 0 |
| A11_potential_outcome_mean | 07f62913b101 | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_certificate | cbc8c32ce562 | 579e9edcf6df | 344 | 0 |
| A12_ate | 8fc958cf0fd7 | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_certificate | 348aa24c9b63 | 7b47344399f0 | 343 | 0 |
| A13_iterated_mean | eb3698f0cc8c | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_certificate | 638e122bfc67 | 074a0c5213dc | 188 | 0 |
| B02_frangakis_mar_mean | c3810c334e80 | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_certificate | 3eda9a24c01b | 3239e0cb7634 | 284 | 0 |
| B03_frangakis_mar_mean_typed | 3c7762b20c3f | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_certificate | 8bf0fb9de22b | 50d2b4a963c0 | 390 | 0 |
| B07_reference_population_mean_discrete | 88d43bdeda4c | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_certificate | 63844f988319 | 2eb68de47451 | 307 | 0 |
| F01_bandit_h1 | 0e1453b08e90 | expression_target_derivative_full_tangent | PROVED_BOUNDED_SCORE_PATH_CLASS | autoeif_source_certificate | 85ecd3c80d39 | 1e8dbf089fb2 | 303 | 0 |

(hashes abbreviated to 12 hex digits; full values in `per_case.csv`.) All 16 runs gave verdict `FORMALLY_VERIFIED`, exit code 0,
the expected `functional_derivative_lean` value and the axioms `propext, Classical.choice, Quot.sound`; no run deviated from
the expected status. The `theorem` of an `autoeif_source_certificate` row (F01) is the certificate of the source (trajectory) route; all
others are `autoeif_certificate`. Each certificate also contains the joined theorem and its `..._binds_declared_statement`
type witness (`type_witness_theorem` in `index.json`).

## Two cases share one specification

`A10_mar_mean` and `B03_frangakis_mar_mean_typed` use byte-identical specification files (sha256
`3c7762b20c3f2762b4562caf2d48c9332dcf115f0628bcd71523945dca406f00`), so the 15 cases have 14 distinct specifications. Their candidate hashes
(and, as the table shows, their certificates) coincide. The reference specs of the pair differ from `examples/specs/mar_mean_aipw.json`, which additionally declares `indicator_levels`.

## Status values

- `functional_derivative_lean = PROVED_BOUNDED_SCORE_PATH_CLASS`: Lean proves, from the input target Psi itself, that the candidate is the efficient
  influence function of Psi relative to the bounded-score affine paths dP_t = (1 + t g) dP, under the hypotheses listed in
  the certificate (the scope is stated in `manifest.json -> proof_scope.notes`; other paths, unbounded scores, general QMD
  paths and restricted models are not covered). The proof route is `expression_target_derivative_full_tangent`.
- `PROVED_DECLARED_MODEL` (A01 only): the constant target; the derivative is proved over the declared model (route
  `constant_functional_full_tangent`). The request for the joined theorem is recorded as `NOT_OBTAINED` there (nothing to join).
- `status` in the index is `PASS` when verdict, exit code, route and `functional_derivative_lean` equal the expected values, else `UNEXPECTED`.

## What is NOT covered by this directory

Not covered by an automatic target-derivative proof: A09 (quantile), A16 (factorized, known mechanism), D01 and E01 -- their
theorem is stated by the system and the proof is supplied by an agent (`experiments/proof_tasks/`); the 15 cases
A15, B01, C01, C02, D02, D03, E02, E03, E04, E06, E08, F02, F03, F04, F05 (LLM-written statements and proofs,
`experiments/proof_end_to_end`); the five cases without a typed reference problem (B04, B05, B06, E05, E07). Every derivative
certificate above is relative to the bounded-score affine paths, not to all quadratic-mean-differentiable paths.

## Rebuild

Each case ran as one task of a Slurm job array on the release tree; the files named above are copied unmodified from the
output directory into `raw/<case>/` (`phases.json` from `out/lean/<certificate>.lean.phases.json`). Wall seconds include Python start-up, the numerical checks and the Lean compile and
audit; `lean_total_seconds` in `per_case.csv` is the Lean part from `phases.json`. To rebuild the index from `raw/`:
`python results/target_derivative_proofs/collect_index.py`; to check it: `pytest tests/test_target_derivative_proof_index.py`.
