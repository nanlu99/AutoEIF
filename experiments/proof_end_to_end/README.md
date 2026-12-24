# LLM-written end-to-end statements and proofs for 15 literature cases

This experiment goes one step beyond the system's default certificate for 15 literature cases (the 15 further cases of the table in [`docs/trust-model.md`](../../docs/trust-model.md)). In each, a language model wrote
the end-to-end Lean statement and a language model proved it. They are produced **outside the system** and checked by Lean;
they are evidence about what can be stated and proved in Lean for these cases, not output of AutoEIF, and
AutoEIF does not depend on them.

Cases: A15, B01, C01, C02, D02, D03, E02, E03, E04, E06, E08, F02, F03, F04, F05 (one directory each, named after the benchmark id).

## What is certified, and by whom

For each case the default certificate proves that the compiled candidate is the efficient influence function of the functional
`s -> <h, s>` on the **declared** tangent space. It does not prove that this functional is the pathwise derivative of the
estimand along the model's paths. Each case adds that missing step:

| Part | Author | Status |
|---|---|---|
| Default certificate (inlined at the top of `Statement.lean`; see "System text" below) | AutoEIF | system-generated; the system's own result for these cases carries no end-to-end certificate, so its Ψ → DΨ step is not proved in Lean there (it is checked numerically and by the Lean representer certificate) |
| End-to-end **statement**: the estimand `psiFun` as a function of the measure, the model, the theorem `target_derivative` (bounded affine paths in the model; every case) and a joined theorem (every case), plus the case-specific theorems listed below | an LLM (Sonnet for 14 cases, Opus for D03) | LLM-written; not system-generated; not audited line by line by a human |
| **Proof** of the frozen theorems (`Proof.sonnet.lean`, `Proof.haiku.lean`) | an LLM (the model in the file name) | LLM-written and Lean-verified: statement byte-identical outside the proof bodies and one marked lemma block, forbidden-token scan, Lean compile with exit 0, no `sorry`, axioms only `propext`, `Classical.choice`, `Quot.sound` |

Only verified proofs are included: Sonnet 15/15, Haiku 10/15 (A15, B01, C01, D02, D03, E02, E03, E06, E08, F05). A proof that
did not finish is not included.

### Who wrote what

- **Statements** (`Statement.lean`): Sonnet for 14 cases, Opus for D03. The E04 and F05 statements are Sonnet's text with
  added measurability hypotheses (E04: of the ratio `q/r` and of the source regression `b`; F05: of `g1`, `g0`); without them
  the frozen theorems are false.
- **Proofs**: Sonnet for all 15 cases (`Proof.sonnet.lean`), Haiku for 10 cases (`Proof.haiku.lean`).

### Theorems stated per case

Every case states `target_derivative` and a joined theorem (`joined_certificate` for A15, C01, C02;
`autoeif_certificate_joined` for the others). The further frozen theorems with a `sorry` body are:

| Case | Further stated theorems |
|---|---|
| A15 | `target_derivative_regular`, `tangent_eq_pathTangent` |
| C02 | `theta_path_in_model`, `baseline_path_in_model`, `censoring_path_in_model`, `covariate_path_in_model`, `psiFun_eq_theta` |
| E08, F02, F03 | `path_stays_in_model` |
| F04 | `model_path` |
| B01, C01, D02, D03, E02, E03, E04, E06, F05 | none |

Only A15 states `target_derivative_regular` (the L2-differentiable regular-submodel version) and `tangent_eq_pathTangent`.

The Lean proof guarantees that the packaged statement is true. Whether the statement says the right thing about the literature
case is a judgement the reader has to make: read the target block of each `Statement.lean` before relying on an example.

## Scope: bounded-score affine paths

The central theorem `target_derivative` is a derivative statement along **bounded affine paths** `P_t = (1 + t s) P` with a
bounded centred score `s` that stays inside the model. For A15 alone, `target_derivative_regular` extends this to
L2-differentiable regular submodels, and `tangent_eq_pathTangent` states that the declared tangent space is the closure of the
model's path scores. Nothing is claimed for paths outside the bounded affine paths (A15: and the regular submodels), nor for
estimators, asymptotics or inference.

## Caveats and strengthenings

- **Inherited strengthenings.** The hypotheses of the default certificate (overlap, bounded weights, L2 nuisances, whole-line
  densities, a single stationary policy in the MDP cases, scalar covariates) are kept, so each example is exactly as strong as
  the certificate's own law structure.
- **Scale.** The frozen C01 example here is stated on the hazard-ratio scale `w = e^beta`, the scale the default certificate certifies. (The literature benchmark row C01 itself is on `beta`, `scale: "log"`; see `benchmarks/literature_eif/results/BASELINE_CHANGES.md`.)
  The Cox model is the nonparametric model, not the Cox tangent space.
- **D03** is the degenerate case `delta = 1` (the chain term is not exercised).
- **C02** has no Lean witness for the default certificate (it has no compiled derivative `h`; its functional is fixed by its
  values on score generators).
- **Nuisance linking and measurability.** The default law structures register nuisance functions without requiring them to be
  tied to `P` or to be measurable for the coordinate sigma-algebras, so every statement here adds such hypotheses by hand. The
  F05 statement carries the measurability of `g1`, `g0`, and the E04 statement the measurability of `q/r` and of the source
  regression `b`; without them the frozen theorems are false.
- **System text.** Each `Statement.lean` embeds system-generated text next to the model-written statement: the case's
  default certificate and preludes inlined from `lean/`. Its comments are those of this release; the model-written statement
  and proof text are as the models wrote them (each `Proof.<model>.lean` differs from its statement only in the model's
  lines). The code of the embedded default certificate is the code this release generates for the case, except for C01,
  D03, E04, F02, F03 and F05, whose statements embed the code of the certificate they were written against (C01: the
  hazard-ratio certificate with `jacobianLog`; D03, E04: some tactic proofs written differently; F02, F03, F05: some helper
  lemmas of the current certificate absent); the statements and proofs were written against that code.

## Verification of the shipped proofs

Every shipped proof file (15 Sonnet + 10 Haiku = 25) is checked on this tree, each in its own Slurm task
(`-c 6 --mem=96G`), with the pinned toolchain: Lean 4.29.1 (commit `f72c35b3f637c8c6571d353742168ab66cc22c00`), StatLean
`0e16c01ad98bfc76110491598c334ce8aec273ee`, Mathlib `5e932f97dd25535344f80f9dd8da3aab83df0fe6` (v4.29.1). Per file:

1. the static check of `scripts/check_llm_example.py` (SHA256 manifest, the statement unchanged outside proof bodies and
   one marked lemma block, forbidden-token scan of the added text): PASS for all 25;
2. a fresh `lean Proof.lean` on a copy of the file: exit code 0 for all 25;
3. no `declaration uses 'sorry'` and no `sorryAx` in the output: 0 occurrences in all 25;
4. every `#print axioms` line lists only `propext`, `Classical.choice`, `Quot.sound`: 503 lines in total, all within the set.

`VERIFIED` means all four hold. The per-file record (exit code, number of axiom lines, union of axioms, compile seconds,
Lean/StatLean/Mathlib revisions, file sha256, date of the check) is [`VERIFICATION.csv`](VERIFICATION.csv);
`python scripts/check_llm_example.py` checks that every row's sha256 equals the current file. Compile times are wall-clock
seconds of one run (minimum 85, median 196, maximum 339).

| Case | Prover | Lines | `#print axioms` lines | Compile (s) | Exit | Result |
|---|---|---:|---:|---:|---:|---|
| A15 | Haiku | 869 | 20 | 180 | 0 | VERIFIED |
| A15 | Sonnet | 830 | 20 | 180 | 0 | VERIFIED |
| B01 | Haiku | 3,647 | 15 | 113 | 0 | VERIFIED |
| B01 | Sonnet | 3,442 | 17 | 85 | 0 | VERIFIED |
| C01 | Haiku | 4,320 | 13 | 238 | 0 | VERIFIED |
| C01 | Sonnet | 3,491 | 16 | 249 | 0 | VERIFIED |
| C02 | Sonnet | 13,099 | 29 | 311 | 0 | VERIFIED |
| D02 | Haiku | 4,721 | 15 | 185 | 0 | VERIFIED |
| D02 | Sonnet | 4,293 | 15 | 174 | 0 | VERIFIED |
| D03 | Haiku | 2,869 | 108 | 164 | 0 | VERIFIED |
| D03 | Sonnet | 2,786 | 16 | 339 | 0 | VERIFIED |
| E02 | Haiku | 4,529 | 14 | 196 | 0 | VERIFIED |
| E02 | Sonnet | 3,790 | 18 | 164 | 0 | VERIFIED |
| E03 | Haiku | 5,036 | 16 | 273 | 0 | VERIFIED |
| E03 | Sonnet | 3,924 | 15 | 215 | 0 | VERIFIED |
| E04 | Sonnet | 4,998 | 13 | 243 | 0 | VERIFIED |
| E06 | Haiku | 2,258 | 19 | 252 | 0 | VERIFIED |
| E06 | Sonnet | 2,277 | 20 | 269 | 0 | VERIFIED |
| E08 | Haiku | 4,735 | 17 | 237 | 0 | VERIFIED |
| E08 | Sonnet | 4,001 | 17 | 264 | 0 | VERIFIED |
| F02 | Sonnet | 6,301 | 7 | 101 | 0 | VERIFIED |
| F03 | Sonnet | 6,663 | 17 | 112 | 0 | VERIFIED |
| F04 | Sonnet | 7,344 | 16 | 101 | 0 | VERIFIED |
| F05 | Haiku | 2,661 | 15 | 98 | 0 | VERIFIED |
| F05 | Sonnet | 2,761 | 15 | 219 | 0 | VERIFIED |

## Check one example

Static check (no Lean, seconds): the `SHA256` manifest of each case, that each proof equals its statement outside the
allowed edits, that no file contains redaction leftovers, and that `VERIFICATION.csv` matches the shipped files.

```sh
python scripts/check_llm_example.py                 # all cases
python scripts/check_llm_example.py D03_ipsi_delta_one
```

Compile check, with the Lean environment of `docs/formal-verification.md` (`scripts/setup_lean.sh`; it uses
`autoeif.formal.config.DEFAULT_CONFIG`, or set `AUTOEIF_LEAN_BIN`, `AUTOEIF_LEAN_PREBUILT`, `AUTOEIF_STATLEAN_SRC`). Compiling is
heavy (85 to 339 seconds per file in the run above, with 6 cores and 96 GB; the largest files are C02 (13,099 lines), F04 (7,344), F03 (6,663) and F02 (6,301)): run it as a batch job, not on a login node.

```sh
PYTHONPATH=src python scripts/check_llm_example.py --lean --level sonnet D03_ipsi_delta_one
```

The same by hand for one proof: `lean experiments/proof_end_to_end/D03_ipsi_delta_one/Proof.sonnet.lean` (with `LEAN_PATH` set to the
pinned StatLean build). Expected: exit code 0, no `declaration uses 'sorry'`, and `#print axioms` lines listing only
`propext`, `Classical.choice`, `Quot.sound`. The test suite has a Lean-gated test that compiles D03
(`tests/test_proof_end_to_end_examples.py`).

## Layout

```
experiments/proof_end_to_end/
  README.md
  VERIFICATION.csv
  <case>/Statement.lean  Proof.<model>.lean  CASE.md  SHA256
scripts/check_llm_example.py
tests/test_proof_end_to_end_examples.py
```
