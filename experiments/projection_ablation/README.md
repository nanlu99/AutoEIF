# Projection ablation: what does the projection onto the tangent space contribute? (M3 removed; experiment only, no model)

Module M3 projects the derived influence function onto the tangent space of the declared model, so that on a restricted model the system delivers the EFFICIENT influence function and
not just an influence function. This control switches M3 off and asks what the rest of the system (M2 differentiation, numerical checks, Lean, output gate) does with the unprojected candidate.
No language model is involved: the input is the 35 reference specifications of [`experiments/module_replacement`](../module_replacement/README.md) (the 35 files of `data/ref_specs/` without `__` in the name), run on the system with M3 bypassed
and compared with the normal (M3 on) runs of the same specifications (`data/E_per_case.csv`, `data/ref_runs/`).

## The switch

`hook.patch` is one early return in `_project_if_needed` (`src/autoeif/pipeline.py`), right after the full-tangent-space exit:

```python
    if tangent.is_full:
        return node
    if os.environ.get("AUTOEIF_M3_OFF") == "1":  # experiment-only hook: M3 (projection onto the tangent space) bypassed
        return node
```

It is taken only when the environment variable `AUTOEIF_M3_OFF=1` is set; with the variable unset the system is unchanged. `make_hooked_kernel.sh REPO DEST` applies the patch to a COPY of `src/`; the repository is never modified.
Everything else (the other modules, the checks and the output gate) is the release system.

## Which system

The system is the `src/` of this release plus `hook.patch` and nothing else (a copy of `src/` with the patch applied; Lean in the loop, one batch task per specification, 32 GB each). The M3-on side is the stored arm-E run of the same specifications on the release system.

## Results

Cell format in the table: certified / verdict / route, M3 on versus M3 off. Full per-case table: [`results/RESULT.md`](results/RESULT.md); compact CSV: [`data/M3_off_per_case.csv`](data/M3_off_per_case.csv).

| | cases |
|---|---|
| reference specifications run | 35 |
| identical to M3 on (certified, verdict and route all equal) | 32 |
| FORMALLY_VERIFIED with M3 on, not certified with M3 off (verdict `CANDIDATE_NOT_EFFICIENT_FOR_MODEL`) | 3: A16_factorized_known_propensity, F02_finite_h2_mdp, F03_finite_h3_mdp |
| newly certified with M3 off | 0 |
| candidate changed in any other case | 0 |

* The three changed cases are restricted-tangent models whose derived influence function is not in the tangent space. With M3 off the system does not deliver that unprojected influence function: the output gate withholds the candidate
  (reason code `TANGENT_NOT_IN_TANGENT`; the Lean certificate does not check) and the verdict is `CANDIDATE_NOT_EFFICIENT_FOR_MODEL`. So removing M3 turns three correct certificates into refusals and delivers no wrong one.
* Six of the 35 specifications have a restricted tangent space: A15, A16, C02, F02, F03, F04. A15 (the candidate is already in the tangent space), F04 and C02 (Cox route) are unchanged. The other 29 specifications (the 28 nonparametric cases and F05, whose
  tangent space is full) never reach the bypass and are unchanged.
* Logic unchanged for 32 cases: for these, M3 on and M3 off agree in certification, verdict and route, and every certified M3-off candidate has the same candidate hash as its M3-on run (C01 is run on its beta-scale reference specification).

Reading: M3 is what turns an influence function into the efficient one on a restricted model. Without it the system never delivers a wrong candidate on these 35 specifications; it refuses where the candidate is not in the model's tangent space.

## Run

```
experiments/projection_ablation/make_hooked_kernel.sh $PWD HOOKED                      # patched copy of src/
ls experiments/module_replacement/data/ref_specs | grep -v __ | sed 's/\.json$//' > cases.txt
sbatch --export=ALL,REPO=$PWD,HOOKED=$PWD/HOOKED,OUT=$PWD/m3_off_runs,CASES=$PWD/cases.txt experiments/projection_ablation/run.sbatch   # one system run per specification (Lean; heavy)
python experiments/projection_ablation/compare.py experiments/module_replacement/data m3_off_runs OUT_DIR   # reads stored summaries only; writes RESULT.md and M3_off_per_case.csv
```
System runs need Lean and are heavy: run them as batch jobs, never on a login node. `compare.py` needs neither.

**Rebuild the result from the shipped data (no run directory, no system run, no Lean, no network).** The system run summaries are not shipped, the per-case table is (`data/M3_off_per_case.csv`):

```
python experiments/projection_ablation/compare.py                       # prints the per-case table, the summary and the projection on/off table of the evaluation from data/M3_off_per_case.csv
python experiments/projection_ablation/compare.py --out /tmp/projection_ablation # also writes /tmp/projection_ablation/RESULT_from_csv.md
```
This reproduces the nine data columns of every row of `results/RESULT.md`, its summary lines (complete 35 / 35, unchanged 32, changed 3, certified to not certified 3, not certified to certified 0) and the evaluation table "projection on / off" (29 / 29, 3 / 3, 3 / 0, total 35 / 32:
"full tangent space" = the 29 FULL cases; "in the tangent space under a restriction" = the restricted cases that are unchanged, A15, C02, F04; "outside the tangent space" = the restricted cases that change, A16, F02, F03).
Not reproducible from the CSV: the column "first warning/error" of `RESULT.md` (omitted from the rebuilt table) and its last two lines (candidate hashes; replaced by one line marked "not in the CSV"), which come from the run summaries. `tests/test_experiments_rebuild_tables.py` runs the comparison.

Files: `hook.patch`, `make_hooked_kernel.sh`, `run.sbatch` (generic: adapt partition and environment), `compare.py`, `results/RESULT.md`, `data/M3_off_per_case.csv`.
