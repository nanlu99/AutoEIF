# Matrix and sampling regression suite

The 40-case regression suite of the evaluation: 16 supported
matrix-target cases, 16 supported sampling-design cases and 8 additional cases
that test invalid inputs, unsupported model restrictions and computational
limits. Each case is checked against an independent oracle written in the
harness (decimal central differences for the matrix cases, exact `Fraction`
arithmetic for the sampling cases) and, for the supported cases, by replaying
the saved report and by rejecting registered corruptions of it. The checks are
numerical-representation checks; they claim no formal, efficiency, CLT or
confidence-interval property.

## Cases

`cases/cases.json` (sha256
`c74aaf6c09179dd8790c78069c4836504c49d8ac587258d44e9490233380d5e2`; the harness
refuses to run on any other file).

| family | ids | cases | content |
| --- | --- | --- | --- |
| matrix | M2F01-M2F16 | 16 | arithmetic compositions of means and moments of a symmetric 2x2 source matrix, and its selected spectral projector (mean, second moment, covariance, nonlinear mean, positive denominator, coordinate product, common shift, equivalent input, outer product; upper and lower branch; rational basis changes; coordinate order; four output compositions) |
| sampling | S2F01-S2F16 | 16 | one-stage policy value on a finite experiment with shared kernels: non-uniform p/q/eta and observational laws, 1-3 levels per role, horizons 1-3, i.i.d., last-reward, last-action, parity, round-context and whole-history predictable behaviour, observational-mass invariance (S2F15) |
| boundary | M2F17, M2F20, S2F18 | 3 | invalid input: collapsed external gap, empty open root branch, exploration violation |
| | M2F18, S2F17, S2F19 | 3 | unsupported model restriction: factorized matrix model, zero conditional-support face, additional known-context population restriction |
| | M2F19, S2F20 | 2 | computational limit: matrix cell cap, experiment leaf cap |

The case list is `cases/cases.json`; its hash is given above. The label recorded
in the case file and in every result (`M2-S2-FROZEN-01`) identifies this protocol.
The cases are deterministic (seed `2026101602`, no random draws). The `production_commit` and
`production_sha256` fields of the case file record the source the cases were registered against;
the source each recorded run used is in that run's `source.txt` (`src_tree`, `runner_tree`).

## Run

From the repository root (the script finds the checkout from Slurm's submit
directory):

    export PYTHON=<python of an environment with the package dependencies>
    export FROZEN_OUTPUT_ROOT=<existing absolute directory>
    sbatch --array=0-39 benchmarks/regression_suite/runner/run_frozen_array.sh
    python benchmarks/regression_suite/runner/collect_results.py \
        $FROZEN_OUTPUT_ROOT --label "<label>" --out results.json --markdown results.md

One array task executes one case (tasks 0-19: M2F01-M2F20, 20-39: S2F01-S2F20)
and takes at most about 8 minutes.
Without Slurm, set `SLURM_ARRAY_TASK_ID` and run the script with `bash`. The
four control nodes (case-list contract, two oracle controls, wrapper syntax) run
with `pytest benchmarks/regression_suite/runner/test_registered_cases.py -k "not test_frozen_variant"`.

## Results

Executed on the release tree. `results/cases/<id>/source.txt` records the Slurm
job of the case and the git tree ids of the `src/` and `runner/` directories it
ran on (computed by `runner/tree_id.py` from the working tree; in a checkout of
the release, `git rev-parse HEAD:src` gives the same id for the same `src/`).
Every journal records the sha256 of the case list and of the harness
`runner/test_registered_cases.py`. `results/results.md` lists every case;
`results/results.json` is rebuilt from `results/cases/` by `collect_results.py`.
`tests/test_regression_suite.py` checks the results file against the records, the
two hashes against the shipped files, and the recorded runner path and tree id
against the shipped runner. The JUnit files record the host as `node`.

| family | cases | passed | failed |
| --- | --- | --- | --- |
| matrix | 16 | 16 | 0 |
| sampling | 16 | 16 | 0 |
| boundary | 8 | 8 | 0 |
| total | 40 | 40 | 0 |

Per case, `results/cases/<id>/` holds the journal (`journal/<id>/first-results.jsonl.gz`, the
written `first-results.jsonl` gzip-compressed:
inputs, independent-oracle observations, the complete actual report, replay and
corruption results), the JUnit file, the log, the exit code and `source.txt`. The four control
nodes are in `results/controls/` (4 passed).
