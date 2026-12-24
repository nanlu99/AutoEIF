# Running the tests

Install the development extras and run the suite from the repository root:

```bash
uv sync --locked --extra dev --extra lint --extra typing
uv run pytest -q -ra            # correctness suite; uses pytest-xdist if you add -n auto
uv run ruff check src tests scripts
uv run mypy src/autoeif
```

`pip install -e ".[dev,lint,typing]"` works as well. The `dev` extra carries pytest, pytest-xdist, hypothesis, pandas, scipy and PyYAML; installing only `pytest` leaves tests uncollectable or skipped.

## Lean-gated tests

Tests that compile Lean certificates are skipped when no pinned Lean toolchain
is configured, and the skip reason is printed (`-ra`). The base suite therefore
passes without Lean; a skipped test is not a pass of the corresponding check.
(For users Lean is required: a normal run without it exits 15. The suite lifts that
requirement on a host without Lean, except in the tests marked `lean_requirement`.)
Many of them are also gated on an explicit switch, so a plain `pytest` run reports them as skipped even when Lean is installed: set `REQUIRE_LEAN=1` and `AUTOEIF_REQUIRE_LEAN=1` to run them (for example `tests/test_joined_discounted_resolvent_derivative.py` runs 2 of its 11 tests without the gate, all 11 with it, about 20 minutes). To run them, build the pinned environment once and enable the gate:

```bash
bash scripts/setup_lean.sh "$HOME/autoeif-lean"
source "$HOME/autoeif-lean/env.sh"
REQUIRE_LEAN=1 AUTOEIF_REQUIRE_LEAN=1 uv run pytest -q -ra -m 'not perf and not sweep'
```

Compiling a certificate needs about 2-3 minutes of an otherwise idle core. On a
heavily loaded machine the tests refuse to start and skip with a message;
`AUTOEIF_REQUIRE_LEAN=1` runs them anyway.

## Markers

| Marker | Meaning | Selected by default |
|---|---|---|
| `perf` | wall-clock budgets, hardware dependent | no (`pytest -m perf`) |
| `sweep` | exhaustive estimand x model no-crash sweep, about two CPU-hours | no (`pytest -m sweep -n 16 tests/test_law_dependent_scalars.py`) |
| `formal_resource` | runs the real Lean kernel (minutes per test) | no (included by the Lean command above) |
| `slow` | long symbolic computations | yes |
| `lean_requirement` | exercises the "Lean is required" check, which the suite otherwise lifts on a host without Lean | yes |
| `optional_stronger` | target-derivative certificates (Lean proofs of Ψ → DΨ from the original source); the CLI requests them by default, the core verdict does not need them | yes |
| `literature_eif`, `literature_eif_fast`, `literature_eif_slow`, `literature_eif_negative`, `literature_eif_rl`, `literature_eif_survival` | subsets of the literature benchmark tests, which live outside `tests/` (below) | not collected by a bare `pytest`; run by path |

The literature-EIF benchmark tests and the controls of the regression suite live outside `tests/`:
`pytest benchmarks/literature_eif/tests -m literature_eif` and
`pytest benchmarks/regression_suite/runner/test_registered_cases.py -k "not test_frozen_variant"`.
`tests/README.md` describes the layout of the suite.

## Keeping the artifacts of Lean-gated tests

Most `tests/test_joined_*.py` modules (those that use `tests/_artifact_dir.py`) compile Lean sources and write a JSON receipt per run. By default all of it stays in pytest's temporary directory and is discarded. To keep it, set one variable to an existing absolute directory:

```bash
mkdir -p /absolute/path/to/artifacts
AUTOEIF_TEST_ARTIFACT_DIR=/absolute/path/to/artifacts \
  REQUIRE_LEAN=1 AUTOEIF_REQUIRE_LEAN=1 uv run pytest -q -ra tests/test_joined_selected_mean_path.py
```

* Each module writes into a fresh sub-directory named after the module (`<dir>/<module name>`; a module that keeps one directory per test uses `<dir>/<module name>-<test name>`). A sub-directory that already exists is never overwritten: the test fails, so move or delete the old one first. The path must be absolute, contain no `..` and no symbolic link.
* The modules that compile a long chain of Lean dependencies also reuse compiled dependency `.olean` files from `<dir>/olean-cache`. This saves time only: the receipt records which modules were served from the cache and whether the compile was cold, so a cached run is not evidence of a cold compile.
* `AUTOEIF_FROZEN_SOURCE_SHA` (optional, any string, normally the commit under test) is written into each receipt as `source_revision`; unset, the receipt says `UNKNOWN`.

With the variable unset nothing is kept and no cache is used.

## Sampling design

A problem declares how its data were collected in the optional top-level
`sampling_design` field ([predictable sampling](system-generality/adaptive.md)
describes the finite adaptive class). Without it the design is `NOT_DECLARED`,
every derivation assumes i.i.d. observations, and the report states that the
verdict concerns the population target only. A free-text entry in
`model.assumptions` that denies i.i.d. observations, for example that treatment
was assigned by a sequentially adaptive policy, is recorded and read by nothing:
the run derives a candidate and raises no warning about it. A cell-indexed
counterfactual `theta_{i,t}(a)`, which indexes which observation is meant rather
than a coordinate of one, is outside the estimand grammar and is refused with the
list of supported kinds. `tests/test_sampling_design.py` checks the
`sampling_design` declarations; `tests/test_sampling_design_model_grammar.py`
checks that the model has no design field and the cell-indexed refusal.

## Documentation build

```bash
uv sync --locked --extra docs
uv run sphinx-build -b html -W --keep-going docs docs/_build/html
```

Warnings are errors, so every page must be reachable from a toctree.

## Continuous integration

`.github/workflows/ci.yml` runs on pushes and pull requests to `main`. The `test` job runs, on Python 3.10, 3.11 and 3.12, `pytest -q -ra -m 'not perf and not sweep and not formal_resource'`, `ruff check src tests scripts` and `mypy src/autoeif`. The runners have no pinned Lean toolchain, so the Lean-gated tests skip there. The `package` job runs `scripts/package_smoke.py` on the wheel and the sdist. There is no `perf` job; run `pytest -q -m perf` on a quiet machine.
