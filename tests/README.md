# tests/

The pytest suite of the package. Run it from the repository root:

```bash
uv run pytest -q -ra               # the default selection; add -n auto for pytest-xdist
```

[`docs/testing.md`](../docs/testing.md) has the full guide (environment, Lean setup, artifacts of the
Lean-gated tests, documentation build).

## Layout

| Path | Contents |
|---|---|
| `test_*.py` | Unit, property (Hypothesis), negative, mutation and formal regression tests, one module per feature or route |
| `cases/` | Tests grouped by estimand family: one module per worked case (`test_case_*.py`), `cases/textbook/` (textbook examples with their published influence functions) and `cases/mdp/` (Markov decision process targets) |
| `generality/` | Controls on inputs outside the benchmark corpora: independent finite laws, tangent spaces of other dimensions, symbolic edge cases, provenance and call-cap controls, and the case-identifier audit (`test_no_benchmark_dispatch.py`, with the allow-list in `scripts/audit_hardcoding.py`) |
| `fixtures/` | Inputs the tests read: JSON reproducers, proof-task regions and statement hashes, the golden plain-English readings of `spec_english/`, and `baseline_inputs/` (redacted inputs of recorded measurement runs that regression tests compare against; data, not examples) |
| `conftest.py` | Puts `tests/` on `sys.path` (for the helper modules), lifts the Lean requirement on a host without Lean, and gates the Lean-compiling tests (below); the repository-root `conftest.py` puts this checkout's `src/` first |
| `_*.py`, `lean_assist_support.py` | Helper modules shared by several test modules (not collected) |

Some tests read `experiments/`, which is part of the git repository but not of the source distribution; they check
the shipped experiment tables and records, and skip, with that reason, in an sdist.

## Markers

`pytest` selects `-m 'not perf and not sweep and not formal_resource'` by default (`pyproject.toml`).

| Marker | Meaning | How to run |
|---|---|---|
| `perf` | wall-clock budgets calibrated on one machine | `pytest -m perf` |
| `sweep` | exhaustive estimand x model no-crash sweep (about two CPU-hours) | `pytest -m sweep -n 16 tests/test_law_dependent_scalars.py` |
| `formal_resource` | runs the real Lean kernel (minutes per test) | `pytest -m formal_resource` with the Lean environment below |
| `slow` | long symbolic computations | selected by default |
| `lean_requirement` | exercises the "Lean is required" check, which the suite otherwise lifts on a host without Lean | selected by default |
| `optional_stronger` | target-derivative certificates (Lean proofs of Ψ → DΨ from the original source); the CLI requests them by default, the core verdict does not need them | selected by default |
| `literature_eif*` | the literature benchmark tests under `benchmarks/literature_eif/tests/` | by path, below |

## Lean-gated tests

Tests that compile Lean are skipped, with the reason printed by `-ra`, when the pinned Lean toolchain is not
configured; a skipped test is not a pass of its check. Many are also gated on an explicit switch. Build the pinned
environment once, then run with the gate:

```bash
bash scripts/setup_lean.sh "$HOME/autoeif-lean"
source "$HOME/autoeif-lean/env.sh"
REQUIRE_LEAN=1 AUTOEIF_REQUIRE_LEAN=1 uv run pytest -q -ra -m 'not perf and not sweep'
```

`AUTOEIF_REQUIRE_LEAN=1` also runs them on a loaded machine, where they would otherwise skip with a message.
The real-kernel runs of `tests/test_route_fixed_reference.py` also need `AUTOEIF_LEAN_SLOW=1`.
`AUTOEIF_TEST_ARTIFACT_DIR` keeps the compiled sources and receipts (see `docs/testing.md`).

## Tests outside `tests/`

Run by path; a bare `pytest` does not collect them:

* `pytest benchmarks/literature_eif/tests -m literature_eif` (the literature benchmark; `-m literature_eif_fast` for
  the smoke subset);
* `pytest benchmarks/regression_suite/runner/test_registered_cases.py -k "not test_frozen_variant"` (the four
  controls of the regression suite; the cases themselves run through `runner/run_frozen_array.sh`, see
  `benchmarks/regression_suite/README.md`);
* `(cd benchmarks/llm_alone_lit40 && python3 -m unittest discover -s tests -p 'test_grading_*.py')` (the audit tests
  of the LLM-alone benchmark references; slow, see `benchmarks/llm_alone_lit40/README.md`);
* `python -m experiments.spec_validation.test_parse_reply` (the reply parser of the specification-validation
  experiment, standard library only).
