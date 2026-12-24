# scripts/

Python and shell tools. Entries marked **[repro/CI]** belong to reproduction
(`docs/reproduction.md`), CI or setup; the rest are measurement tools kept
because tests or docs reference them. Generated outputs go to `results/`
(`results/snapshot/`, `results/evidence/`) and to `docs/` (`docs/coverage.md`).

| File | Purpose |
|---|---|
| `_provenance.py` | [repro/CI] Commit identity for sharded measurements. |
| `audit_hardcoding.py` | Source triage for benchmark-specific hard-coding (used by tests/generality). |
| `bootstrap.sh` | [repro/CI] One-command AutoEIF setup. |
| `capability_table.py` | [repro/CI] Regenerate the capability table by running the pipeline. |
| `check_llm_example.py` | Re-verify the worked examples of LLM-written end-to-end statements and proofs under `experiments/proof_end_to_end/` (hash manifests, proof-region edits; `--lean` compiles). |
| `coverage_table.py` | [repro/CI] Generate docs/coverage.md (coverage by mathematical family, derived from the recorded artifacts). |
| `derive_lean_reserved.py` | Derive `src/autoeif/formal/lean_reserved.py` (the identifiers each route's certificate uses) by measuring the generated text; reads the token list of `lean_tokens.lean`. |
| `doctor.sh` | [repro/CI] AutoEIF environment check. |
| `example_gallery.py` | [repro/CI] Regenerate docs/example-outputs.md by running every example spec. |
| `gen_lean_assist_signatures.py` | Write `src/autoeif/lean_assist/data/library_signatures.txt` from `library_identifiers.txt` with the pinned Lean (`--check` compares). |
| `lean_tokens.lean` | Print Lean's token table (input of `derive_lean_reserved.py merge`). |
| `merge_benchmark_bib.py` | Check that every citation key of the literature corpus manifest resolves to one entry of the family BibTeX files `benchmarks/literature_eif/refs_*.bib`. |
| `package_smoke.py` | [repro/CI] Editable/wheel/sdist install smoke through the public CLI (ci.yml). |
| `regenerate_bundles.sh` | [repro/CI] Regenerate committed proof bundles under examples/bundles/. |
| `results_snapshot.py` | [repro/CI] Produce results/snapshot/results_snapshot.json (the measured numbers the docs cite). |
| `run_literature_eif_benchmarks.py` | [repro/CI] Run the literature EIF benchmark corpus and merge results. |
| `run_literature_eif_formal.py` | [repro/CI] Lean/StatLean certification axis of the literature corpus. |
| `run_generalisation_dev.py` | Run the generalisation development group through the corpus harness. |
| `setup_lean.sh` | [repro/CI] Build the pinned Lean toolchain and StatLean into a directory you own. |
| `stress_matrix.py` | Generality stress matrix across layers. |
| `verify_bundle.sh` | [repro/CI] Re-check an AutoEIF reproduction bundle from scratch. |

## Environment variables

| Variable | Read by | Effect |
|---|---|---|
| `AUTOEIF_PYTHON` | `doctor.sh` | Interpreter to check (default: the `python` on `PATH`, else this checkout's `.venv/bin/python`). |
| `AUTOEIF_UV` | `bootstrap.sh`, `package_smoke.py` | The `uv` executable (default: `uv` on `PATH`). |
| `AUTOEIF_BOOTSTRAP_PYTHON` | `bootstrap.sh` | Interpreter or Python version for the `.venv` (passed to `uv sync --python`). |
| `AUTOEIF_SETUP_NO_CACHE` | `setup_lean.sh` | `1` skips `lake exe cache get` and builds Mathlib from source. |
| `AUTOEIF_SOURCE_COMMIT` | `_provenance.py` | Commit to stamp on a measurement made from a tree without `.git` (a release archive); refused when `.git` is present and disagrees. |
| `AUTOEIF_PROVENANCE_PIN` | `_provenance.py` | Set by a merge step to hold the source identity fixed across its own writes; not set by hand. |
| `AUTOEIF_BENCH_RUN_ID` | `run_literature_eif_benchmarks.py` | Run identity passed from a corpus invocation to its subprocesses; not set by hand. |
