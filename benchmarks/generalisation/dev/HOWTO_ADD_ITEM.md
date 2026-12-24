# Adding a development item

1. Copy `H03_variance_cate.py` (positive, finite-law oracle) or
   `H24_regression_at_point.py` (refusal) to `Hxx_<slug>.py`. The module name
   must match `^H\d\d[a-z]?_`; `CASE.benchmark_id` must equal the module name.
2. Fill `ITEM` from the cited source (the printed formula and its location): `citation`, `source_location` (exact
   equation / theorem), `estimand_text`, `model_text`, `reference_eif_text`,
   `assumptions` (those of the cited paper, as printed).
3. `category` is one of `functional`, `model_restriction`, `sequential`.
   `expected_label` is one of `PASS-A`, `PASS-EQUIVALENT`,
   `REFUSAL:<class>`, `NUMERIC-ONLY-EXPECTED`. The label is a FIXED
   REQUIREMENT copied from the source's statement: never change it to fit the
   harness (e.g. never downgrade PASS-A to NUMERIC-ONLY-EXPECTED because the
   symbolic reference is missing). Whenever the printed formula allows, add a
   `SymbolicPlan` reference (`symbolic_factory=_symbolic` in `case(...)`, see
   `H03_variance_cate.py`, `benchmarks/literature_eif/specs/E01_*.py`) so the
   refold level can be measured; if the printed formula cannot be encoded,
   say so in the module docstring and leave the label as transcribed.
4. Positive item: `build()` returns a `DslBundle` (estimand through the DSL,
   model via `DSLModelDeclaration`); `numeric_factory` returns a `NumericPlan`
   with >= 3 laws (use `small_denominator_laws`), `psi` and `phi_ref` written
   as plain functions of the law (paper's definition and printed formula) and
   `atom_values` = `FiniteEvaluator(law, o).mapping(atoms)`.
5. Refusal item: give `refusal_expectation` (what counts as a correct
   refusal), set `refusal_class`; no numeric plan.
6. If the system has no public surface for the target: set
   `input_status="UNEXPRESSIBLE"`, `unexpressible_reason=...`, and
   `CASE = case(surface="none", unsupported_reason=...)`. Never invent an
   encoding.
7. `counted=False` plus `uncounted_reason` if any transcription field is weak
   or unresolved.
8. Commit one item per commit.
