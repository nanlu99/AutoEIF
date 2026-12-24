# Reports from explicit Python DSL inputs

The public `autoeif.derive_report` API records a fresh symbolic derivation as
JSON and Markdown. This route produces an incomplete derivation record; it is neither a
certified EIF nor a mathematical nonregularity theorem. The existing typed
`PipelineResult` proof/report route remains separate.

Run the committed example with a supported Python environment:

```sh
PYTHONPATH=src python examples/python/dsl_report_scalar_maximum.py --output /tmp/scalar-maximum-report
```

The destination must not exist. It receives `report.json`, `report.md`,
`manifest.json`, and an explicit snapshot of the example as `input.py`.
Replaying the command requires a new output directory. The original source
imports AutoEIF; the bundle does not copy the environment or its dependencies.

For another input, pass a Python builder that declares its variables and
nuisances and returns an explicit `Estimand`. Pass `DSLModelDeclaration` with
an ordered tuple of `DSLVariable(name, continuous)`, a model description, and
optional assumptions. Names, order, and continuous/discrete domains must match
the builder's actual registry. A mismatch is an exported `model_validation`
failure; it cannot silently change the model.

The current symbolic route uses the unrestricted joint-density model. Model
restrictions written in the description are recorded declarations, not
constraints this bridge enforces. A model declared `tangent="restricted"` is
not projected onto: the returned expression is the nonparametric influence
function, and the result carries the open condition
`declared_restricted_tangent_not_applied`, so its `eif_claim` is
`CONDITIONAL_ON_UNDISCHARGED_ASSUMPTIONS` rather than `NO_OBSTRUCTION_FOUND`
(the typed `run` path projects instead). Assumptions and model prose never discharge
conditions or establish proof status. Implicit estimands, tangent-projection
inputs, user-supplied candidate expressions and attached certificates are not
accepted as alternative success inputs to this API.

`DSLReproduction` contains an argv command, its working directory, and an
optional `source_file`. The command is never executed. Source bytes are copied
only when explicitly supplied; correspondence of that snapshot to the builder
is labelled `NOT_VERIFIED`. It is a snapshot rather than a dependency closure.
Neither report JSON nor SymPy representations are parsed or executed.

The report retains the structured input and nuisance definitions, actual
observation domains, lowered target, compiled functional derivative, actual
candidate, typed conditions (including symbolic semantic targets), singularity
analysis and per-object SHA-256 identities. Hashes identify recorded objects;
they do not prove correctness. SymPy representations are version-bound, and
unusual dummy-symbol identities may require replay interpretation rather than
claiming algebraic equivalence from different hashes. Closed verification IR
is also recorded when supported; encoding is not verification.

`report.compare_replay(other_report)` compares recorded identities and outcome.
It never certifies either result. `report.to_dict()` returns a detached copy.
`report.write_bundle(new_directory)` records file hashes in its manifest and
never overwrites an existing destination. There is no imported-report API that
turns an edited success flag or manifest into a certificate.

Every report carries the existing conservative `ProofScope`: candidate
representation/membership and tangent semantics are unverified; numerical and
formal checks are `NOT_ATTEMPTED`. The audit's default `FAIL` means cleanliness
was not established, not that a real audit found a bad axiom. Compiling the
functional derivative is a formal symbolic calculation; no end-to-end
certificate is obtained here and this bridge does not ask Lean to re-prove that
operation. A singular expression is reported as
such and is not renamed an EIF or a proof of general nonexistence.

Failures retain their stage, exception type, message and traceback, with any
intermediate expressions that were produced. A construction/derivation error
is a failed computation, not a mathematically justified refusal.

The builder runs with fresh registries and empty expression caches. Afterwards
the caller's variable, nuisance and perturbed-atom declarations are restored;
expression caches are cleared so existing caller objects can recompute safely.
Like the underlying global DSL registry, this API is synchronous and not
thread-safe. Use separate processes for parallel runs and independent replays.
