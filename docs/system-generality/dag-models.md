# Declared DAG models

A `factorized` model whose factors condition on a strict subset of the
preceding coordinates, together with `conditional_independence: "declared"`,
states a DAG (conditional-independence) model. An `expression` estimand accepts
such a model. AutoEIF derives the nonparametric candidate, projects it onto the
tangent space of the declared DAG, falsifies the result at laws of the model,
and reports the scope as the **declared** DAG tangent.

## Stating a model

```json
{
  "estimand": {"kind": "expression", "program": {
    "version": 1, "definitions": {},
    "body": {"op": "expectation", "law": "P", "over": ["W", "A"],
             "body": {"op": "mul", "args": [{"op": "coord", "name": "A"},
                                            {"op": "coord", "name": "W"}]}}}},
  "model": {
    "kind": "factorized", "observation": ["W", "A"],
    "factors": [{"of": "W", "given": [], "status": "unrestricted"},
                {"of": "A", "given": [], "status": "unrestricted"}],
    "conditional_independence": "declared"
  }
}
```

```sh
autoeif derive-report --spec spec.json --no-formal --out-dir out
```

This is the model `W ⟂ A` with target `E[AW]`. The efficient influence function
under the independence differs from the nonparametric one; the run reports the
projected candidate, exits 10 (`NUMERICALLY_VERIFIED_ONLY`) with `--no-formal`,
and prints `A ⟂ W | ∅` as the declared independence.

The declaration must be explicit. A factor that conditions on a strict subset
without `conditional_independence: "declared"` is refused, because an omitted
coordinate is far more often a typo than a model. Factors must be `known` or
`unrestricted` on this route; a parametric factor, and `root` programs, are
refused.

A structured `conditional_independence` assumption on the model must be implied
by the declared factor parent sets (d-separation). Otherwise the specification is
refused, including under model kinds whose tangent space is not compiled from
parent sets (`score_span`, `cox_proportional_hazards`, `gaussian_fixed_rank`);
an assumption is never accepted while the tangent space ignores it.

## What AutoEIF does

1. The factorisation compiler derives the tangent space
   `T = ⊕_v B(v | pa(v))`, one block per factor.
2. When the derived candidate is measurably outside `T`, `project_factorized`
   substitutes `Σ_v (E[φ | v, pa(v)] − E[φ | pa(v)])`.
3. The numerical falsifier keeps only laws that satisfy every declared
   independence. A supplied law that violates one is listed under
   `model_law_refusals` with the violated statement and is not used; if no law
   remains, the result is `ERROR`, never `PASS`.
4. The report records the tangent scope in
   `tangent_verification.tangent_scope`: `tangent: declared_dag`, the compiler
   status `TANGENT_UNVERIFIED`, `connection: DECLARED` and
   `full_model_claim: false`.
5. The numerical result carries a report-only `restricted_model_efficiency`
   record, computed on every law of the model used:
   * `⟨φ − IF_np, b⟩ = 0` exactly for every `b` of a complete basis of `T`, with
     `IF_np` the derivation's candidate captured before any override or
     projection;
   * the derivative identity `dΨ(P_t)/dt = ⟨φ, b⟩` along every `b` of that basis
     (the ordinary falsifier samples at most three directions per block);
   * the projection geometry (`FactorizedTangent.verify_orthogonality`):
     idempotence, self-adjointness, mean-zero range, residual orthogonal to the
     range, pairwise orthogonality of the block ranges, and `range(Π) = T` by
     exact ranks, where `T` is spanned by the scores of one-factor tilts read
     directly from the declaration.

   The record has `verdict_input: false`: no verdict reads it. A `FAIL` or
   `ERROR` record adds a warning to `numerical.warnings` and to the markdown
   report saying that the verdict rests on the sampled directions only. The
   checks run on supports of at most 32 points; larger laws are reported
   `NOT_CHECKED` with the reason.

## What a pass means

A pass on a DAG model is `NUMERICALLY_VERIFIED_ONLY` relative to the declared
DAG tangent, at laws of that model. It is not a full-model claim and not a proof
of block orthogonality or score attainability; the complete-basis checks are
exact computations on finite laws. The derivation of `IF_np` is a compiler step
(see the [trust model](../trust-model.md)); the derivative identity along the
complete basis is independent of it, the orthogonality check is not.

A candidate that lies in `T` and is correct along every sampled direction but
wrong along an unsampled one fails the complete-basis checks while keeping the
verdict `NUMERICALLY_VERIFIED_ONLY`, because the record is not a verdict input;
the warning above makes the failure visible.

## Formal scope

The route `dag_block_projection` (see [formal verification](../formal-verification.md#proof-routes))
proves that the candidate lies in the span of the DAG blocks and satisfies the
normal equations against every block, with the declared independences as
hypotheses of the Lean theorem. The result is a `CONDITIONAL_CERTIFICATE` with
`tangent_connection=DECLARED`: attainability of every block element as the score
of a submodel is not proved, so the certificate is for the declared tangent, not
for the full model.

`lean/proofs/FiniteKernelTangent.lean` proves, for a positive normalised
conditional table on finite alphabets, that the set of scores of locally
positive normalised table paths is the centered subspace, and
`lean/proofs/DAGScoreAttainability.lean` proves that every declared block
generator is the score of a QMD path inside the model (for unrestricted kernels
on finite observation types), so the closed declared span is contained in the
model's QMD tangent. The reverse inclusion is not proved, and the
certificate's scope stays `DECLARED`. Known-factor fixed-kernel paths and the
transport from an arbitrary observation space to a finite one are not covered.

## Limits

* Restriction kinds other than the DAG that the factorisation states
  (known or parametric components, invariance, moment equalities) are not
  expressible; parametric blocks on the expression route need a symbolic
  conditional-score Gram solve, which is not implemented.
* Conditional expectations in an `expression` program condition on coordinates,
  not on events, so a target such as a discrete hazard `P(T = m | T >= m, ...)`
  cannot be written.
* The complete-basis checks are exact on small supports and not scaled to
  larger ones.
